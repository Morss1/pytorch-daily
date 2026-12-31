# PyTorch 每日一课 · 第 074 期

## AOTAutograd Cache（L2 编译缓存层）—— 前后向图复用时，谁在守着自动微分这道门

- 日期：2026-12-31
- 难度：⭐⭐⭐⭐⭐
- 前置知识：`torch.compile` 基本用法、Python 全局开关（本期独立可读，不依赖前几期）
- 预计阅读时间：20 分钟
- 关联：第 067 期（编译缓存四层漏斗）、第 068 期（L1 FX Graph Cache 的 659 行配料表）、第 070 期（2×2 对照）、第 071 期（Dynamo 帧缓存 guard）、第 072 期（11 字段逐个扰动，L0/L1 两道门）、第 073 期（三张全局状态清单逐项对照）

> **结论先行**：`torch.compile` 的磁盘缓存里，L1 存的是 Inductor 编译出来的**前向/反向单图**，L2（AOTAutograd Cache）存的是**「怎么把一张图变成一对前反向图」的完整自动微分结果**。本机 torch 2.14.0、真实带梯度负载全真跑 11 个全局状态字段：**L0 拦 11/11，L1 与 L2 完全同步——9 个字段同时换 key，2 个 `torch_function*` 字段两者都不换**。L2 的 key 在 L1 的 659 行配料表之上，额外加了 `autograd_config`（2306 字节 pickle）、`grad_enabled`、`autocast_state` 等 AOT 独有状态：拨动 `activation_memory_budget` 时 L1 命中 2/2、L2 却失配重编；而删掉 L1 的一张图，L2 命中后会回 L1 取图失败，counter 记的是 **`miss` 而不是 `bypass`**。L2 不是 L1 的替代品，是架在 L1 之上的索引。

---

## 1. 这个领域解决什么问题

一次 `torch.compile(fn)(x); out.sum().backward()` 要干的活，远不止「编译几个 kernel」：

1. Dynamo 捕获出一张前向 FX 图；
2. **AOTAutograd** 把这张图做 functionalize、捕获 joint forward-backward 图、跑 partitioner 切成前向图和反向图、做 decompositions，构造出带 runtime wrapper 的一对可编译图；
3. Inductor 分别对前向图、反向图生成代码并编译；
4. 运行时还要重建 `AOTModule`、还原 guard 与 shape env。

第 3 步的产物由 L1 `FX Graph Cache` 缓存（见 067/068 期）。但第 2 步——**自动微分本身**——在中等模型上同样要花秒级：图分区、算子重写、wrapping 逻辑都不便宜。如果只缓存第 3 步，每次启动新进程仍要把第 2 步完整重做一遍。

AOTAutograd Cache（下称 **L2**）解决的就是这个问题：**把第 2 步的结果也存到磁盘**，下次直接用 key 取回「已经切好的前后向图 + 指向 L1 两张图的索引」。

它和 L1 的分工可以从源码注释直接看到（`torch/_functorch/_aot_autograd/autograd_cache.py:1038-1042`）：

- `AOTAutogradCache` 缓存的是 `AOTAutogradResult`：**「The compiled forward and backward functions from inductor, via keys to the FXGraphCache」+「Metadata to reconstruct the AOTModule」**。
- 落盘位置 `os.path.join(cache_dir(), "aotautograd")`（`:1229`），每份产物是一条 `<key>/<sha256>`；L1 则在 `fxgraph/<key[1:3]>/<key>/<sha256>`。

用仓库类比：**L1 是成品货架（两张编译好的图），L2 是提货单（写明了该取哪两张图、怎么组装成一次可微的前向+反向调用）**。提货单本身也要算钥匙——而且它必须把「会影响自动微分切分」的全局状态全算进去，否则拿错提货单比重新编译更危险。

---

## 2. 核心思想：一张比 L1 更宽的配料表

### 2.1 key 怎么来

`autograd_cache_key()`（`autograd_cache.py:912-954`）的流程是：

```
sanitize_gm_for_cache(gm)  →  check_cacheable(gm)
  →  AOTAutogradCacheDetails(...)      # 收集所有影响 AOTAutograd 的字段
  →  AOTAutogradCachePickler.get_hash(details)
  →  "a" + sha256                      # AOTAUTOGRAD_CACHE_PREFIX = "a"
```

`AOTAutogradCacheDetails` **继承自 `FxGraphHashDetails`**（`:456`）：先调用 `_init_fx_graph_hash_details()` → `FxGraphHashDetails.__init__()` 把 L1 的全部属性收进来，再叠加 AOT 独有字段：

| 来源 | 典型字段 | 影响什么 |
|---|---|---|
| L1 继承（`codecache.py:1502-1674`） | `inductor_config` 603 行、`inductor_config_comms` 20 行、`cpp_runtime_thread_count`、`default_dtype`、`cuda_matmul_settings`、`deterministic_algorithms_settings`、`torch_version`、`system_info` | 生成码与 Inductor 行为 |
| AOT 独有（`autograd_cache.py:544-556`） | `grad_enabled`、`autocast_state`（按设备 dtype）、`deterministic_algorithms`、`autograd_config`（`save_config()` 的 2306 字节 pickle） | 自动微分模式、RNG/分区策略 |
| AOT 独有（`:519-541`） | `saved_tensors_hooks_fx_wrap_cache_hashes`、`sac_context_fn_hashes`、`region_activation_memory_budget`、`custom_estimator_solver_uuids` | saved-tensor hook、激活内存预算、自定义估计器 |
| 图与配置（`aot_config` 等） | `aot_config`、`act_input_paths`、`fx_kwargs`、`example_inputs`、各 custom pass | 图身份与编译上下文 |

把 `ac.log` 设成 DEBUG，源码 `_get_debug_lines_for_cache_key()`（`:893-909`）会逐属性打印哈希值——本机基线共 **659 行**，其中 35 个不同的顶层属性名。这就是 L2 的「配料表」（与 068/073 期 L1 的 659 行同量级，但属性集合不同）。

### 2.2 L2 命中后怎么把图取回来

`try_load()` 命中时调 `entry.wrap_post_compile(...)`（`autograd_cache.py:1092`），前者在 `aot_autograd_result.py:164-214` 里用 L2 条目保存的 `(fx_graph_cache_info, fx_graph_guard_expr)` 去 `FxGraphCache.load_with_key()` 取前向图与反向图，**guard 表达式要求逐字相等**（`check_exact_guard_match`：`guard_expr == self.fx_graph_guard_expr`，`:185-191`）。任何一张取不到就抛 `FXGraphCacheMiss`；`try_load()` 把它捕获并计为 `autograd_cache_miss`，**不是 `bypass`**（`autograd_cache.py:1129-1132` 注释：`Count missing the FXGraphCache as a miss not a bypass`）。

这解释了 L2 与 L1 的耦合方向：**L2 命中依赖 L1 命中；L1 命中却不保证 L2 命中**。

### 2.3 一个口径澄清（不是订正）

070/072 期观察到 `grad_mode` 下 FX lookup 与 counter 不完全同步，曾推断「可能是 L2 短路」。本期用**开启梯度、真实跑前向+反向**的负载复测：11 个字段里 L1 与 L2 **同步变化 11/11**（9 变、2 不变），`grad_mode` 也换 L2 key。两期结论不同源于负载口径不同（070/072 为推理/无梯度路径，本期为带梯度路径），因此不构成对旧文的订正，而是把 L2 的适用口径补清楚。

---

## 3. 在 PyTorch 中怎么用：L1+L2 双 counter 的 11 字段全表

本机环境：torch 2.14.0，Apple M5 / arm64，**CPU only（无 CUDA）**。被测函数固定为 `lambda inp: (inp @ W).relu()`，$W\in\mathbb{R}^{8\times 8}$ 与输入 $x\in\mathbb{R}^{8\times 8}$ 由 `manual_seed(0)` 固定；调用 `out.sum().backward()` 真正触发 AOTAutograd 的前反向切分。

**实验设计**：先跑一份基线缓存快照，然后每个扰动**独立进程 + 快照拷贝**，避免进程状态与磁盘互相污染（方法论纪律 17/29）。观测三个 counter 字典：`counters["inductor"]["fxgraph_cache_*"]`（L1）、`counters["aot_autograd"]["autograd_cache_*"]`（L2）、`GlobalStateGuard().reason()`（L0）。

### 3.1 冷/热基线：L1 存两张图，L2 存一份提货单

```python
"""3.1 冷/热两进程：L0/L1/L2 落盘与 counter 基线。"""
import json
import os
import subprocess
import sys
import tempfile

CACHE = tempfile.mkdtemp(prefix="t074_")
WORKER = r'''
import json, os, sys, torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._inductor import codecache
from torch._functorch._aot_autograd import autograd_cache as ac
from torch._dynamo.utils import counters as c
KF, KA = [], []
_o1, _o2 = codecache.compiled_fx_graph_hash, ac.autograd_cache_key
codecache.compiled_fx_graph_hash = lambda *a, **k: (lambda r: (KF.append(r[0]), r)[1])(_o1(*a, **k))
ac.autograd_cache_key = lambda *a, **k: (lambda r: (KA.append(r[0]), r)[1])(_o2(*a, **k))
G = GlobalStateGuard()
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
out.sum().backward()
def cnt(d, pat): return {k: v for k, v in c.get(d, {}).items() if pat in k}
def files(sub):
    d = os.path.join(os.environ["TORCHINDUCTOR_CACHE_DIR"], sub)
    return sum(len(os.listdir(os.path.join(d, p, k)))
               for p in os.listdir(d)
               for k in os.listdir(os.path.join(d, p))
               if os.path.isdir(os.path.join(d, p, k))) if sub == "fxgraph" else (
               sum(len(os.listdir(os.path.join(d, p))) for p in os.listdir(d)
                   if os.path.isdir(os.path.join(d, p))) if os.path.isdir(d) else 0)
print("RES", json.dumps({
    "y": round(out.sum().item(), 6),
    "l0": G.reason().strip(),
    "fx": cnt("inductor", "fxgraph_cache"),
    "aot": dict(c.get("aot_autograd", {})),
    "kf": KF, "ka": KA,
    "disk": [files("fxgraph"), files("aotautograd")],
}, sort_keys=True))
'''
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=CACHE)
for tag in ("cold", "warm"):
    p = subprocess.run([sys.executable, "-c", WORKER], capture_output=True, text=True, env=env)
    r = json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])
    print(tag.upper(),
          "Y", f"{r['y']:.6f}",
          "L0", repr(r["l0"]),
          "L1", r["fx"],
          "L2", {k: v for k, v in r["aot"].items() if k.startswith("autograd_cache")},
          "L1_KEYS", len(r["kf"]),
          "L2_KEY", r["ka"][0][:12] if r["ka"] else "-",
          "DISK_fx/aot", r["disk"])
```

```text
COLD Y 71.681870 L0 '' L1 {'fxgraph_cache_miss': 2} L2 {'autograd_cache_miss': 1, 'autograd_cache_saved': 1} L1_KEYS 2 L2_KEY awkvdq4hq6ek DISK_fx/aot [2, 1]
WARM Y 71.681870 L0 '' L1 {'fxgraph_cache_hit': 2} L2 {'autograd_cache_hit': 1} L1_KEYS 0 L2_KEY awkvdq4hq6ek DISK_fx/aot [2, 1]
```

冷启动 `L1 miss=2`（前向图 + 反向图各一份）、`L2 miss=1 saved=1`，落盘 `fxgraph=2 / aotautograd=1`；热启动 `L1 hit=2`、`L2 hit=1`，且 `L1_KEYS=0`——L2 命中后连前向/反向的分图哈希都不再重新计算，直接从提货单里拿 key 去 L1 取。L2 key `awkvdq4hq6ek...` 两进程一致，开头字符 `a` 就是 `AOTAUTOGRAD_CACHE_PREFIX`。

### 3.2 核心矩阵：11 个字段扰动 × L1/L2 双 counter

```python
"""3.2 11 字段 × L1/L2 双 counter 全表（每格独立进程 + 独立缓存快照）。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = tempfile.mkdtemp(prefix="t074_matrix_")
WORKER = r'''
import json, os, sys, torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._inductor import codecache
from torch._functorch._aot_autograd import autograd_cache as ac
from torch._dynamo.utils import counters as c
KF, KA = [], []
_o1, _o2 = codecache.compiled_fx_graph_hash, ac.autograd_cache_key
codecache.compiled_fx_graph_hash = lambda *a, **k: (lambda r: (KF.append(r[0]), r)[1])(_o1(*a, **k))
ac.autograd_cache_key = lambda *a, **k: (lambda r: (KA.append(r[0]), r)[1])(_o2(*a, **k))
case = sys.argv[1]
G = GlobalStateGuard()
if case == "allow_bf16_reduce": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
elif case == "allow_fp16_reduce": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
elif case == "allow_tf32": torch.backends.cuda.matmul.allow_tf32 = True
elif case == "autocast_state": torch.set_autocast_enabled("cpu", True); torch.set_autocast_dtype("cpu", torch.bfloat16)
elif case == "default_dtype": torch.set_default_dtype(torch.float64)
elif case == "deterministic_algorithms": torch.use_deterministic_algorithms(True)
elif case == "deterministic_algorithms_warn_only": torch.use_deterministic_algorithms(True, warn_only=True)
elif case == "grad_mode": torch.set_grad_enabled(False)
elif case == "num_threads": torch.set_num_threads(2)
elif case == "torch_function": torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
elif case == "torch_function_all_disabled": torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
if out.requires_grad: out.sum().backward()
fx = {k: v for k, v in c.get("inductor", {}).items() if "fxgraph_cache" in k}
aot = {k: v for k, v in c.get("aot_autograd", {}).items() if k.startswith("autograd_cache")}
print("RES", json.dumps({"l0": G.reason().strip(), "fx": fx, "aot": aot,
                         "kf": KF, "ka": KA}, sort_keys=True))
'''


def run(case, cache):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
    p = subprocess.run([sys.executable, "-c", WORKER, case], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])


base_dir = os.path.join(ROOT, "base")
os.makedirs(base_dir)
run("NONE", base_dir)  # 预热一份基线缓存
cases = ["NONE", "allow_bf16_reduce", "allow_fp16_reduce", "allow_tf32", "autocast_state",
         "default_dtype", "deterministic_algorithms", "deterministic_algorithms_warn_only",
         "grad_mode", "num_threads", "torch_function", "torch_function_all_disabled"]
res = {}
for case in cases:
    d = os.path.join(ROOT, case)
    shutil.copytree(base_dir, d)
    res[case] = run(case, d)

b_fx, b_aot = res["NONE"]["kf"], res["NONE"]["ka"][0]
print("BASE L1_KEYS", len(b_fx), "L2_KEY", b_aot[:12])
print("CASE | L0_REASON | L1_ctr | L2_ctr | L1_KEY | L2_KEY")
for case in cases:
    r = res[case]
    fx = "+".join(f"{k.replace('fxgraph_cache_', '')}={v}" for k, v in sorted(r["fx"].items())) or "none"
    aot = "+".join(f"{k.replace('autograd_cache_', '')}={v}" for k, v in sorted(r["aot"].items())) or "none"
    s1 = "HIT" if not r["kf"] else ("SAME" if r["kf"] == b_fx else "DIFF")
    s2 = "SAME" if r["ka"] == [b_aot] else "DIFF"
    print(f"{case} | {r['l0'] or '-'} | {fx} | {aot} | {s1} | {s2}")
```

```text
BASE L1_KEYS 0 L2_KEY awkvdq4hq6ek
CASE | L0_REASON | L1_ctr | L2_ctr | L1_KEY | L2_KEY
NONE | - | hit=2 | hit=1 | HIT | SAME
allow_bf16_reduce | allow_bf16_reduce | miss=2 | miss=1+saved=1 | DIFF | DIFF
allow_fp16_reduce | allow_fp16_reduce | miss=2 | miss=1+saved=1 | DIFF | DIFF
allow_tf32 | allow_tf32 | miss=2 | miss=1+saved=1 | DIFF | DIFF
autocast_state | autocast(cpu)_enabled | miss=2 | miss=1+saved=1 | DIFF | DIFF
default_dtype | default_dtype | miss=2 | miss=1+saved=1 | DIFF | DIFF
deterministic_algorithms | deterministic_algorithms | miss=2 | miss=1+saved=1 | DIFF | DIFF
deterministic_algorithms_warn_only | deterministic_algorithms deterministic_algorithms_warn_only | miss=2 | miss=1+saved=1 | DIFF | DIFF
grad_mode | grad_mode | miss=1 | miss=1+saved=1 | DIFF | DIFF
num_threads | num_threads | miss=2 | miss=1+saved=1 | DIFF | DIFF
torch_function | torch_function | hit=2 | hit=1 | HIT | SAME
torch_function_all_disabled | torch_function | hit=2 | hit=1 | HIT | SAME
```

这张表回答了 070/072/073 一直悬着的问题：

- **11/11 字段触发 L0 guard 失败**，与 072 期一致。
- **9/11 字段同时换掉 L1 与 L2 的 key**（L1 miss + L2 miss/saved），包括 `allow_bf16_reduce`、`allow_fp16_reduce`、`allow_tf32`、`autocast_state`、`default_dtype`、两个 `deterministic*`、`grad_mode`、`num_threads`。**L1 与 L2 在这 11 维上没有分歧。**
- **2/11 字段（`torch_function`、`torch_function_all_disabled`）L1 与 L2 都命中原 key**，只被 L0 挡下——这印证了 072 期的结论：这两个字段是「纯 L0 准入」，不进任何磁盘 key。
- `grad_mode` 那一行有个额外差异：`L1 miss=1` 而不是 2。关掉梯度后没有反向图，L1 只查/存一张前向图；其余 8 个换 key 的字段都是 `miss=2`。**梯度模式不只改 key，还改缓存的图数量。**

### 3.3 659 行配料表：每个字段究竟拨动了 L2 的哪一行

光看 key 变了还不够，按属性名对齐 `ac.log` 的 659 行哈希，可以看到每个字段的精确落点：

```python
"""3.3 L2 key 的 659 行配料表：11 字段逐属性归因。"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = tempfile.mkdtemp(prefix="t074_attr_")
WORKER = r'''
import json, logging, os, re, sys, torch
from torch._functorch._aot_autograd import autograd_cache as ac
case = sys.argv[1]
buf = []
class Grab(logging.Handler):
    def emit(self, r): buf.append(r.getMessage())
ac.log.setLevel(logging.DEBUG)
ac.log.handlers.clear()
ac.log.propagate = False
ac.log.addHandler(Grab())
if case == "allow_bf16_reduce": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
elif case == "allow_fp16_reduce": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
elif case == "allow_tf32": torch.backends.cuda.matmul.allow_tf32 = True
elif case == "autocast_state": torch.set_autocast_enabled("cpu", True); torch.set_autocast_dtype("cpu", torch.bfloat16)
elif case == "default_dtype": torch.set_default_dtype(torch.float64)
elif case == "deterministic_algorithms": torch.use_deterministic_algorithms(True)
elif case == "deterministic_algorithms_warn_only": torch.use_deterministic_algorithms(True, warn_only=True)
elif case == "grad_mode": torch.set_grad_enabled(False)
elif case == "num_threads": torch.set_num_threads(2)
elif case == "torch_function": torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
elif case == "torch_function_all_disabled": torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
if out.requires_grad: out.sum().backward()
rows = {}
for line in "\n".join(buf).splitlines():
    m = re.match(r"^\[([a-z0-9]+)\]\s+([^:]+):", line)
    if m: rows[m.group(2)] = m.group(1)
print("RES", json.dumps({"rows": rows}, sort_keys=True))
'''


def run(case, cache):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
    p = subprocess.run([sys.executable, "-c", WORKER, case], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])["rows"]


base_dir = os.path.join(ROOT, "base")
os.makedirs(base_dir)
run("NONE", base_dir)
cases = ["NONE", "allow_bf16_reduce", "allow_fp16_reduce", "allow_tf32", "autocast_state",
         "default_dtype", "deterministic_algorithms", "deterministic_algorithms_warn_only",
         "grad_mode", "num_threads", "torch_function", "torch_function_all_disabled"]
base = run("NONE", base_dir)
print("BASE ROWS", len(base))
print("CASE | ROWS | CHANGED_L2_ATTRS")
for case in cases:
    d = os.path.join(ROOT, case)
    shutil.copytree(base_dir, d)
    rows = run(case, d)
    diff = [k for k in base if rows.get(k) != base[k]] + [f"+{k}" for k in rows if k not in base]
    print(f"{case} | {len(rows)} | {','.join(diff) if diff else 'NONE'}")
```

```text
BASE ROWS 659
CASE | ROWS | CHANGED_L2_ATTRS
NONE | 659 | NONE
allow_bf16_reduce | 659 | cuda_matmul_settings
allow_fp16_reduce | 659 | cuda_matmul_settings
allow_tf32 | 659 | cuda_matmul_settings
autocast_state | 660 | +autocast_state[cpu]
default_dtype | 659 | default_dtype,example_inputs[0],example_inputs[1]
deterministic_algorithms | 659 | deterministic_algorithms,deterministic_algorithms_settings,inductor_config[deterministic]
deterministic_algorithms_warn_only | 659 | deterministic_algorithms,deterministic_algorithms_settings,inductor_config[deterministic]
grad_mode | 659 | grad_enabled
num_threads | 659 | cpp_runtime_thread_count
torch_function | 659 | NONE
torch_function_all_disabled | 659 | NONE
```

逐条读法：

| 扰动 | L2 配料表变化 | 源码依据（本机 2.14.0） |
|---|---|---|
| `allow_bf16/fp16_reduce`、`allow_tf32` | `cuda_matmul_settings` | `codecache.py:1611-1615` 的 3 元组，3 个开关经 `fp32_precision` 等汇入同一行 |
| `autocast_state` | 新增 `+autocast_state[cpu]`（659→660 行） | `autograd_cache.py:549-552` 按设备记 dtype，关闭时为空 dict、开启时才出现该行 |
| `default_dtype` | `default_dtype`、`example_inputs[0]`、`example_inputs[1]` | `codecache.py:1608`；$W$ 与 $x$ 在本进程被建成了 `float64`，所以示例输入哈希也跟着变 |
| 两个 `deterministic*` | `deterministic_algorithms`、`deterministic_algorithms_settings`、`inductor_config[deterministic]` | `autograd_cache.py:553` + `codecache.py:1580-1584`；两者属性名集合相同但 `warn_only` 标志让三元组哈希不同，故两条 key 不同 |
| `grad_mode` | 仅 `grad_enabled` | `autograd_cache.py:545`，L2 自己记的布尔量（L1 侧则是 `fx_kwargs[is_inference]` + 图入口 `primals`） |
| `num_threads` | `cpp_runtime_thread_count` | `codecache.py:1590-1595`，L1/L2 共享这一行 |
| `torch_function*` | `NONE` | 659 行逐位一致，L1/L2 key 不变 |

注意 `deterministic_algorithms` 与 `deterministic_algorithms_warn_only` 的 L0 reason 会合并成一句 `deterministic_algorithms deterministic_algorithms_warn_only`，但 L1/L2 key 仍能区分两者——**L0 是保守门禁，磁盘 key 才是精确身份**。

### 3.4 L2 独有的状态：L1 全命中、L2 却失配或跳过

既然 `AOTAutogradCacheDetails` 在 L1 之上叠加了 `autograd_config` 等字段，就应该能找到「只动 L2、不动 L1」的旋钮。取 `activation_memory_budget` 与总开关 `enable_autograd_cache` 实测（另附 `saved_tensors_hooks` 作对照）：

```python
"""3.4 L2 独有状态：L1 全命中而 L2 失配或绕过。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = tempfile.mkdtemp(prefix="t074_l2only_")
WORKER = r'''
import json, os, sys, torch
from torch._functorch import config as acfg
from torch._inductor import codecache
from torch._functorch._aot_autograd import autograd_cache as ac
from torch._dynamo.utils import counters as c
KA = []
_o = ac.autograd_cache_key
ac.autograd_cache_key = lambda *a, **k: (lambda r: (KA.append(r[0]), r)[1])(_o(*a, **k))
case = sys.argv[1]
hook = None
if case == "budget": acfg.activation_memory_budget = 0.5
elif case == "off": acfg.enable_autograd_cache = False
elif case == "hooks":
    hook = torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x)
    hook.__enter__()
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
out.sum().backward()
if hook is not None: hook.__exit__(None, None, None)
fx = {k: v for k, v in c.get("inductor", {}).items() if "fxgraph_cache" in k}
aot = {k: v for k, v in c.get("aot_autograd", {}).items() if k.startswith("autograd_cache")}
print("RES", json.dumps({"fx": fx, "aot": aot, "ka": KA}, sort_keys=True))
'''


def run(case, cache):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
    p = subprocess.run([sys.executable, "-c", WORKER, case], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])


base_dir = os.path.join(ROOT, "base")
os.makedirs(base_dir)
run("none", base_dir)
b_key = run("none", base_dir)["ka"][0]
print("BASE L2_KEY", b_key[:12])
for case in ["none", "budget", "off", "hooks"]:
    d = os.path.join(ROOT, case)
    shutil.copytree(base_dir, d)
    r = run(case, d)
    fx = "+".join(f"{k.replace('fxgraph_cache_', '')}={v}" for k, v in sorted(r["fx"].items()))
    aot = "+".join(f"{k.replace('autograd_cache_', '')}={v}" for k, v in sorted(r["aot"].items())) or "SKIPPED"
    key = "SAME" if r["ka"] == [b_key] else ("DIFF " + r["ka"][0][:12] if r["ka"] else "NONE")
    print(f"{case} | L1 {fx} | L2 {aot} | L2_KEY {key}")
```

```text
BASE L2_KEY awkvdq4hq6ek
none | L1 hit=2 | L2 hit=1 | L2_KEY SAME
budget | L1 hit=2 | L2 miss=1+saved=1 | L2_KEY DIFF altk345rasuv
off | L1 hit=2 | L2 SKIPPED | L2_KEY NONE
hooks | L1 hit=2 | L2 hit=1 | L2_KEY SAME
```

- `budget`（`torch._functorch.config.activation_memory_budget = 0.5`）：**L1 `hit=2`、L2 `miss=1+saved=1`、L2 key 换掉**。按属性名对齐 659 行，唯一变化的是 `autograd_config`——那 2306 字节的 `_functorch.config` pickle。L1 的 `FxGraphHashDetails` 根本不看这份配置，所以货架没动、提货单换了。
- `off`（`enable_autograd_cache = False`）：L1 照常 `hit=2`，L2 counter 全空、连 key 都不算。源码 `should_use_local_autograd_cache()` 直接返回 `config.enable_autograd_cache`，`try_load()` 压根不会被调用——**「没有 hit/miss/bypass」不等于命中，是整层被关掉了**。
- `hooks`（`saved_tensors_hooks` 上下文）：L1 与 L2 都命中。这是因为本例的前向图没有触发需要包装的 saved-tensor hook，`saved_tensors_hooks_fx_wrap_cache_hashes` 仍为 `([], [])`；它列在 L2 配料表里，但并非任何 hook 都会换 key。

### 3.5 删掉 L1 的一张图：证明 L2 是索引、不是独立副本

如果 L2 真的自带全部前反向产物，删掉 L1 的文件应该不影响它。实测：

```python
"""3.5 L2 命中后仍要回 L1 取两张图：删掉一张 L1 产物看 counter。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = tempfile.mkdtemp(prefix="t074_index_")
WORKER = r'''
import json, os, sys, torch
from torch._dynamo.utils import counters as c
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
out.sum().backward()
fx = {k: v for k, v in c.get("inductor", {}).items() if "fxgraph_cache" in k}
aot = {k: v for k, v in c.get("aot_autograd", {}).items() if k.startswith("autograd_cache")}
print("RES", json.dumps({"fx": fx, "aot": aot}, sort_keys=True))
'''


def run(cache):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
    p = subprocess.run([sys.executable, "-c", WORKER], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])


def n_files(sub, cache):
    d = os.path.join(cache, sub)
    return sum(len(fs) for _, _, fs in os.walk(d))


base = os.path.join(ROOT, "base")
os.makedirs(base)
run(base)
print("INTACT", "L1", n_files("fxgraph", base), "L2", n_files("aotautograd", base), run(base))

broken = os.path.join(ROOT, "broken")
shutil.copytree(base, broken)
fx_dir = os.path.join(broken, "fxgraph")
victim = [os.path.join(r, f) for r, _, fs in os.walk(fx_dir) for f in fs][0]
os.remove(victim)
r = run(broken)
print("ONE_L1_GONE", "L1", n_files("fxgraph", broken), "L2", n_files("aotautograd", broken),
      "FX", r["fx"], "AOT", r["aot"])
```

```text
INTACT L1 2 L2 1 {'aot': {'autograd_cache_hit': 1}, 'fx': {'fxgraph_cache_hit': 2}}
ONE_L1_GONE L1 2 L2 2 FX {'fxgraph_cache_hit': 2, 'fxgraph_cache_miss': 2} AOT {'autograd_cache_miss': 1, 'autograd_cache_saved': 1}
```

删除 L1 两张 `fxgraph` 产物中的一张后：

- Dynamo 常规查 L1 得到 `fxgraph_cache_hit=2`；
- L2 key 没变、命中提货单，但 `wrap_post_compile` 回 L1 取两张图时有一张找不到 → 抛 `FXGraphCacheMiss` → AOTAutograd 重做一遍并写回一份新的 L2 产物；
- 重编译过程又查了 L1 两次（`fxgraph_cache_miss=2`），补回两张产物；
- **`autograd_cache_miss=1, saved=1`，没有 `autograd_cache_bypass`**。这与 `autograd_cache.py:1129-1132` 的源码注释逐字对上。

一句话：**L2 命中加速的是「自动微分编译」这一段，不是「Inductor 编译」那一段；仓库空了，提货单再对也提不出货。**

### 3.6 关于收益量级的诚实说明

补充观测（各 3 个独立进程，不写进上面的输出块）：在基线热缓存下，`L2 hit` 单次 `compile+backward` 约 0.95~1.45 s，而 `L2 miss / L1 hit`（`budget=0.5`）约 1.04~1.17 s，**区间重叠、没有稳定差距**。也就是说这个 8×8 的玩具图上，耗时主项在 Dynamo 帧编译与 Inductor 模块加载，AOTAutograd 分区本身占比太小，L2 的收益被淹没在噪声里。**L2 的真实收益要在图更大、AOT 分区/functionalize 开销占比更高的场景才显现**——这一点在本机 CPU 玩具负载上未实测，标为推断，不写成结论。

---

## 4. 围绕该领域展开

### 4.1 它在四层缓存里的位置

| 层 | 目录 / 载体 | 缓存什么 | key 的主要输入 | 相关期数 |
|---|---|---|---|---|
| L0 | 进程内 `_CacheEntry` | Dynamo 帧编译结果 + guard 树 | `code` 对象 + `RootGuardManager`（含 11 字段 `GlobalStateGuard`） | 071、072 |
| **L2** | `aotautograd/<key>/<sha>` | **AOTAutograd 结果：前反向切分 + 指向 L1 的索引** | **L1 全部 + `autograd_config` / `grad_enabled` / `autocast_state` / hook 哈希 / 内存预算** | **本期** |
| L1 | `fxgraph/<k[1:3]>/<k>/<sha>` | 单张前向或反向图的 `CompiledFxGraph` | `FxGraphHashDetails`（30 属性 → 659 行） | 067、068、073 |
| L3 | `*.cpp` / `*.so` | Inductor 编译出的具体 kernel 产物 | 生成码 hash | 053、064、067 |

注意执行顺序是 **L0 → L2 → L1 → L3**：Dynamo 编译出前向图后先问 L2；L2 命中则顺着提货单去 L1 取两张图；L2 失配才自己重做自动微分，此时 L1 仍可能命中（3.4 的 `budget` 行就是「L2 失配但 L1 命中」的活证据）。**所以四层不是严格串联的漏斗，L2→L1 这一段允许「上层 miss、下层 hit」**。

### 4.2 和前后各期的关联点

- **067（四层漏斗）**：本期把当时只看到 `autograd_cache_hit/miss/saved` 三个 counter 的 L2 黑盒拆开，给出了 key 组成、配料表与 L1 的耦合方向。
- **068（L1 配料表与 guard）**：L2 的 `AOTAutogradCacheDetails` 继承 `FxGraphHashDetails`，L2 的 659 行里有 623 行直接来自 L1 的 `inductor_config` 与 `inductor_config_comms`；动态 shape 下 L2 另有 `generate_guards_expression()`（`:1211-1222`）从 `ShapeEnv` 生成自己的 guard。
- **069（缓存命中污染 benchmark）**：L2 同样受冷热影响，且 `enable_autograd_cache=False` 只关 L2、不关 L1，做 benchmark 清洗时这是一根独立的旋钮。
- **070/072/073（全局状态与三张清单）**：本期把 11 字段从 L0/L1 扩展到 L2，回答了池子里挂了三期的最高优先条；同时补上 L2 比 L1 多认的 `autograd_config`（`activation_memory_budget` 实测）。
- **063~066（export + AOT Inductor 部署链）**：那条链关心「编译产物怎么脱离 Python 运行」，L2 关心「编译产物怎么跨进程复用」，两者共享 Inductor 后端但关卡不同；`torch.compiler.config.force_disable_caches=True` 会同时关掉 L2（`should_use_local_autograd_cache()` 源码）。
- **需要 GPU 的迁移边界**：L2 配料表还含 `triton_kernel_source_codes`、`_check_triton_cache_version()`（`autograd_cache.py:890` 要求 triton ≥ 3.2.0），本机无 CUDA/triton，这部分**只读源码、未实测**；Triton/autotune 缓存层同样留作迁移推断。

---

## 5. 什么时候该用 / 不该用

| 场景 | 建议 | 原因 |
|---|---|---|
| 多次冷启动同一模型（训练重启、推理多进程 worker、CI 编译） | **开**（默认 `enable_autograd_cache=True`） | 省掉 joint graph 捕获 + 分区 + wrapper 构造，L1/L2 一起命中 |
| 只跑一次、随后丢弃产物 | 关掉无妨 | 写盘与哈希本身有成本；`force_disable_caches=True` 可一刀切 |
| 频繁拨动 `_functorch.config`（如 `activation_memory_budget` 调参） | 注意 L2 会反复失配 | L1 可能仍命中，但 L2 每次重做自动微分编译 |
| 开发期用 `torch_function` 子类 / `__torch_dispatch__` 做调试 | 无需手动关 L2 | L0 会保守拦截（11/11），L1/L2 不会拿到错误 key |
| 严格可复现基准 | 固定 `TORCHINDUCTOR_CACHE_DIR` + 清冷热档 | 见 069：首次编译可占 99% 以上耗时 |

---

## 6. 常见坑

1. **关掉梯度后不能再调用 `.backward()`**：`torch.set_grad_enabled(False)` 下 `out.requires_grad` 为 `False`，直接 `out.sum().backward()` 会抛 `RuntimeError: element 0 of tensors does not require grad`。做 11 字段矩阵时必须按 `out.requires_grad` 分支，否则漏掉整个 `grad_mode` 格。
2. **`ac.log.setLevel(DEBUG)` 不是零成本的**：`_get_debug_lines_for_cache_key()` 用 `log.isEnabledFor(logging.DEBUG)` 做门控，一旦打开就会逐属性重算 659 行哈希（源码注释明说 `is expensive`），并且日志会灌进 stderr。抓配料表时接管 `ac.log.handlers` 并设 `propagate=False` 更干净；平时不要常开。
3. **`autograd_cache_bypass` 为 0 不代表没出问题**：L1 产物缺失走的是 `FXGraphCacheMiss` → 计入 `autograd_cache_miss`；`enable_autograd_cache=False` 则连 counter 都不产生。判断 L2 是否工作要看 `hit/miss/saved` 三者的有无，不能只看 `bypass`。
4. **不是所有 `_functorch.config` 旋钮都能在本机 CPU 上拨**：例如 `functionalize_rng_ops=True` 会调 `CUDARngStateHelper.get_torch_state_as_tuple()`，在无 CUDA 的机器上直接报 `RuntimeError: CUDA not available`。把这类结论标成「源码里看到的」，别当本机实测写。

---

## 7. 一句话总结

**L1 缓存「编译好的图」，L2 缓存「怎么把图切成可微的前反向」——它的 key 继承 L1 全部配料表再加一份 `autograd_config` 等 AOT 独有状态；L2 命中靠的是回 L1 取两张图，所以「提货单变而货架没变」可以发生，「货架空而提货单有效」不可能。**

---

## 8. 今日练习

把 `torch._functorch.config.activation_memory_budget` 依次设为 `0.5 → 0.25 → 1.0`，**共用同一个缓存目录**、每档一个独立进程。预测：每档 L1 counter、L2 counter、磁盘 `aotautograd/` 下 key 目录总数分别是多少？回到 `1.0` 时会不会产生第三份 L2 产物？

<details><summary>今日练习</summary>

答案：三档 L1 始终 `hit=2`（`activation_memory_budget` 不进 L1 的 `FxGraphHashDetails`）；`0.5` 与 `0.25` 各产生一次 `L2 miss=1+saved=1`、key 各不相同，磁盘 L2 key 目录从 1→2→3；回到 `1.0` 时 key 与最初基线一致，`L2 hit=1`、无新增产物，目录总数停在 3。

```python
"""今日练习参考答案：拨动 activation_memory_budget 0.5 → 0.25 → 1.0。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = tempfile.mkdtemp(prefix="t074_ex_")
WORKER = r'''
import json, os, sys, torch
from torch._functorch import config as acfg
from torch._functorch._aot_autograd import autograd_cache as ac
from torch._dynamo.utils import counters as c
KA = []
_o = ac.autograd_cache_key
ac.autograd_cache_key = lambda *a, **k: (lambda r: (KA.append(r[0]), r)[1])(_o(*a, **k))
b = float(sys.argv[1])
acfg.activation_memory_budget = b
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
out = torch.compile(lambda inp: (inp @ W).relu())(x)
out.sum().backward()
fx = {k: v for k, v in c.get("inductor", {}).items() if "fxgraph_cache" in k}
aot = {k: v for k, v in c.get("aot_autograd", {}).items() if k.startswith("autograd_cache")}
print("RES", json.dumps({"fx": fx, "aot": aot, "ka": KA}, sort_keys=True))
'''


def run(b, cache):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
    p = subprocess.run([sys.executable, "-c", WORKER, str(b)], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RES ")][0][4:])


cache = os.path.join(ROOT, "shared")
os.makedirs(cache)
run(1.0, cache)
print("STEP budget | L1 | L2 | L2_KEYS_TOTAL | L2_KEY")
for b in (0.5, 0.25, 1.0):
    r = run(b, cache)
    fx = "+".join(f"{k.replace('fxgraph_cache_', '')}={v}" for k, v in sorted(r["fx"].items())) or "none"
    aot = "+".join(f"{k.replace('autograd_cache_', '')}={v}" for k, v in sorted(r["aot"].items())) or "none"
    keys = sum(len(fs) for _, _, fs in os.walk(os.path.join(cache, "aotautograd")))
    print(f"{b} | {fx} | {aot} | {keys} | {r['ka'][0][:12] if r['ka'] else '-'}")
```

```text
STEP budget | L1 | L2 | L2_KEYS_TOTAL | L2_KEY
0.5 | hit=2 | miss=1+saved=1 | 2 | altk345rasuv
0.25 | hit=2 | miss=1+saved=1 | 3 | anzpked72ijj
1.0 | hit=2 | hit=1 | 3 | awkvdq4hq6ek
```

要点：L2 key 里装的是 `autograd_config` 整份 pickle，所以任何影响自动微分的 `_functorch.config` 字段都会换提货单；但拨回原值会精确命中旧提货单，不会累积浪费。

</details>
