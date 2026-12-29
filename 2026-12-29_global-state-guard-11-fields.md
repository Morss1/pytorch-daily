# PyTorch 每日一课 · 第 072 期

## 全局状态守卫（GlobalStateGuard）：改一个全局开关，为什么整张编译图就失效了

- 日期：2026-12-29
- 难度：⭐⭐⭐⭐⭐
- 前置知识：Python 全局状态、`torch.compile` 基本用法（本期独立可读，不依赖前几期）
- 预计阅读时间：18 分钟
- 关联：第 067 期（编译缓存四层漏斗）、第 068 期（FX Graph Cache 配料表）、第 069 期（缓存命中对 benchmark 的污染）、第 070 期（2×2 对照与 `GlobalStateGuard` 11 字段）、第 071 期（Dynamo 帧缓存 guard 树）

> **结论先行**：`torch.compile` 编出来的产物不是「函数 $f$ 的机器码」，而是「$f$ + 当时那份全局开关快照」的机器码。本机 torch 2.14.0 全真跑 11 个全局字段：**11/11 全部让 L0 帧缓存 guard 失败，但只有 9 个改动 L1 FX Graph Cache 的 key**——`torch_function` 与 `torch_function_all_disabled` 只挡 L0，不换 L1 产物。这不是 bug，而是两层缓存各自关心「什么会影响正确性」的口径不同。

---

## 1. 这个领域解决什么问题

编译优化有一个容易被忽略的隐含前提：**同一段 Python 代码，在不同全局开关下并不是同一个程序。**

举三个不需要 GPU 就能验证的例子：

- `torch.set_num_threads(2)`：Inductor 在 CPU 上生成 `#pragma omp parallel num_threads(N)` 时，会把线程数写死在编译期生成码里（源码注释见 `codecache.py:1586-1589`）。线程数从 4 改成 2 还沿用旧产物，并行度就不对。
- `torch.set_default_dtype(torch.float64)`：图里任何 `dtype=None` 的 factory op 都会按环境默认 dtype 推导（`codecache.py:1606-1608`）。
- `torch.backends.cuda.matmul.allow_tf32 = True`：matmul 的 codegen 精度策略改变（`codecache.py:1610-1615`），即使当前机器没有 CUDA，这个布尔值也是进程级全局状态。

问题就来了：**Dynamo / Inductor 的缓存是跨调用、甚至跨进程复用的，而全局开关是随时可变的。**谁来保证「开关变了，旧产物不能被拿来用」？

这就是「全局状态守卫」这个领域要回答的问题。它不是某一个 API，而是三套彼此**不完全一致**的状态清单，分别守着编译链路上不同的门：

| 门 | 机制 | 状态清单 | 粒度 |
|---|---|---|---|
| L0 进程内帧缓存 | `GlobalStateGuard` | 11 字段 JSON | 每次调用前的准入检查 |
| 图分区失效 | `get_global_state_key()` | 10 元组 | 判断 graph region 能否复用 |
| L1 磁盘 FX Graph Cache | `FxGraphHashDetails` + `FxGraphCachePickler` | 659 行配料表 | 决定磁盘 key 的 SHA256 |

把这三张清单分清，很多「明明没改代码却重编译」「改了开关却还命中缓存」的怪现象就不再是玄学。

---

## 2. 核心思想：一张配方卡，三道门禁

把 `torch.compile` 想成一家中央厨房：

- **L0 帧缓存** = 灶台边贴的配方卡。开火前先扫一眼「口味牌」（全局状态）是不是和贴卡时一样，不一样就换一张卡。
- **L1 FX Graph Cache** = 中央备料库。料包的编号（key）由「菜谱 + 影响成品的机器/精度设置」哈希出来；编号相同就直接取料，不用重新备。
- **L2 AOTAutograd Cache** = 半成品冷库，存前后向切分结果。

关键的直觉落差在于：**灶台检查的口味牌比料包编号涵盖的字段更多。**灶台保守——只要 11 项里有一项变了就重新走一遍；料包编号只哈希那些真正可能改变生成码的字段。所以会出现「L0 判定失效、L1 却直接命中同一份产物」这种看似矛盾的结果。

本期用**同一个函数、同一份基础缓存快照、每个字段一个独立进程**把这 11 项逐一拨动，把两道门的判定直接并排放出来。

---

## 3. 在 PyTorch 中怎么用：11 字段逐个扰动实测

本机环境：torch 2.14.0，Apple M5 / arm64，**CPU only（无 CUDA）**。被测函数固定为 `lambda inp: (inp @ W).relu()`，$W$ 与输入都用 `manual_seed(0)` 固定，确保跨进程基础 key 一致。

### 3.1 先看清单本身：11 个字段，以及两处字段耦合

`GlobalStateGuard` 是 C++ 实现（`torch/_C/_dynamo/guards.pyi:13`），docstring 只有一句：`Guard on PyTorch global flags such as no_grad`，对外只暴露 `check()` 与 `reason()`；状态通过 `__getstate__()` 以 JSON 字符串导出。

```python
"""3.1：GlobalStateGuard 的 11 个字段，以及两个不可独立扰动的耦合字段。"""
import json
import torch
from torch._C._dynamo.guards import GlobalStateGuard

base = json.loads(GlobalStateGuard().__getstate__())
print("FIELD_COUNT", len(base))
for i, (k, v) in enumerate(base.items(), 1):
    vs = str(v)
    if len(vs) > 60:
        vs = vs[:57] + "..."
    print(f"  {i:2d}. {k} = {vs}")

print("DOC", GlobalStateGuard.__doc__)
print("CHECK", GlobalStateGuard().check(), "REASON", repr(GlobalStateGuard().reason()))

# 字段耦合：warn_only 与 ALL_DISABLED 都不能只翻一个字段
g = GlobalStateGuard()
torch.use_deterministic_algorithms(True, warn_only=True)
cur = json.loads(GlobalStateGuard().__getstate__())
print("WARN_ONLY_DIFF", [k for k in base if base[k] != cur[k]])
print("WARN_ONLY_REASON", repr(g.reason()))
torch.use_deterministic_algorithms(False, warn_only=False)

torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
cur = json.loads(GlobalStateGuard().__getstate__())
print("ALL_DISABLED_DIFF", [k for k in base if base[k] != cur[k]])
```

```text
FIELD_COUNT 11
   1. allow_bf16_reduce = 0
   2. allow_fp16_reduce = 0
   3. allow_tf32 = False
   4. autocast_state = {'cached_enabled': True, 'dtype': [15, 5, 5, 15, 5, 5, 15...
   5. default_dtype = 6
   6. deterministic_algorithms = False
   7. deterministic_algorithms_warn_only = False
   8. grad_mode = True
   9. num_threads = 4
  10. torch_function = True
  11. torch_function_all_disabled = False
DOC Guard on PyTorch global flags such as no_grad
CHECK True REASON ''
WARN_ONLY_DIFF ['deterministic_algorithms', 'deterministic_algorithms_warn_only']
WARN_ONLY_REASON 'deterministic_algorithms deterministic_algorithms_warn_only '
ALL_DISABLED_DIFF ['torch_function', 'torch_function_all_disabled']
```

注意 `WARN_ONLY_DIFF` 与 `ALL_DISABLED_DIFF`：**11 个字段不等于 11 个独立旋钮**。`use_deterministic_algorithms(True, warn_only=True)` 必然同时翻 `deterministic_algorithms`；`_TorchFunctionState.ALL_DISABLED` 必然同时翻 `torch_function`。这是读表时第一件要记住的事。

### 3.2 主实验：11 字段扰动全表

每个字段都在自己的子进程里跑，并且从同一份基础缓存快照 `copytree` 出发，流程固定为四步：

1. 基线状态编译并调用两次 → L1 命中基础 key，建立 `GlobalStateGuard` 快照；
2. 施加一个全局状态扰动；
3. 在**同一 L0 帧缓存**下再调一次 → 观察 guard `reason()`、L0 条目数与失败原因；
4. `torch._dynamo.reset()` 只清 L0，再调一次 → 观察 L1 的 `fxgraph_cache_hit/miss` 与 key 是否变化。

```python
"""3.2：11 个字段逐个扰动，独立进程 + 独立缓存副本，观测 L0 guard 与 L1 key。"""
import os
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="gsg_table_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)

CASE_SRC = r"""
import os, sys, json
import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.utils import counters
from torch._dynamo import eval_frame
from torch._inductor import codecache
KEYS = []
_orig = codecache.compiled_fx_graph_hash
def _wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); return key, lines
codecache.compiled_fx_graph_hash = _wrap
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def perturb(name):
    if name == "allow_bf16_reduce":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    elif name == "allow_fp16_reduce":
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    elif name == "allow_tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
    elif name == "autocast_state":
        torch.set_autocast_enabled("cpu", True)
        torch.set_autocast_cpu_dtype(torch.bfloat16)
    elif name == "default_dtype":
        torch.set_default_dtype(torch.float64)
    elif name == "deterministic_algorithms":
        torch.use_deterministic_algorithms(True)
    elif name == "deterministic_algorithms_warn_only":
        torch.use_deterministic_algorithms(True, warn_only=True)
    elif name == "grad_mode":
        torch.set_grad_enabled(False)
    elif name == "num_threads":
        torch.set_num_threads(2)
    elif name == "torch_function":
        torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
    elif name == "torch_function_all_disabled":
        torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
fn(X); fn(X)
base_state = json.loads(GlobalStateGuard().__getstate__())
base_key = KEYS[0]
guard = GlobalStateGuard()
c0 = counters["inductor"]
h0, m0 = int(c0["fxgraph_cache_hit"]), int(c0["fxgraph_cache_miss"])
perturb(sys.argv[1])
cur = json.loads(GlobalStateGuard().__getstate__())
diff = ",".join(k for k in base_state if base_state[k] != cur[k]) or "NONE"
reason = guard.reason().strip() or "NONE"
fn(X)
entries = eval_frame._get_total_cache_entry_count(_f)
gf = [str(e).strip().split("GLOBAL_STATE changed: ")[-1] for d in torch._dynamo.guard_failures.values() for e in d]
torch._dynamo.reset()
fn(X)
c1 = counters["inductor"]
hit, miss = int(c1["fxgraph_cache_hit"]) - h0, int(c1["fxgraph_cache_miss"]) - m0
changed = any(k != base_key for k in KEYS[1:])
print(f"ROW|{sys.argv[1]}|{diff}|{guard.check()}|{reason}|{entries}|{';'.join(gf) or 'NONE'}|{hit}|{miss}|{changed}")
"""

CASE = os.path.join(ROOT, "case.py")
with open(CASE, "w") as f:
    f.write(CASE_SRC)


def run(cache_dir, *args):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache_dir)
    env.pop("TORCH_LOGS", None)
    p = subprocess.run([PY, CASE, *args], env=env, capture_output=True, text=True)
    if p.returncode:
        print("FAIL", args, p.stderr[-2000:])
        sys.exit(1)
    return p.stdout.strip()


print(run(BASE, "NONE"))
FIELDS = [
    "allow_bf16_reduce", "allow_fp16_reduce", "allow_tf32", "autocast_state",
    "default_dtype", "deterministic_algorithms", "deterministic_algorithms_warn_only",
    "grad_mode", "num_threads", "torch_function", "torch_function_all_disabled",
]
for name in FIELDS:
    d = os.path.join(ROOT, name)
    shutil.copytree(BASE, d)
    print(run(d, name))
```

```text
ROW|NONE|NONE|True|NONE|1|NONE|1|0|False
ROW|allow_bf16_reduce|allow_bf16_reduce|False|allow_bf16_reduce|2|allow_bf16_reduce|1|1|True
ROW|allow_fp16_reduce|allow_fp16_reduce|False|allow_fp16_reduce|2|allow_fp16_reduce|1|1|True
ROW|allow_tf32|allow_tf32|False|allow_tf32|2|allow_tf32|1|1|True
ROW|autocast_state|autocast_state|False|autocast(cpu)_enabled|2|autocast(cpu)_enabled|1|1|True
ROW|default_dtype|default_dtype|False|default_dtype|2|default_dtype|1|1|True
ROW|deterministic_algorithms|deterministic_algorithms|False|deterministic_algorithms|2|deterministic_algorithms|1|1|True
ROW|deterministic_algorithms_warn_only|deterministic_algorithms,deterministic_algorithms_warn_only|False|deterministic_algorithms deterministic_algorithms_warn_only|2|deterministic_algorithms deterministic_algorithms_warn_only|1|1|True
ROW|grad_mode|grad_mode|False|grad_mode|2|grad_mode|1|1|True
ROW|num_threads|num_threads|False|num_threads|2|num_threads|1|1|True
ROW|torch_function|torch_function|False|torch_function|2|torch_function|2|0|False
ROW|torch_function_all_disabled|torch_function,torch_function_all_disabled|False|torch_function|2|torch_function|2|0|False
```

把 `ROW|` 后的 10 列还原成表（`DIFF` = 状态 JSON 中变化的字段，`GUARD` = 基线快照 `check()`，`GF` = L0 失败原因，`ENTRIES` = L0 条目数，`HIT/MISS` = L1 命中/未命中，`KEY?` = L1 key 是否改变）：

| 扰动字段 | `DIFF` | `GUARD` | L0 `GF` | L0 条目 | L1 HIT/MISS | L1 key 变? |
|---|---|---|---|---:|---:|---|
| 无扰动 | NONE | True | NONE | 1 | 1 / 0 | 否 |
| `allow_bf16_reduce` | 本字段 | False | `allow_bf16_reduce` | 2 | 1 / 1 | **是** |
| `allow_fp16_reduce` | 本字段 | False | `allow_fp16_reduce` | 2 | 1 / 1 | **是** |
| `allow_tf32` | 本字段 | False | `allow_tf32` | 2 | 1 / 1 | **是** |
| `autocast_state` | 本字段 | False | `autocast(cpu)_enabled` | 2 | 1 / 1 | **是** |
| `default_dtype` | 本字段 | False | `default_dtype` | 2 | 1 / 1 | **是** |
| `deterministic_algorithms` | 本字段 | False | `deterministic_algorithms` | 2 | 1 / 1 | **是** |
| `deterministic_algorithms_warn_only` | 两字段 | False | 两字段同时 | 2 | 1 / 1 | **是** |
| `grad_mode` | 本字段 | False | `grad_mode` | 2 | 1 / 1 | **是** |
| `num_threads` | 本字段 | False | `num_threads` | 2 | 1 / 1 | **是** |
| `torch_function` | 本字段 | False | `torch_function` | 2 | **2 / 0** | **否** |
| `torch_function_all_disabled` | 两字段 | False | `torch_function` | 2 | **2 / 0** | **否** |

三个读数值得停下来看：

1. **11/11 全部 L0 失败**：`GLOBAL_STATE changed: <字段名>`，L0 条目从 1 涨到 2。L0 对 11 个字段一视同仁。
2. **9 个换 key，2 个不换**：`torch_function` 两行 L1 是 `2 hit / 0 miss`，也就是扰动前后复用了同一个磁盘产物。
3. **`reason()` 不是 JSON 字段名**：`autocast_state` 的失败原因细化为 `autocast(cpu)_enabled`；`torch_function_all_disabled` 的失败原因只报 `torch_function`——C++ 侧按更细的语义位产 reason，和 `__getstate__()` 的字段粒度不完全对齐（标「本机实测」，C++ 内部实现未在本机源码中展开）。

### 3.3 拆开配料表：每个字段到底改了哪一行

068 期拆过 `fxgraph/` 下的 `CompiledFxGraph` pickle：它带的 `_fx_graph_cache_debug_lines` 是一份 659 行的「配料表」，逐行记录图、输入元数据、`fx_kwargs`、`inductor_config` 与全局设置。下面把每个新 key 的配料表与基线逐行 diff，直接看是谁在改 key。

```python
"""3.3：拆开新 key 的 pickle 配料表，定位每个字段到底改了哪一行。"""
import glob
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="gsg_attr_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)

CASE_SRC = r"""
import os, sys, json
import torch
from torch._inductor import codecache
KEYS = []
_orig = codecache.compiled_fx_graph_hash
def _wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); return key, lines
codecache.compiled_fx_graph_hash = _wrap
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def perturb(name):
    if name == "allow_bf16_reduce":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    elif name == "allow_fp16_reduce":
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    elif name == "allow_tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
    elif name == "autocast_state":
        torch.set_autocast_enabled("cpu", True)
        torch.set_autocast_cpu_dtype(torch.bfloat16)
    elif name == "default_dtype":
        torch.set_default_dtype(torch.float64)
    elif name == "deterministic_algorithms":
        torch.use_deterministic_algorithms(True)
    elif name == "deterministic_algorithms_warn_only":
        torch.use_deterministic_algorithms(True, warn_only=True)
    elif name == "grad_mode":
        torch.set_grad_enabled(False)
    elif name == "num_threads":
        torch.set_num_threads(2)
    elif name == "torch_function":
        torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
    elif name == "torch_function_all_disabled":
        torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
fn(X); fn(X)
perturb(sys.argv[1])
fn(X)
print("BASE_KEY", KEYS[0])
"""

CASE = os.path.join(ROOT, "case.py")
with open(CASE, "w") as f:
    f.write(CASE_SRC)


def run(cache_dir, *args):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache_dir)
    env.pop("TORCH_LOGS", None)
    p = subprocess.run([PY, CASE, *args], env=env, capture_output=True, text=True)
    if p.returncode:
        print("FAIL", args, p.stderr[-2000:])
        sys.exit(1)
    return p.stdout.strip()


def lines(cache_dir, key):
    ps = sorted(glob.glob(os.path.join(cache_dir, "fxgraph", key[1:3], key, "*")))
    return pickle.load(open(ps[0], "rb"))._fx_graph_cache_debug_lines if ps else None


def keys(cache_dir):
    return sorted({
        os.path.basename(os.path.dirname(p))
        for p in glob.glob(os.path.join(cache_dir, "fxgraph", "*", "*", "*"))
    })


def strip(line):
    return line.split("] ", 1)[-1].strip().replace("\n", " | ")


out = run(BASE, "NONE")
base_key = out.split()[1]
base = lines(BASE, base_key)
print("BASE_LINES", len(base))

FIELDS = [
    "allow_bf16_reduce", "allow_fp16_reduce", "allow_tf32", "autocast_state",
    "default_dtype", "deterministic_algorithms", "deterministic_algorithms_warn_only",
    "grad_mode", "num_threads", "torch_function", "torch_function_all_disabled",
]
for name in FIELDS:
    d = os.path.join(ROOT, name)
    shutil.copytree(BASE, d)
    run(d, name)
    new = [k for k in keys(d) if k != base_key]
    if not new:
        print(f"ATTR|{name}|NO_NEW_KEY")
        continue
    ol = lines(d, new[0])
    # L10 是 get_decomp_fn 的函数对象内存地址，每次进程不同，不属于状态差异
    diffs = [i for i, (a, b) in enumerate(zip(base, ol)) if a != b and i != 10]
    tag = diffs[0] if diffs else -1
    detail = ""
    if tag >= 0:
        if tag == 0:
            detail = "GM_CHANGED" if name == "autocast_state" else "GM_INFERENCE_ARGS"
        else:
            detail = strip(ol[tag])[:90]
    print(f"ATTR|{name}|LINES {','.join(map(str, diffs))}|{detail}")
```

```text
BASE_LINES 659
ATTR|allow_bf16_reduce|LINES 20|cuda_matmul_settings: ('none', True, False)
ATTR|allow_fp16_reduce|LINES 20|cuda_matmul_settings: ('none', False, True)
ATTR|allow_tf32|LINES 20|cuda_matmul_settings: ('tf32', True, True)
ATTR|autocast_state|LINES 0|GM_CHANGED
ATTR|default_dtype|LINES 19|default_dtype: torch.float64
ATTR|deterministic_algorithms|LINES 15,208|deterministic_algorithms_settings: (True, False, True)
ATTR|deterministic_algorithms_warn_only|LINES 15,208|deterministic_algorithms_settings: (True, True, True)
ATTR|grad_mode|LINES 0,12|GM_INFERENCE_ARGS
ATTR|num_threads|LINES 16|cpp_runtime_thread_count: 2
ATTR|torch_function|NO_NEW_KEY
ATTR|torch_function_all_disabled|NO_NEW_KEY
```

`L10` 是 `fx_kwargs[get_decomp_fn]` 的函数对象内存地址，每次进程都不同，但真实 key 跨进程稳定（`FxGraphCachePickler` 按函数身份而非地址 pickle），所以归因时把它排除。剩下的差异干净得几乎像教科书：

| 字段 | 配料表差异行 | 变化内容 |
|---|---|---|
| `allow_bf16_reduce` | L20 | `cuda_matmul_settings` 第 3 位 `True → False` |
| `allow_fp16_reduce` | L20 | `cuda_matmul_settings` 第 2 位 `True → False` |
| `allow_tf32` | L20 | `cuda_matmul_settings` 第 1 位 `'none' → 'tf32'` |
| `autocast_state` | L0 | ATen 图本身多了 `prims.convert_element_type`（bf16） |
| `default_dtype` | L19 | `default_dtype: torch.float32 → torch.float64` |
| `deterministic_algorithms` | L15, L208 | `deterministic_algorithms_settings` 与 `inductor_config[deterministic]` |
| `deterministic_algorithms_warn_only` | L15, L208 | `deterministic_algorithms_settings` 第 2 位 + `deterministic` |
| `grad_mode` | L0, L12 | 图入口 `primals_* → arg*` 且 `fx_kwargs[is_inference]: False → True` |
| `num_threads` | L16 | `cpp_runtime_thread_count: 4 → 2` |
| `torch_function*` | — | 无新 key |

对照源码（`codecache.py`，本机 2.14.0，标「源码」）：L15 对应 `:1580-1584` 的 `deterministic_algorithms_settings`；L16 对应 `:1590-1595` 的 `cpp_runtime_thread_count`；L19 对应 `:1608` 的 `default_dtype`；L20 对应 `:1610-1615` 的 `cuda_matmul_settings`。`torch_function` 两项**不在这份 `FxGraphHashDetails` 的任何字段里**——这就是「L0 挡住、L1 复用」的物理原因。

### 3.4 解耦与回滚：把开关拨回去会怎样

再看两个动态场景，确认这不是「一次扰动」的偶然：

```python
"""3.4：L0 与 L1 的状态契约解耦 —— 只挡 L0 的字段，以及把状态改回去。"""
import os
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="gsg_dec_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=BASE)
env.pop("TORCH_LOGS", None)


def run(code):
    p = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True)
    if p.returncode:
        print("FAIL", p.stderr[-2000:])
        sys.exit(1)
    return p.stdout.strip()


PRELUDE = r"""
import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.utils import counters
from torch._dynamo import eval_frame
from torch._inductor import codecache
KEYS = []
_orig = codecache.compiled_fx_graph_hash
def _wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); return key, lines
codecache.compiled_fx_graph_hash = _wrap
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def ic():
    c = counters["inductor"]
    return int(c["fxgraph_cache_hit"]), int(c["fxgraph_cache_miss"])
def ent(): return eval_frame._get_total_cache_entry_count(_f)
def frames(): return int(counters["frames"]["total"])
def gf():
    return [str(e).strip().split("GLOBAL_STATE changed: ")[-1]
            for d in torch._dynamo.guard_failures.values() for e in d]
"""

print(run(PRELUDE + """
fn(X); fn(X)
print("INIT", "ENTRIES", ent(), "FRAMES", frames(), "IC", ic(), "KEY0", KEYS[0][:12])
"""))

CASES = [
    ("A_torch_function", r"""
fn(X); fn(X)
h0, m0 = ic()
snap = GlobalStateGuard()
torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
fn(X)
print("PERTURB", "CHECK", snap.check(), "GF", gf(), "ENTRIES", ent(), "IC", ic())
torch._dynamo.reset()
fn(X)
h1, m1 = ic()
print("L1_AFTER", "HIT", h1 - h0, "MISS", m1 - m0, "SAME_KEY", all(k == KEYS[0] for k in KEYS[1:]))
torch._C._set_torch_function_state(torch._C._TorchFunctionState.ENABLED)
fn(X)
print("RESTORE", "GF", gf(), "ENTRIES", ent(), "FRAMES", frames(), "KEY_COUNT", len(set(KEYS)))
"""),
    ("B_num_threads", r"""
fn(X); fn(X)
h0, m0 = ic()
torch.set_num_threads(2)
fn(X)
h1, m1 = ic()
print("T2", "GF", gf(), "ENTRIES", ent(), "L1_HIT", h1 - h0, "L1_MISS", m1 - m0, "KEY_DIFF", KEYS[1] != KEYS[0])
torch.set_num_threads(4)
fn(X)
h2, m2 = ic()
print("T4", "GF", gf(), "ENTRIES", ent(), "L1_HIT", h2 - h1, "L1_MISS", m2 - m1, "LOOKUPS", len(KEYS))
"""),
]

for tag, body in CASES:
    d = os.path.join(ROOT, tag)
    shutil.copytree(BASE, d)
    env["TORCHINDUCTOR_CACHE_DIR"] = d
    print(run(PRELUDE + body))
```

```text
INIT ENTRIES 1 FRAMES 1 IC (0, 1) KEY0 fhn33atxukpq
PERTURB CHECK False GF ['torch_function'] ENTRIES 2 IC (2, 0)
L1_AFTER HIT 2 MISS 0 SAME_KEY True
RESTORE GF ['torch_function'] ENTRIES 2 FRAMES 4 KEY_COUNT 1
T2 GF ['num_threads'] ENTRIES 2 L1_HIT 0 L1_MISS 1 KEY_DIFF True
T4 GF ['num_threads'] ENTRIES 2 L1_HIT 0 L1_MISS 0 LOOKUPS 2
```

- **场景 A（`torch_function`）**：扰动后 `snap.check()=False`、L0 条目 2、L1 全命中且 `KEY_COUNT 1`（磁盘上始终只有 1 个 key）；拨回 `ENABLED` 后又触发一次 L0 guard 失败（`FRAMES 4`），但磁盘 key 仍只有 1 个。→ 它只是 L0 的「门禁」，与产物身份无关。
- **场景 B（`num_threads`）**：`4 → 2` 时 L0 失败 + L1 miss + 新 key；拨回 `4` 时 L0 直接命中原来那条 4 线程的条目（`ENTRIES` 仍 2、`LOOKUPS` 仍 2，连 L1 都没再查），磁盘上两份产物各归其位。→ **状态是可回滚的，不会每切一次就堆一份新产物**。

---

## 4. 围绕该领域展开

### 4.1 三张清单，为什么不是同一张

源码里能直接查到三份不同的全局状态定义（均为本机 torch 2.14.0，标「源码」）：

| 定义位置 | 形式 | 用途 | 与 11 字段的差别 |
|---|---|---|---|
| `torch/_C/_dynamo/guards.pyi:13` | `GlobalStateGuard`，11 字段 JSON | L0 帧缓存的 `GLOBAL_STATE` guard | 含 `autocast_state`、`torch_function*`、`allow_tf32` |
| `torch/_dynamo/graph_region_tracker.py:153-165` | `get_global_state_key()`，10 元组 | 图分区复用判定 | 含 `is_inference_mode_enabled()`、`saved_tensors_hooks`，**不含** autocast / torch_function / tf32 |
| `torch/_inductor/codecache.py:1580-1651` | `FxGraphHashDetails` | L1 磁盘 key | 只取真正影响 codegen 的全局项，另叠加整份 `inductor_config` 与 `torch_key()` |

```py
# 源码摘录：torch/_dynamo/graph_region_tracker.py:153-165（本机 2.14.0）
def get_global_state_key() -> GlobalStateKey:
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.get_num_threads(),
        torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
        torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
        torch.get_default_dtype(),
        torch.are_deterministic_algorithms_enabled(),
        torch._C._get_cublas_allow_tf32(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch._C._autograd._saved_tensors_hooks_is_enabled(),
    )
# 其余键略
```

三张清单不一致是设计取舍，而不是疏漏：L0 追求「绝不放行可能受影响的调用」，L1 追求「不因无关状态浪费磁盘与编译时间」。理解这一点，就能预判「哪些改动会制造新产物，哪些只会多一次 guard 检查」。

### 4.2 保守 key 的经济学

`default_dtype` 是最好的例子：本期被测函数里 $W$ 和输入都是明确的 `float32`，一个 `dtype=None` 的 factory op 都没有，理论上 `float64` 对它毫无影响。但 `FxGraphHashDetails.default_dtype` 是**无条件**写进 key 的（`:1608`），所以照样换 key、照样重编译一份字节级相同的产物。

这是典型的**假阳率换零假阴**：哈希一次全局布尔比证明「这张图对某个全局开关不敏感」便宜太多了，尤其在图里可能藏着自定义算子或未知 lowering 的时候。对本机开发者的实际含义是：**不要把 `torch.set_default_dtype` / `set_num_threads` 放在 benchmark 计时循环里**，否则你会为每次状态切换付一次真编译。

### 4.3 没有 CUDA，为什么 `allow_tf32` 照样换 key

本机是 CPU-only，但 `allow_tf32`、`allow_fp16_reduce`、`allow_bf16_reduce` 三个字段全都能改 L1 key。原因在 `backends/cuda/__init__.py:158-214`：这些开关直接读写 C++ 全局布尔（`torch._C._set_cublas_allow_tf32` 等），不看当前有没有 GPU；`FxGraphHashDetails.cuda_matmul_settings` 也无条件采样它们（`:1611-1615`）。

> **证据边界**：字段变化、guard 失败与 key 变化均为本机 CPU 真跑；「这组字段本意服务于 cuBLAS/CUTLASS 的 CUDA codegen」来自源码注释，本机无 CUDA，未实测 GPU 上生成码的差异。跨硬件迁移到其他加速器时，等价的精度开关是否进入缓存 key 需在该后端单独验证。

### 4.4 与前几期的连接

| 期数 | 讲什么 | 与本期的关系 |
|---|---|---|
| 067 | 编译缓存四层漏斗 | 本期定位 L0 与 L1 各自的「全局状态口径」，解释漏斗为什么会在这两层分叉 |
| 068 | `CompiledFxGraph` 配料表 | 本期用 659 行配料表逐行归因 9 个字段的 key 变化，补齐 068 未做的全局项 |
| 069 | 缓存命中污染 benchmark | 本期给出造成「隐藏重编译」的具体字段清单与回滚行为 |
| 070 | 2×2 对照、`GlobalStateGuard` 11 字段 | 070 只实测了 `grad_mode` 与 `num_threads` 两格；本期把 11 格补全，并证实 `reset()` 与状态变化的职责分离 |
| 071 | Dynamo 帧缓存 guard 树 | 本期把 `RootGuardManager` 里的 `GLOBAL_STATE` 叶子展开成 11 个字段，打通 L0 树到 L1 key 的链路 |

### 4.5 工程实践：怎么建一个不被全局状态污染的基线

按「先设状态 → 再热身 → 再计时」的顺序，且**每次切换全局状态都视为一次新的编译上下文**：

1. 在进程启动时一次性设好 `set_num_threads` / `set_default_dtype` / `allow_tf32` / `torch.use_deterministic_algorithms`，之后不再改。
2. 计时前先跑 2~3 次热身，把 L0、L1、L2 全部喂热；不要用第一次调用的数字（069 期量到首次可占总耗时 99% 以上）。
3. 需要对比两种全局配置时，**优先用两个独立进程 + 各自独立的 `TORCHINDUCTOR_CACHE_DIR`**；同进程切换虽然可回滚（3.4 场景 B），但 `guard_failures` 会留下记录、L0 会多占条目。
4. 排查「为什么突然重编译」时，先看 `torch._dynamo.guard_failures` 的 `GLOBAL_STATE changed:` 原因，再决定要不要 `reset()`——`reset()` 会把现场一起抹掉（070 期踩过）。

---

## 5. 什么时候该用 / 不该用

**该用这套知识：**

- 编译缓存命中率调优：判断某个环境开关该放在进程启动参数里，还是可以安全地在运行时切换。
- 写可复现的性能基线：冻结全局状态，避免「同一份代码跑出两套编译产物」。
- 排查 `torch.compile` 的莫名重编译与磁盘缓存膨胀，尤其是 CI 里多个测试Sequential共享一个进程时。
- 给自定义后端做适配：确认哪些宿主全局开关必须进你自己的 cache key（接 061/039 的算子注册线）。

**不该用：**

- 不要为了「清缓存」在业务热路径调 `torch._dynamo.reset()`：它只清 L0、不清磁盘，还会抹掉 `guard_failures` 诊断信息。
- 不要把 `GlobalStateGuard` 当业务状态管理器：它是编译器的内部不变量检查，字段与语义随版本变动（本期全部结论绑定 torch 2.14.0）。
- 不要在训练/推理的每步之间反复切 `no_grad`、`autocast`、`num_threads`：每一次切换都是一次 L0 guard 失败与一次重图分派，得不偿失。

---

## 6. 常见坑

1. **`reason()` 带尾空格，且不等于字段名**：`autocast_state` 报 `'autocast(cpu)_enabled '`，`torch_function_all_disabled` 只报 `'torch_function '`。做精确判断要 `.strip()`，并且别假设它和 `__getstate__()` 的键一一对应。
2. **11 字段只有 10 个独立旋钮**：`warn_only=True` 强制带 `deterministic_algorithms=True`，`ALL_DISABLED` 强制带 `torch_function=False`（3.1 实测）。设计「单字段扰动」实验时必须承认这组耦合，否则会误报「一个扰动翻了两个字段」。
3. **给子进程设 `TORCH_LOGS=""` 会让 torch 2.14 启动失败**：报 `AttributeError: 'dict' object has no attribute 'get_log_level_pairs'`（空串把日志状态对象覆盖成 dict）。要清日志就用 `env.pop("TORCH_LOGS", None)`，不要赋空字符串。
4. **`reset()` 不等于「恢复默认状态」**：`torch/_dynamo/__init__.py:141-143` 的 docstring 明说 `It does NOT affect any file system caches`；它只清进程内帧缓存与 `guard_failures`。想验证磁盘缓存干净，得换 `TORCHINDUCTOR_CACHE_DIR`。
5. **别把 L0 guard 失败等同于「生成了新产物」**：`torch_function` 两行就是反例（3.2/3.4）。判断磁盘成本要看 `fxgraph_cache_miss` 与 `fxgraph/` 下的 key 个数，不是看 L0 条目数。

---

## 7. 一句话总结

`GlobalStateGuard` 的 11 个字段是 L0 帧缓存的「全量口味牌」，而 L1 FX Graph Cache 只把其中影响生成码的 9 项哈希进配方编号——分清这两张清单，才能解释为什么改一个全局开关会重编译、为什么有些改动只挡门不产新包，以及怎么把全局状态从 benchmark 的噪声源里隔离出去。

---

## 8. 今日练习

把 `torch.backends.cuda.matmul.allow_tf32` 从默认 `False` 拨到 `True`、再拨回 `False`，全程只调同一个 `torch.compile` 函数。问：

1. 两次拨动的 `GlobalStateGuard` 快照 `check()` 与 L0 `guard_failures` 分别是什么？
2. L0 条目数、编译次数 `counters["frames"]["total"]`、`fxgraph/` 下的磁盘 key 个数最终是多少？
3. 为什么拨回 `False` 之后没有出现第三份编译产物？

<details>
<summary>今日练习 · 参考答案</summary>

```python
"""今日练习参考答案：allow_tf32 走一圈 False -> True -> False。"""
import os
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="gsg_ex_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)
env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=BASE)
env.pop("TORCH_LOGS", None)


def run(code):
    p = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True)
    if p.returncode:
        print("FAIL", p.stderr[-2000:])
        sys.exit(1)
    return p.stdout.strip()


PRELUDE = r"""
import glob, torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.utils import counters
from torch._dynamo import eval_frame
from torch._inductor import codecache
KEYS = []
_orig = codecache.compiled_fx_graph_hash
def _wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); return key, lines
codecache.compiled_fx_graph_hash = _wrap
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def ic():
    c = counters["inductor"]
    return int(c["fxgraph_cache_hit"]), int(c["fxgraph_cache_miss"])
def ent(): return eval_frame._get_total_cache_entry_count(_f)
def frames(): return int(counters["frames"]["total"])
def gf():
    return [str(e).strip().split("GLOBAL_STATE changed: ")[-1]
            for d in torch._dynamo.guard_failures.values() for e in d]
def nkeys():
    return len({p.split("/")[-2] for p in glob.glob(os.environ["TORCHINDUCTOR_CACHE_DIR"] + "/fxgraph/*/*/*")})
"""

print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
print("BASE", "ENTRIES", ent(), "IC", ic(), "DISK_KEYS", nkeys())
"""))

d = os.path.join(ROOT, "case")
shutil.copytree(BASE, d)
env["TORCHINDUCTOR_CACHE_DIR"] = d
print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
snap = GlobalStateGuard()
torch.backends.cuda.matmul.allow_tf32 = True
fn(X)
print("TRUE", "CHECK", snap.check(), "GF", gf(), "ENTRIES", ent(), "IC", ic(), "DISK_KEYS", nkeys())
torch.backends.cuda.matmul.allow_tf32 = False
fn(X)
print("FALSE", "CHECK", snap.check(), "GF", gf(), "ENTRIES", ent(), "FRAMES", frames(), "IC", ic(), "DISK_KEYS", nkeys())
"""))
```

```text
BASE ENTRIES 1 IC (0, 1) DISK_KEYS 1
TRUE CHECK False GF ['allow_tf32'] ENTRIES 2 IC (1, 1) DISK_KEYS 2
FALSE CHECK True GF ['allow_tf32'] ENTRIES 2 FRAMES 2 IC (1, 1) DISK_KEYS 2
```

`TRUE` 行：`check()=False`、`GF=['allow_tf32']`、L0 条目 2、`IC=(1,1)`、磁盘 key 2。`FALSE` 行：`check()=True`、L0 条目仍是 2、`FRAMES=2`（没有第三次编译）、`IC=(1,1)` 不变、磁盘 key 仍是 2。

原因：L0 里同时留着 `allow_tf32=False` 与 `allow_tf32=True` 两张配方卡（3.4 场景 B 同理），拨回 `False` 时直接命中第一张卡，既不触发新编译，也不再查询 L1，自然不会制造第三份产物。这与 070 期「`reset()` 不改任何编译条件」的结论拼在一起，就是完整的「状态 → 门禁 → 产物」闭环。
</details>
