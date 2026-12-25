# PyTorch 每日一课 · 第 070 期

## 编译上下文与 cache key —— 2×2 对照证明谁在制造第二张图

**日期**：2026-12-25　**难度**：⭐⭐⭐⭐　**前置知识**：`torch.compile` 基本用法（第 003 期）、编译缓存四层漏斗（第 067 期）、FX Graph Cache 的 key 与 guard（第 068 期）、benchmark 的首次偏差（第 069 期）
**预计阅读时间**：22 分钟
**关联**：第 069 期 · 直接回答其练习「grad 模式 vs `reset()` 谁导致新 key」；第 068 期 · `fx_kwargs` 与 `_fx_graph_cache_key` 的具体组成；第 067 期 · `reset()` 只对应 L0 层；第 037 期 · 基线必须固定上下文；第 063 期 · `torch.export` 对上下文变化的态度

---

## 一、这个领域解决什么问题

第 069 期留下一个没验证的推断：在 `with torch.no_grad():` 里预热完之后，只要把 `torch._dynamo.reset()` 挪到 `no_grad` 外面，缓存条目就从 1 变成 2、多出一张 `primals_1` 入口的图。当时的问题是——**到底是 `reset()` 制造了新 key，还是 `no_grad` 退出制造了新 key？**

这个问题看似只是两个 API 的因果归属，实际指向一个更大的领域：**编译上下文（compilation context）怎么进入 cache key**。

`torch.compile` 的缓存不是「同一段 Python 代码 = 同一份产物」。它要回答的是「在**什么条件下**这份产物才合法」：输入 shape、dtype、全局编译旋钮，以及 `grad_mode`、`autocast`、`num_threads`、`allow_tf32` 这些**全局状态**。任何一项变了，旧产物即使还在磁盘上，也不能再用；Dynamo 会先把 guard 判失败，再重新捕获、重新算 key。

而 `torch._dynamo.reset()` 是另一个维度的东西：它清的是**进程内的记忆**，不是**编译条件**。两者被混为一谈，会直接导致两类事故：

1. 拿 `reset()` 当「冷启动按钮」，结果一调用就从磁盘秒命中，测出的根本不是冷启动；
2. 在 benchmark 里把 `reset()` 和 `no_grad` 退出一起挪动，误以为是 `reset()` 让 compile 变慢，其实真正改动的是全局状态。

本期用一组 **2×2 对照**把两个因素彻底拆开，再顺着 guard 失败原因一路拆到 pickle 的 `fx_kwargs` 与 `_fx_graph_cache_key`，最后证明这不是 `grad_mode` 的孤例，而是 `GlobalStateGuard` 一整张表的通用机制。

> 证据边界：本期所有 counter、guard 失败原因、缓存条目、pickle 内容与判定标签全部在**本机 torch 2.14.0 / Apple M5 / CPU** 真跑（scratch-070），负载是两层 `Linear(64,64)` + `tanh`、输入 `(16, 64)`；无 CUDA。文中标「源码」处来自本机安装的 torch 2.14.0 文件，标「推断」处为机制解释。

---

## 二、核心思想：三层分工，别把「清记忆」当成「改条件」

把编译缓存想成一家**按菜谱出餐的中央厨房**，分成三个互不相同的东西：

| 层 | 类比 | 实体 | 谁会动它 |
|---|---|---|---|
| **L0 进程内帧缓存** | 服务员脑子里的菜单 | Dynamo `code_cache` / `output_codes` | `torch._dynamo.reset()` **只清这一层** |
| **全局状态 guard** | 进店时的身份核验表 | `GlobalStateGuard`（含 `grad_mode` 等 11 个字段） | `no_grad`、`set_num_threads`、autocast… |
| **磁盘 FX Graph Cache** | 厨房的菜谱柜 | `fxgraph/<key>/<sha256(pickle)>` | 上下文变化 → guard 失败 → 新 key 新条目 |

关键认知有三条：

1. **`reset()` 不改任何核验条件**。它只是让服务员「把脑子里的菜单撕掉重背」，于是下一次调用必然重新走一遍 guard 检查；但如果核验条件没变，重新背完还是点同一道菜，磁盘上一份现成的直接命中。
2. **上下文变化才改核验条件**。退出 `no_grad` 会让 `GlobalStateGuard` 的 `grad_mode` 从 `False` 变 `True`，本地已编译函数的 guard 当场失败 → Dynamo 重新捕获 → 走进 AOTAutograd 的带梯度路径 → 产出的图与 `is_inference` 都不同 → 算出新 key、落新条目。
3. **guard 失败与 `_fx_graph_cache_key` 是两道不同的门**。guard 管「这份已编译产物此刻还能不能用」，key 管「要新编一份时去柜子里找哪一格」。全局状态同时出现在两道门上：先让旧 guard 失效，再让新 key 不同。

所以 2×2 的预测很干脆：**列（`reset` 与否）不影响条目数，行（grad 模式变不变）决定条目数**。

---

## 三、在 PyTorch 中怎么用

所有实验遵循三条纪律：缓存目录通过 `TORCHINDUCTOR_CACHE_DIR` 在 `import torch` **之前**设定（第 067 期坑 1）；每个格子从**同一份热盘快照的独立拷贝**出发，避免互相污染（这是本期亲踩的坑，见第六节）；耗时只打印 `LT100MS` / `GE100MS` 判定标签，不引用点估计（纪律 39）。

### 3.1 2×2 全对照：`reset()` 与 `no_grad` 谁造出新 key

先在一个独立进程里用 `no_grad` 建立热盘基线（1 个条目、入口 `arg0_1`），再把它复制成四份，每格独立子进程跑同一套预热，然后只改变一个因素。

```python
import os, sys, time, tempfile, subprocess, shutil, pickle, re
from pathlib import Path

PY = sys.executable  # 用同一个解释器拉起隔离子进程

WORKER = r'''
import os, sys, time
# 纪律：缓存目录必须在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(64, 64)
        self.l2 = torch.nn.Linear(64, 64)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))

cell = sys.argv[2]          # warm / nn_nr / nn_r / g_nr / g_r
fn = torch.compile(Chain().eval())
x = torch.randn(16, 64)

def call(tag):
    t0 = time.perf_counter()
    fn(x)
    dt = time.perf_counter() - t0
    if tag == "after":
        print("AFTER", "LT100MS" if dt < 0.1 else "GE100MS")

with torch.no_grad():
    fn(x); fn(x)                       # 统一的热盘预热：建立同一份基线
    if cell == "nn_nr":
        call("after")                  # 不 reset + no_grad 保持
    elif cell == "nn_r":
        torch._dynamo.reset()          # reset + no_grad 保持
        call("after")

if cell in ("g_nr", "g_r"):
    if cell == "g_r":
        torch._dynamo.reset()          # reset + no_grad 退出
    call("after")                      # 不 reset + no_grad 退出

c = torch._dynamo.utils.counters.get("inductor", {})
print("MISS", c.get("fxgraph_cache_miss", 0))
print("HIT", c.get("fxgraph_cache_hit", 0))
gfs = [str(v) for v in torch._dynamo.guard_failures.values()]
print("GF_COUNT", len(gfs))
for g in gfs:
    print("GF", g.split("GLOBAL_STATE changed:")[-1].strip() if "GLOBAL_STATE changed:" in g else g[:70])
'''

root = tempfile.mkdtemp(prefix="p70_2x2_")
base = os.path.join(root, "warm")
subprocess.run([PY, "-c", WORKER, base, "warm"], check=True, capture_output=True, text=True, timeout=600)

def fx_files(cache):
    d = Path(cache) / "fxgraph"
    return sorted(f for f in d.rglob("*") if f.is_file()) if d.is_dir() else []

def graph_entry(f):
    head = pickle.loads(f.read_bytes())._fx_graph_cache_debug_lines[0]
    for line in head.splitlines():
        if line.startswith("def forward("):
            return line.split("(")[1].split(")")[0]
    return "?"

print("== 热盘基线：1 个 fxgraph 条目，入口", graph_entry(fx_files(base)[0]))
for cell, desc in [("nn_nr", "不 reset / no_grad 保持"), ("nn_r", "reset / no_grad 保持"),
                   ("g_nr", "不 reset / no_grad 退出"), ("g_r", "reset / no_grad 退出")]:
    cc = os.path.join(root, cell)
    shutil.copytree(base, cc)          # 每格都从同一份热盘快照出发，互不污染
    p = subprocess.run([PY, "-c", WORKER, cc, cell], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1500:]
    lines = dict(line.split(" ", 1) for line in p.stdout.strip().splitlines() if line.startswith(("AFTER", "MISS", "HIT", "GF_COUNT")))
    gf = [l[3:] for l in p.stdout.strip().splitlines() if l.startswith("GF ")]
    base_names = {f.name for f in fx_files(base)}
    ents = fx_files(cc)
    new_ents = [f for f in ents if f.name not in base_names]
    print("==", desc)
    print("  ", lines["AFTER"], "MISS", lines["MISS"], "HIT", lines["HIT"], "ENTRIES", len(ents), "GF_COUNT", lines["GF_COUNT"])
    if gf:
        print("   GF", gf[0].split("'")[0].strip())
    print("   ENTRY", "新增:" + graph_entry(new_ents[0]) if new_ents else "复用:" + graph_entry(ents[0]))
```

```text
== 热盘基线：1 个 fxgraph 条目，入口 self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1
== 不 reset / no_grad 保持
   LT100MS MISS 0 HIT 1 ENTRIES 1 GF_COUNT 0
   ENTRY 复用:self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1
== reset / no_grad 保持
   LT100MS MISS 0 HIT 2 ENTRIES 1 GF_COUNT 0
   ENTRY 复用:self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1
== 不 reset / no_grad 退出
   GE100MS MISS 1 HIT 1 ENTRIES 2 GF_COUNT 1
   GF grad_mode
   ENTRY 新增:self, primals_1, primals_2, primals_3, primals_4, primals_5
== reset / no_grad 退出
   GE100MS MISS 1 HIT 1 ENTRIES 2 GF_COUNT 0
   ENTRY 新增:self, primals_1, primals_2, primals_3, primals_4, primals_5
```

四个格子给出三条硬结论：

- **按行分，不按列分**：`no_grad` 保持的两格都是 `ENTRIES 1 / MISS 0 / LT100MS`；`no_grad` 退出的两格都是 `ENTRIES 2 / MISS 1 / GE100MS`。加不加 `reset()` 完全不改变结果 → 第 069 期练习答案里的推断成立，**根因是 grad 模式变化**，`reset()` 不是新 key 的来源。
- **Dynamo 亲报了原因**：`不 reset + 退出` 这格 `GF_COUNT 1`，原因原文 `0/0: GLOBAL_STATE changed: grad_mode `（输出里截出 `grad_mode`）。
- **`reset()` 把证据抹掉了**：`reset + 退出` 这格同样 `ENTRIES 2 / MISS 1`，但 `GF_COUNT 0`。这不是「没发生 guard 失败」，而是 `reset()` 的实现里有一行 `guard_failures.clear()`（见 3.3）——**排查重编译原因时先别调 `reset()`，否则现场的失败记录会被自己清掉**。

### 3.2 拆开两份 pickle：新 key 到底新在哪

光看条目数还不够，直接把两份 `CompiledFxGraph` pickle 解包，逐行比对 `_fx_graph_cache_debug_lines`（第 068 期讲过它是 658~662 行的「配料表」）。

```python
import os, sys, tempfile, subprocess, pickle
from pathlib import Path

PY = sys.executable
WORKER = r'''
import os, sys
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)
class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(64, 64)
        self.l2 = torch.nn.Linear(64, 64)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))
fn = torch.compile(Chain().eval())
x = torch.randn(16, 64)
with torch.no_grad():
    fn(x); fn(x)
fn(x)
c = torch._dynamo.utils.counters.get("inductor", {})
print("MISS", c.get("fxgraph_cache_miss", 0), "HIT", c.get("fxgraph_cache_hit", 0))
'''

root = tempfile.mkdtemp(prefix="p70_pickle_")
cache = os.path.join(root, "cache")
p = subprocess.run([PY, "-c", WORKER, cache], capture_output=True, text=True, timeout=600)
assert p.returncode == 0, p.stderr[-1200:]
print("COUNTER", p.stdout.strip().replace("\n", " "))

files = sorted(f for f in (Path(cache) / "fxgraph").rglob("*") if f.is_file())
objs = {}
for f in files:
    o = pickle.loads(f.read_bytes())
    dl = o._fx_graph_cache_debug_lines
    sig = [l for l in dl[0].splitlines() if l.startswith("def forward(")][0]
    tag = "primals" if "primals_1" in sig else "arg0"
    objs[tag] = (o, dl, sig)
    print("==", tag, "KEY", o._fx_graph_cache_key)
    print("   guards_expr", o.guards_expr, "debug_lines", len(dl))
    print("   dl0", sig)
    for i in (1, 15):
        print("   dl" + str(i), dl[i].split("] ", 1)[-1].strip()[:90])

o1, d1, _ = objs["arg0"]
o2, d2, _ = objs["primals"]
print("SAME_KEY", o1._fx_graph_cache_key == o2._fx_graph_cache_key)
print("SAME_DL0", d1[0] == d2[0])
print("DIFF_LINES", [i for i, (a, b) in enumerate(zip(d1, d2)) if a != b])
print("SAME_DL_REST", sum(a == b for a, b in zip(d1[1:], d2[1:])), "/", len(d1) - 1)
```

```text
COUNTER MISS 2 HIT 0
== primals KEY f7fiomkcwwrsqhfg5snrvedxqmvndeicp2paxazsokowup44fk45
   guards_expr None debug_lines 662
   dl0 def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5):
   dl1 example_inputs[0]: TensorMetadata(dtype=torch.float32, shape=torch.Size([64, 64]), stride=
   dl15 fx_kwargs[is_inference]: False
== arg0 KEY fyckbd3rfmlcqdhohwopouqpvfypesusb364k5ot66iumfv2zy3n
   guards_expr None debug_lines 662
   dl0 def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
   dl1 example_inputs[0]: TensorMetadata(dtype=torch.float32, shape=torch.Size([64, 64]), stride=
   dl15 fx_kwargs[is_inference]: True
SAME_KEY False
SAME_DL0 False
DIFF_LINES [0, 15]
SAME_DL_REST 660 / 661
```

662 行配料表里**只有 2 行不同**，而且两行正好把因果链钉死：

1. **`dl[0]` 图形态**：`arg0_1..arg4_1`（forward-only，无梯度） vs `primals_1..primals_5`（AOTAutograd 的 primal 输入命名）。注意 `guards_expr=None` 两份都是 `None`——按第 068 期的结论，静态 shape 下 guard 焊进 key 里，不是靠表达式过滤，所以两份只能各占一个 key。
2. **`dl[15]` `fx_kwargs[is_inference]`**：`True` vs `False`。这是**编译上下文直接写进 cache key 配料的铁证**，不是靠输出反过来猜的。源码侧可对上：本机 `torch/_functorch/_aot_autograd/runtime_wrappers.py:1865` 有 `is_inference = not self.trace_joint`，`torch/_inductor/output_code.py:224` 读出 `compiled_graph.fx_kwargs["is_inference"]`（标「源码」）。
3. 其余 660 行（含 `example_inputs` 元数据、`inductor_config`）逐字相同 → 排除「输入 shape 变了」「旋钮变了」这些竞争解释。**不是环境脏，是上下文变了。**

> 「为什么带梯度路径的输入叫 `primals_*`」属于机制解释（推断）：AOTAutograd 在需要为反向保存信息时走 joint forward-backward 的分区流程，输入被标为 primal；forward-only 图只做函数化，用 `argN_1` 命名。本期的直接证据是图形态与 `is_inference` 字段的差异，不依赖这条命名解释。

### 3.3 `reset()` 的源码边界，与 `GlobalStateGuard` 的 11 个字段

不再靠行为猜，直接读本机 torch 2.14.0 的 `torch._dynamo.reset` 源码与 `GlobalStateGuard` 状态。

```python
import inspect, json, torch, torch._dynamo
from torch._dynamo.convert_frame import GlobalStateGuard

src = inspect.getsource(torch._dynamo.reset)
doc = inspect.getdoc(torch._dynamo.reset)
print("DOC_NO_FS", "It does NOT affect any file system caches." in doc)
for key in ["reset_code_caches()", "convert_frame.input_codes.clear()",
            "convert_frame.output_codes.clear()", "guard_failures.clear()",
            "FakeTensorMode.cache_clear()", "reset_cudagraph_trees()"]:
    print("CLEARS", key, key in src)
print("CLEAR_COUNT", src.count(".clear()") + src.count("cache_clear()"))

g_grad = GlobalStateGuard()
with torch.no_grad():
    g_nograd = GlobalStateGuard()
s1, s2 = json.loads(g_grad.__getstate__()), json.loads(g_nograd.__getstate__())
keys = sorted(s1.keys())
print("STATE_FIELDS", len(keys), ",".join(keys))
print("GRAD_MODE", s1["grad_mode"], s2["grad_mode"])
print("DIFF_FIELDS", [k for k in keys if s1[k] != s2[k]])
print("CHECK_GRAD_UNDER_NOGRAD", g_grad.check())
print("CHECK_NOGRAD_UNDER_GRAD", g_nograd.check())
```

```text
DOC_NO_FS True
CLEARS reset_code_caches() True
CLEARS convert_frame.input_codes.clear() True
CLEARS convert_frame.output_codes.clear() True
CLEARS guard_failures.clear() True
CLEARS FakeTensorMode.cache_clear() True
CLEARS reset_cudagraph_trees() True
CLEAR_COUNT 12
STATE_FIELDS 11 allow_bf16_reduce,allow_fp16_reduce,allow_tf32,autocast_state,default_dtype,deterministic_algorithms,deterministic_algorithms_warn_only,grad_mode,num_threads,torch_function,torch_function_all_disabled
GRAD_MODE True False
DIFF_FIELDS ['grad_mode']
CHECK_GRAD_UNDER_NOGRAD True
CHECK_NOGRAD_UNDER_GRAD False
```

- `reset()` docstring 原文（源码）：`Clear all compile caches and restore initial state. ... It does NOT affect any file system caches.` 函数体里 12 处 `.clear()`/`cache_clear()` 全是进程内对象；`reset_cudagraph_trees()` 也是进程内树。磁盘缓存一个都不碰。
- `GlobalStateGuard().__getstate__()`（源码 + 真跑）返回 **11 个字段**：`grad_mode` 只是其中之一，旁边还有 `autocast_state`、`allow_tf32`、`default_dtype`、`num_threads`、`deterministic_algorithms`、`torch_function` 等。`g_grad.check()` 在 `no_grad` 下仍为 `True`（状态匹配才怪），`g_nograd.check()` 在 grad 下为 `False` —— 这就是 `GLOBAL_STATE changed: grad_mode` 的判定本体。

### 3.4 推广：换一个全局状态字段，同样造出第二张图

如果结论只属于 `grad_mode`，那只是 API 细节；既然它属于 `GlobalStateGuard` 这张表，换 `num_threads` 应该复现同一现象。做一组小对照：只 `reset()` vs 只改 `num_threads`。

```python
import os, sys, tempfile, subprocess
from pathlib import Path

PY = sys.executable
WORKER = r'''
import os, sys
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)
class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(64, 64)
        self.l2 = torch.nn.Linear(64, 64)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))

mode = sys.argv[2]
fn = torch.compile(Chain().eval())
x = torch.randn(16, 64)
with torch.no_grad():
    fn(x); fn(x)                       # 建立基线上下文：num_threads=4
    if mode == "state_changed":
        torch.set_num_threads(2)       # 只改 GlobalStateGuard 的另一个字段
        fn(x)
        torch.set_num_threads(4)
        fn(x)                          # 回到原状态，应命中 L0 帧缓存
    elif mode == "only_reset":
        torch._dynamo.reset()          # 状态不变，只清 L0
        fn(x)

c = torch._dynamo.utils.counters.get("inductor", {})
print("MISS", c.get("fxgraph_cache_miss", 0), "HIT", c.get("fxgraph_cache_hit", 0))
gfs = [str(v) for v in torch._dynamo.guard_failures.values()]
print("GF_COUNT", len(gfs))
for g in gfs:
    print("GF", g.split("GLOBAL_STATE changed:")[-1].split("'")[0].strip())
'''

for mode in ["only_reset", "state_changed"]:
    cache = tempfile.mkdtemp(prefix="p70_gstate_")
    p = subprocess.run([PY, "-c", WORKER, cache, mode], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:]
    ents = [f for f in (Path(cache) / "fxgraph").rglob("*") if f.is_file()]
    print("==", mode)
    print("  ", p.stdout.strip().replace("\n", "  "), "  ENTRIES", len(ents))
```

```text
== only_reset
   MISS 1 HIT 1  GF_COUNT 0   ENTRIES 1
== state_changed
   MISS 2 HIT 0  GF_COUNT 1  GF num_threads   ENTRIES 2
```

因果再次对称：只 `reset()`（状态不变）→ 首次冷编译 `MISS 1`、reset 后 `HIT 1`、条目仍是 1；只改 `num_threads` → `GLOBAL_STATE changed: num_threads`、`MISS 2`、`ENTRIES 2`，改回 4 之后再调也没新增条目（命中 L0）。**任意一个 `GlobalStateGuard` 字段变化，都会走同一条「guard 失败 → 新图 → 新 key」的路**，与 3.1 的 `grad_mode` 完全同构。

### 3.5 实战：正确清洗与复现的最小清单

把前面的结论落成一条可执行的检查流程：固定上下文、用 counter 验证命中、要真冷就换目录而不是 `reset()`。

```python
import os, sys, tempfile, subprocess
from pathlib import Path

PY = sys.executable
WORKER = r'''
import os, sys, time
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)
class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(64, 64)
        self.l2 = torch.nn.Linear(64, 64)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))

mode = sys.argv[2]
fn = torch.compile(Chain().eval())
x = torch.randn(16, 64)
with torch.no_grad():
    t0 = time.perf_counter(); fn(x); dt = time.perf_counter() - t0
    print("FIRST", "LT100MS" if dt < 0.1 else "GE100MS")
    if mode == "with_reset":
        torch._dynamo.reset()
        t0 = time.perf_counter(); fn(x); dt = time.perf_counter() - t0
        print("AFTER_RESET", "LT100MS" if dt < 0.1 else "GE100MS")
c = torch._dynamo.utils.counters.get("inductor", {})
print("MISS", c.get("fxgraph_cache_miss", 0), "HIT", c.get("fxgraph_cache_hit", 0))
'''
root = tempfile.mkdtemp(prefix="p70_clean_")
a = os.path.join(root, "dirA")
b = os.path.join(root, "dirB")

for tag, cache, mode in [("真冷 dirA", a, "plain"),
                         ("同进程 reset 后 dirA", a, "with_reset"),
                         ("换目录 dirB", b, "plain")]:
    p = subprocess.run([PY, "-c", WORKER, cache, mode], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1200:]
    ents = [f for f in (Path(cache) / "fxgraph").rglob("*") if f.is_file()]
    print("==", tag, "|", p.stdout.strip().replace("\n", "  "), "| ENTRIES", len(ents))
```

```text
== 真冷 dirA | FIRST GE100MS  MISS 1 HIT 0 | ENTRIES 1
== 同进程 reset 后 dirA | FIRST GE100MS  AFTER_RESET LT100MS  MISS 0 HIT 2 | ENTRIES 1
== 换目录 dirB | FIRST GE100MS  MISS 1 HIT 0 | ENTRIES 1
```

真冷与「reset 后再来一次」的耗时标签差了一个档，而 `MISS 0 HIT 2` 直接说明第二次是从磁盘读的。要重测冷启动，只有**换目录 / 删目录**这一条路。

---

## 四、围绕该领域展开

编译上下文不是独立概念，它是整条编译链路里「假设显式化」这一环。把它放进已有版图：

| 关联期 | 关联点 | 本期补上的一块 |
|---|---|---|
| 067 四层漏斗 | `reset()` 只作用于 L0；L1/L2/L3 在磁盘 | 从源码逐行确认 12 处清理全是进程内对象，并给出 `reset()` 后磁盘命中的 counter |
| 068 FX Graph Cache | 配料表含 `fx_kwargs`、`_fx_graph_cache_key`；静态 guard 焊进 key | 定位到具体差异行 `dl[15] fx_kwargs[is_inference]`，证明上下文写进 key 配料 |
| 069 benchmark 污染 | 隐藏重编译与清洗手段 | 完成其练习的 2×2 对照，把「推断」升级为实测，并发现 `reset()` 会清掉 `guard_failures` |
| 037 零假设基线 | 任何实验先固定基线条件 | 给出可验证的基线固定清单：缓存目录 + `GlobalStateGuard` 11 字段 + counter 核对 |
| 021 动态形状 | shape 变化走 `guards_expr` 符号条件 | 对照：静态 shape 下 `guards_expr=None`，上下文变化靠改写 key 而非改 guard 表达式 |
| 063 export + AOT | `torch.export` 遇静态守卫直接拒绝 | 同一上下文变化：compile 默默重捕获生成第二个条目，export 会明确报错（行为差异） |
| 003 / 014 | `torch.compile` 入口、profiler 分工 | guard 失败原因可用 `torch._dynamo.guard_failures` 直接查，不必先猜是编译慢还是重编慢 |

**一张图记住三者的关系**（源码/实测混合，箭头为调用与失效方向）：

```text
  no_grad 退出 / set_num_threads / autocast ...
        │ 改的是 GlobalStateGuard 的字段（11 项之一）
        ▼
  L0 已编译函数的 ___check_global_state() ──失败──▶ GLOBAL_STATE changed: <字段名>
        │                                              │
        │ torch._dynamo.reset() 只清 L0（不清磁盘）      │ Dynamo 重新捕获
        ▼                                              ▼
  进程内菜单清空 ──下次调用必走 guard──▶ 新图（primals / is_inference=False）
                                              │
                                              ▼
                                  新的 _fx_graph_cache_key ──▶ L1 disk MISS，落第 2 条目
```

跨硬件迁移提示：这里讲的 `GlobalStateGuard`、Dynamo 帧缓存、FX Graph Cache 都是 **PyTorch 编译器框架层**的机制，与 CUDA / NVIDIA 特有硬件无关；`grad_mode` 这类字段影响 CPU 和 GPU 上的编译行为是一样的，只是 GPU 上还会额外叠加 Triton autotune 缓存、CUDA Graph capture 上下文（本机无 CUDA，未实测，标迁移推断）。

---

## 五、什么时候该用 / 不该用 `torch._dynamo.reset()`

| 场景 | 判断 | 理由 |
|---|---|---|
| 运行期改了 `torch._inductor.config` 或 `torch.compiler.config` 旋钮后要生效 | **该用** | 已建立的 L0 编译状态不会自动感知新旋钮（第 069 期坑 5） |
| 测试「L0 帧缓存命中 vs 磁盘命中」的行为差异 | **该用** | 这正是 `reset()` 的设计目的，docstring 写明「as if you had started a fresh process」 |
| 排查 `guard_failures` 里的重编译原因 | **先别用** | 它会执行 `guard_failures.clear()`，把现场证据抹掉（3.1 的 g_r 格实测） |
| 想让 benchmark 回到冷启动 | **不该用** | docstring 明确「does NOT affect any file system caches」，reset 后仍是磁盘秒命中 |
| 对齐两个实验的编译上下文 | **不该用** | 应固定 `GlobalStateGuard` 的 11 个字段；`reset()` 只让不一致必然暴露，不消除不一致 |
| 长期运行的服务想释放 Dynamo 进程内缓存对象 | **可用，但谨慎** | 清的是 L0 代码对象，下一次调用会重新从磁盘加载，有一次性开销 |

---

## 六、常见坑

1. **把 `reset()` 当冷启动按钮**。源码 docstring 白纸黑字写明不碰文件系统缓存；3.5 实测 `reset()` 后 `MISS 0 HIT 2`、`<100ms`，真冷是 `MISS 1 HIT 0`、`>=100ms`。
2. **2×2 / 多格实验共用同一个缓存目录**。第一版的 `g_nr` 跑完往目录里塞了第 2 个条目，紧接着的 `g_r` 就从 2 条目出发，结果误报 `MISS 0`。必须每格从**同一份热盘快照的独立拷贝**出发（3.1 的 `shutil.copytree`）。
3. **用 `reset()`「清现场」后找不到 guard 失败原因**。`reset()` 里有 `guard_failures.clear()`，所以 `g_r` 格 `GF_COUNT 0` 而 `g_nr` 格 `GF_COUNT 1`——同一个根因，一个留了日志一个没留（纪律 1：自洽的沉默不是证据）。
4. **2.14 里 `torch._dynamo.guard_failures` 是 `collections.defaultdict` 属性，不是函数**。写成 `torch._dynamo.guard_failures()` 会直接 `TypeError: 'collections.defaultdict' object is not callable`（本期亲踩）。
5. **以为 `no_grad` 只影响「要不要建计算图」**。它同时改变 `GlobalStateGuard.grad_mode` 与 AOTAutograd 的 `is_inference`，是编译条件的一部分；benchmark 的预热与计时必须处于同一个 grad 上下文（纪律 17）。

---

## 七、一句话总结

**`reset()` 清的是进程内的记忆（L0），`no_grad` / `num_threads` 等 `GlobalStateGuard` 字段改的是编译条件——2×2 对照里条目数只随条件变、不随 `reset()` 变，新 key 的源头是 `fx_kwargs[is_inference]` 与图入口 `arg0_1 → primals_1` 这组上下文差异，不是那次重置。**

---

<details><summary>今日练习</summary>

**题目**：在 3.4 的 `state_changed` 里，我们把 `num_threads` 从 4 改到 2 再改回 4，只新增了 1 个条目（共 2 个）。如果把 `num_threads` 依次改成 2、3、4（每次改完都立刻调用一次 `fn(x)`），最终 `fxgraph/` 里会有几个条目？`guard_failures` 里会有几个键、几条失败记录？请先预测，再用 3.4 的代码改两行验证。

**参考答案**（本机真跑）：最终是 **3 个条目**（`num_threads=4` 的基线、`=2`、`=3`），counter `MISS 3 HIT 0`；`guard_failures` 是 **1 个 code object 键、3 条失败记录**：

```text
GF {<code object forward ...>: ['0/0: GLOBAL_STATE changed: num_threads ', '0/1: GLOBAL_STATE changed: num_threads ', '0/0: GLOBAL_STATE changed: num_threads ']}
```

三个容易混的点：① `guard_failures` 按被捕获的 code object 分键，所以只有一个键，但**值列表每次 guard 失败追加一条**，不是按原因去重；② 改回 4 时，相对「当前已编译的 3 线程函数」guard 依然失败（第 3 条记录），只是重新捕获后算出的 key 与基线 4 线程的条目相同，所以没有新建第 4 个条目；③ **缓存条目数 = 出现过的不同全局状态组合数**，而 **guard 失败记录数 = 在旧产物上被拦下的次数**，两者不相等。

`_fx_graph_cache_key` 里包含 `num_threads` 这条状态（3.3 的 `STATE_FIELDS` 可见），所以每个新线程数都会算出不同 key。若把同样的实验挪到 `torch.no_grad()` 之外并同时改 `num_threads`，失败原因会把两个字段名拼在同一行：`GLOBAL_STATE changed: grad_mode num_threads `——这是判断「一次重编到底改了几个全局字段」的快捷读法。

</details>
