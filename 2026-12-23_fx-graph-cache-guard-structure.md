# PyTorch 每日一课 · 第 068 期

## FX Graph Cache 的序列化内容与 guard 结构 —— 一个 pickle 里，哪些是「身份」，哪些是「准入条件」

**日期**：2026-12-23　**难度**：⭐⭐⭐⭐　**前置知识**：`torch.compile` 基本用法（第 003 期）、编译缓存四层漏斗（第 067 期）、动态形状的概念（第 021 期）
**预计阅读时间**：22 分钟
**关联**：第 067 期 · 四层漏斗里的第 1 层 `fxgraph/`，本期把它从黑盒拆成白盒；第 021 期 · dynamic shapes；第 053 期 · `cpp.simdlen`；第 063 期 · `torch.export` 的显式 guard

---

## 一、这个领域解决什么问题

第 067 期把一次 `torch.compile` 的缓存拆成四层漏斗，并把 `fxgraph/` 当成一个 79802 字节的黑盒数了个数。但只数文件回答不了几个真正会影响工程判断的问题：

- 为什么**改模型里的一个常数**（`x * 2` → `x * 3`）要重新编译，而**改输入 shape** 在 `dynamic=True` 下却不重编？
- 为什么同一个 key 目录下**可能不止一个文件**？什么时候会发生 `guard_miss` 而不是 `full_miss`？
- 改一个 `torch._inductor.config` 旋钮，到底失效哪几层？第 067 期练习答案里那句「只失效第 3 层」是真的吗？

这三个问题指向同一件事：**FX Graph Cache 不是「按 hash 存代码」这么简单，它把「身份」和「准入条件」分开了。**

缓存系统要回答两个不同的问题：

1. **这份产物是给哪张图编的？**（身份 / identity）——图结构、常量、输入元数据、编译配置。身份决定你去看哪个目录。
2. **这次运行的具体输入，能不能用这份产物？**（准入 / guard）——尤其是动态形状下，同一份代码要 serving 不同 shape，shape 不能焊死在身份里，就得另立一份准入条件。

这一期就拆开 `fxgraph/` 里那个 pickle，把这两样东西逐一指认出来，并用本机真跑的 counter 验证命中/失效路径。

> 证据边界：本期所有 pickle 内容、counter、guard 求值、跨进程命中全部在**本机 torch 2.14.0 / Apple M5 / CPU** 真跑（scratch-068）；引用的源码行号来自**本机安装的 torch 2.14.0**，文中标「源码」处即源码事实，标「推断」处为本机产物反推的机制解释。无 CUDA，NVIDIA 侧的 Triton/autotune guard 不做实测。

---

## 二、核心思想：目录名是身份证，文件里是门禁条

### 2.1 身份：key 决定「去哪个格子找」

用快递柜打比方。编译产物是包裹，缓存目录是柜子：

- 柜子编号 = `fxgraph/<key[1:3]>/<key>/`（`codecache.py:2039` 的 `_get_tmp_dir_for_key`）。`key` 是 `FxGraphCachePickler.get_key()` 对 `FxGraphHashDetails` 做 pickle 后再 hash 得到的 51 字符字符串（`codecache.py:923`、`:1772`）。
- `FxGraphHashDetails` 装了什么？`gm`（FX 图本身，含折叠后的常数）、`example_inputs`（`TensorMetadata`：dtype / shape / stride / device…）、`fx_kwargs`、以及**整份 `inductor_config`**（`codecache.py:1645` 的 `config.save_config_portable()`）。
- 所以「改常数」「改 shape」「改 config」都会改 key——它们都属于身份。

柜子里的**文件名**也不是随机的：是 `sha256_hash(pickle 内容)`（`codecache.py:2273`）。这意味着**同一个 key 目录下可以并列放多个候选文件**，只要它们的序列化内容不同。

### 2.2 准入：guards_expr 决定「这份能不能放行」

`_save_graph` 在序列化前，专门算了一样东西（`codecache.py:2297-2304`，源码）：

```py
symints = FxGraphCache._filter_backed_symints(example_inputs)
guards = shape_env.get_pruned_guards(symints)
compiled_graph.guards_expr = shape_env.produce_guards_expression(
    placeholders=symints, guards=guards
)
```

读法很关键：

- 它**只收集 SymInt**（符号整数，典型就是动态维度），不收集 dtype/stride/device——那些已经焊进 key 了。
- 产物 `guards_expr` 是一个**普通 Python 表达式字符串**，形如 `2 <= L['t0']`，其中 `t0` 是 symint 形参名、`L` 是实际 hint 值字典。
- 命中时（`codecache.py:1916-1944`、`:2226`、`:7057`）按文件名排序逐个反序列化候选，用 `evaluate_guards(candidate.guards_expr, hints)` 求值；`guards_expr` 为空则无条件命中。结果分三态：`hit` / `guard_miss` / `full_miss`。求值用的上下文是 `eval(code, SYMPY_INTERP, {"L": dict(zip(arg_names, args))})`（`symbolic_shapes.py:7063`，源码）。

### 2.3 静态与动态：guard 的两种形态

| | 静态 shape（默认） | 动态 shape（`dynamic=True`） |
|---|---|---|
| key 里的 shape | `[64, 64]` 具体值 | 符号 `s77`，具体值消失 |
| `guards_expr` | `None` | 字符串，如 `2 <= L['t0']` |
| 换 shape | key 变 → 新建目录、重编 | key 不变 → 求 guard，通过即命中 |
| 命中判定 | 目录相等即命中 | 先找目录，再逐个候选求 guard |

一句话：**动态不是「没有 guard」，而是把 guard 从「key 里的常量比较」换成了「文件里的符号条件」。**

---

## 三、在 PyTorch 中怎么用

### 3.1 拆开一个静态 pickle

`fxgraph/` 里不是 JSON、也不是代码，是 `CompiledFxGraph` 对象的 pickle。直接 `pickle.loads` 就能读。注意缓存目录要通过 `TORCHINDUCTOR_CACHE_DIR` 在 `import torch` 之前指定（第 067 期坑 1）：

```python
import os, tempfile, pathlib, pickle
C = tempfile.mkdtemp(prefix="b1_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch
import torch._inductor.codecache as cc

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))

p = [q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()][0]
obj = pickle.loads(p.read_bytes())
key = obj._fx_graph_cache_key
print("class:", type(obj).__module__ + "." + type(obj).__name__)
print("dir == fx_key:", p.parent.name == key, "| parent == fx_key[1:3]:", p.parent.parent.name == key[1:3])
print("file == sha256_hash(pickle):", p.name == cc.sha256_hash(p.read_bytes()))
print("fx_key:", key[:12], "inner_key:", obj.cache_key[:12], "same:", key == obj.cache_key)
print("guards_expr:", obj.guards_expr)
print("source_code lines:", len(obj.source_code.splitlines()))
print("current_callable:", obj.current_callable)
print("--- ATen graph (debug_lines[0]) ---")
graph = obj._fx_graph_cache_debug_lines[0].split("] ", 1)[1]
for line in graph.splitlines():
    if line.strip():
        print(line)
print("--- example_inputs metadata (debug_lines[1]) ---")
print(obj._fx_graph_cache_debug_lines[1].split("] ", 1)[1][:150])
```

```text
class: torch._inductor.output_code.CompiledFxGraph
dir == fx_key: True | parent == fx_key[1:3]: True
file == sha256_hash(pickle): True
fx_key: fljg3sx6ury5 inner_key: c6kjqw4ulm3h same: False
guards_expr: None
source_code lines: 113
current_callable: None
--- ATen graph (debug_lines[0]) ---
gm: <lambda>()
def forward(self, arg0_1):
    mul = torch.ops.aten.mul.Tensor(arg0_1, 2);  arg0_1 = None
    add = torch.ops.aten.add.Tensor(mul, 1);  mul = None
    relu = torch.ops.aten.relu.default(add);  add = None
    return (relu,)
# To see more debug info, please use `graph_module.print_readable()`
--- example_inputs metadata (debug_lines[1]) ---
example_inputs[0]: TensorMetadata(dtype=torch.float32, shape=torch.Size([64, 64]), stride=(64, 1), device=device(type='cpu'), layout=torch.strided, me
```

几个要点：

1. **目录名就是 `_fx_graph_cache_key`**，上一级取 `key[1:3]` 做分桶（减少单目录文件数）；文件名等于 `sha256_hash(pickle)`。
2. **一个 pickle 里有两个不同的 key**：`_fx_graph_cache_key` 是 L1 的身份，`cache_key` 是 Inductor 内层生成码的 key（对应缓存目录顶层的 `<hash>.main.cpp` / `.main.so`）。两者不相等，见 4.2 节。
3. `guards_expr: None` **不等于「没有 guard」**：静态 shape 下 guard 就是焊死在 key 里的 `shape=torch.Size([64, 64])`，目录名本身就是门禁。
4. `current_callable: None` 是 `prepare_for_serialization()`（`output_code.py:999`）主动清掉的——可调用的 C++/Triton 函数不能 pickle，所以只保留 `source_code` 与 `cache_key`，加载时重新接线。

### 3.2 key 的配料表：看得见的失效原因

`_fx_graph_cache_debug_lines` 是 `FxGraphCachePickler.debug_lines()` 生成的「配料表」：key 的每一项输入都列一行，行首 `[51 字符 hash]` 是该项自己的哈希（`codecache.py:930-960`）。这也是官方留给你排查「为什么两次编译没命中」的调试信息。

下面先统计配料表由哪些字段组成，再在同一缓存目录里用独立进程改 `cache_key_tag` 和 `cpp.simdlen`，看 L1 的 hit/miss：

```python
import os, tempfile, pathlib, pickle, re, sys, subprocess, textwrap
C = tempfile.mkdtemp(prefix="b2_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch
from collections import Counter

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
p = [q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()][0]
obj = pickle.loads(p.read_bytes())

lines = obj._fx_graph_cache_debug_lines
cat = Counter()
for l in lines:
    m = re.match(r"^\[([0-9a-z]+)\] ([^:\[]+)", l)
    if m:
        cat[m.group(2).strip()] += 1
print("debug_lines total:", len(lines), "| tagged:", sum(cat.values()))
print("top categories:", cat.most_common(5))
print("sample tag len:", len(re.match(r"^\[([0-9a-z]+)\]", lines[1]).group(1)))
print("tag line:", lines[2].split("] ", 1)[1])

CHILD = textwrap.dedent('''
import os, sys, pathlib, pickle
C, tag, simd = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch
import torch._inductor.config as cfg
if tag: torch.compiler.config.cache_key_tag = tag
if simd: cfg.cpp.simdlen = simd
from torch._dynamo.utils import counters
class Net(torch.nn.Module):
    def forward(self, x): return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
p = max([q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()], key=lambda q: q.stat().st_mtime_ns)
o = pickle.loads(p.read_bytes())
c = counters["inductor"]
print("tag=%-4s simd=%-3d fx_key=%s hit=%d miss=%d" % (
    tag or "-", simd, o._fx_graph_cache_key[:12],
    c.get("fxgraph_cache_hit", 0), c.get("fxgraph_cache_miss", 0)))
''')
print("--- 同缓存目录，独立进程改 key 配料 ---")
for tag, simd in [("", 0), ("", 0), ("tagA", 0), ("", 256)]:
    r = subprocess.run([sys.executable, "-c", CHILD, C, tag, str(simd)],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip())
```

```text
debug_lines total: 658 | tagged: 658
top categories: [('inductor_config', 603), ('inductor_config_comms', 20), ('fx_kwargs', 10), ('_fuse_ddp_communication_passes', 2), ('gm', 1)]
sample tag len: 51
tag line: cache_key_tag: 
--- 同缓存目录，独立进程改 key 配料 ---
tag=-    simd=0   fx_key=fljg3sx6ury5 hit=1 miss=0
tag=-    simd=0   fx_key=fljg3sx6ury5 hit=1 miss=0
tag=tagA simd=0   fx_key=f5qbnaotccb4 hit=0 miss=1
tag=-    simd=256 fx_key=fefznebgfjg3 hit=0 miss=1
```

**这里订正了第 067 期练习答案里的一处推断**：原答认为 `cpp.simdlen` 只参与第 3 层 code cache key、第 1/2 层仍 hit。本机实测 `simd=256` 时 `fxgraph_cache_miss=1`，因为 `inductor_config` 整份配置进了 `_fx_graph_cache_key`（源码 `codecache.py:1645`，配料表里 603 行 `inductor_config`）。改编译配置不是「只失效最内层」，而是**从第 1 层就失配**。

### 3.3 静态 vs 动态：shape 从 key 搬到 guard

用同一个模型，分别以 `dynamic=False` 和 `dynamic=True` 编译，拆开两份 pickle 对照：

```python
import os, tempfile, pathlib, pickle
C = tempfile.mkdtemp(prefix="b3_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

def dump(dynamic, shapes):
    net = torch.compile(Net().eval(), backend="inductor", dynamic=dynamic)
    for n in shapes:
        net(torch.randn(n, n))
    ps = [q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()]
    return sorted((pickle.loads(p.read_bytes()) for p in ps), key=lambda o: o._fx_graph_cache_key)

static = dump(False, [64])
print("static entries:", len(static), "| guards_expr:", static[0].guards_expr)
print("  input meta:", static[0]._fx_graph_cache_debug_lines[1].split("] ", 1)[1][:105])

dyn = dump(True, [64, 128])
guarded = [o for o in dyn if o.guards_expr is not None]
print("total entries after dynamic 64,128:", len(dyn), "| guarded:", len(guarded))
o = guarded[0]
print("  guards_expr:", o.guards_expr)
lines = [l for l in o._fx_graph_cache_debug_lines[0].split("] ", 1)[1].splitlines() if l.strip()]
print("  graph:", lines[1])
print("  input meta:", o._fx_graph_cache_debug_lines[2].split("] ", 1)[1][:105])
```

```text
static entries: 1 | guards_expr: None
  input meta: example_inputs[0]: TensorMetadata(dtype=torch.float32, shape=torch.Size([64, 64]), stride=(64, 1), device
total entries after dynamic 64,128: 2 | guarded: 1
  guards_expr: 2 <= L['t0']
  graph: def forward(self, arg0_1, arg1_1):
  input meta: example_inputs[1]: TensorMetadata(dtype=torch.float32, shape=torch.Size([s77, s77]), stride=(s77, 1), dev
```

读法：

- 静态那条 `example_inputs[0]` 里写着 `shape=torch.Size([64, 64])`，`guards_expr=None`。
- 动态那条输入变成**两个占位符**：`arg0_1` 是 SymInt（`s77`），`arg1_1` 是张量，元数据写成 `shape=torch.Size([s77, s77])`；图里多了一个符号参数，而 `guards_expr` 从 `None` 变成字符串 `"2 <= L['t0']"`。
- 符号名 `s77` 是 ShapeEnv 内部代号，**每次进程都可能变，别当常数**；但同一份 pickle 内各字段一致。

### 3.4 跨进程 counter：命中、失配与小 shape 特化

每个子进程带干净的 `TORCHINDUCTOR_CACHE_DIR` 跑一次编译，读 `counters["inductor"]` 里的 `fxgraph_cache_hit` / `fxgraph_cache_miss`：

```python
import os, tempfile, sys, subprocess, textwrap
C = tempfile.mkdtemp(prefix="b4_")
CHILD = textwrap.dedent('''
import os, sys, pathlib, pickle
C, dynamic, n = sys.argv[1], sys.argv[2] == "1", int(sys.argv[3])
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch
from torch._dynamo.utils import counters
class Net(torch.nn.Module):
    def forward(self, x): return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor", dynamic=dynamic)
net(torch.randn(n, n))
c = counters["inductor"]
ps = [q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()]
g = sorted({str(pickle.loads(p.read_bytes()).guards_expr) for p in ps})
print("dynamic=%d n=%-3d hit=%d miss=%d entries=%d guards=%s" % (
    dynamic, n, c.get("fxgraph_cache_hit", 0), c.get("fxgraph_cache_miss", 0), len(ps), g))
''')
print("--- 静态：shape 焊进 key ---")
for dyn, n in [(0, 64), (0, 64), (0, 128)]:
    r = subprocess.run([sys.executable, "-c", CHILD, C, str(dyn), str(n)],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip())
print("--- 动态：guard 放行同一 key 下的新 shape ---")
for dyn, n in [(1, 64), (1, 128), (1, 1)]:
    r = subprocess.run([sys.executable, "-c", CHILD, C, str(dyn), str(n)],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip())
```

```text
--- 静态：shape 焊进 key ---
dynamic=0 n=64  hit=0 miss=1 entries=1 guards=['None']
dynamic=0 n=64  hit=1 miss=0 entries=1 guards=['None']
dynamic=0 n=128 hit=0 miss=1 entries=2 guards=['None']
--- 动态：guard 放行同一 key 下的新 shape ---
dynamic=1 n=64  hit=0 miss=1 entries=3 guards=["2 <= L['t0']", 'None']
dynamic=1 n=128 hit=1 miss=0 entries=3 guards=["2 <= L['t0']", 'None']
dynamic=1 n=1   hit=0 miss=1 entries=4 guards=["2 <= L['t0']", 'None']
```

关键读法：

- 静态 `n=64` 第二进程 `hit=1`，换 `n=128` 立刻 `miss=1` 且条目涨到 2——**新 key、新目录**。
- 动态 `n=64` 首进程 `miss=1` 写出带 guard 的候选；换 `n=128` 时 `hit=1`，条目数不变（仍 3：前面静态留下的 2 条 + 动态 1 条）——`2 <= L['t0']` 放行，没有重编。
- 动态 `n=1` 又 `miss=1`：Dynamo 对 0/1 这类小维度做了**静态特化**，退回 `guards_expr=None` 的新 key。`dynamic=True` 不代表所有 shape 都走符号路径。

### 3.5 guard 表达式到底怎么被求值

`guards_expr` 就是一段可被 `eval` 的字符串，上下文由 `SYMPY_INTERP` 提供、`L` 里放 symint 的 hint 值。我们也可以手工往同一 key 目录塞第二个候选，直接观察 `iterate_over_candidates` 的逐个试锁逻辑：

```python
import os, tempfile, pathlib, pickle, copy
C = tempfile.mkdtemp(prefix="b5_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch
import torch._inductor.codecache as cc
from torch.fx.experimental.symbolic_shapes import SYMPY_INTERP

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

net = torch.compile(Net().eval(), backend="inductor", dynamic=True)
net(torch.randn(64, 64))
p = [q for q in pathlib.Path(C).rglob("fxgraph/*/*/*") if q.is_file()][0]
obj = pickle.loads(p.read_bytes())
expr = obj.guards_expr
print("guards_expr:", repr(expr), "| type:", type(expr).__name__)
for n in (1, 2, 64):
    print("  eval t0=%-2d -> %s" % (n, eval(expr, SYMPY_INTERP, {"L": {"t0": n}})))

subdir = cc.FxGraphCache._get_tmp_dir_for_key(obj._fx_graph_cache_key)
print("candidate dir:", pathlib.Path(subdir).relative_to(C), "| count:", len(list(pathlib.Path(subdir).iterdir())))
alt = copy.copy(obj)
alt.guards_expr = "L['t0'] == 999"
alt.current_callable = None
cand = pathlib.Path(subdir) / cc.sha256_hash(pickle.dumps(alt) + b"x")
cand.write_bytes(pickle.dumps(alt))
cands = [pickle.loads(content) for _, content, _ in cc.FxGraphCache.iterate_over_candidates(True, None, obj._fx_graph_cache_key)]
print("after adding 2nd candidate:", len(cands))
for c in cands:
    print("  guard:", c.guards_expr, "| passes t0=64:", eval(c.guards_expr, SYMPY_INTERP, {"L": {"t0": 64}}))
```

```text
guards_expr: "2 <= L['t0']" | type: str
  eval t0=1  -> False
  eval t0=2  -> True
  eval t0=64 -> True
candidate dir: fxgraph/sg/fsgwjxwb2ywsxlyqzf7w64x7ebw3utius7hqjjeyiinbuqxtp65j | count: 1
after adding 2nd candidate: 2
  guard: 2 <= L['t0'] | passes t0=64: True
  guard: L['t0'] == 999 | passes t0=64: False
```

这就是「同 key 多候选」的物理形态：目录 `fxgraph/sg/<key>`（`<key>[1:3] == "sg"`）下两份 pickle 按文件名排序逐个试锁（本例第一份 `2 <= L['t0']` 放行、第二份 `L['t0'] == 999` 不放行），全不通过才记为 `guard_miss` 并触发新编译。源码 `find_guarded_entry`（`codecache.py:1916`）里 `result_status` 的初值是 `full_miss`，只要有一个候选 guard 失败就改成 `guard_miss`——这就是那两个 counter 状态的由来。

---

## 四、围绕该领域展开

### 4.1 两级 guard：Dynamo 帧缓存 vs FX Graph Cache

这是最容易混淆的一层关系。一次 `torch.compile` 至少有**两道不同的门禁**：

| | 第 0 层 Dynamo 帧缓存 | 第 1 层 FX Graph Cache |
|---|---|---|
| 检查对象 | Python code object + 各种输入 guard（shape、dtype、device、对象身份等） | 只有 SymInt 的 `guards_expr` |
| 检查时机 | 每次调用，命中则连编译流程都不进 | 已经进入 Inductor 编译流程，查磁盘时 |
| 失败后果 | 重新抓图（可能特化或重编译） | `guard_miss` → 编译并写入同 key 目录的新候选 |

3.4 节 `n=1` 走静态特化，正是**第一道门禁先拦下**的结果：动态图的 `2 <= s77` 在 Dynamo 层就不成立，于是重新抓了一张静态图，连 key 都换了，根本不会走到 FX Graph Cache 的 `guard_miss`。`guards_expr` 只兜底那些「Dynamo 已经决定用符号图、但符号范围仍需约束」的情形。

### 4.2 一个 pickle 里的两个 key

3.1 节看到 `_fx_graph_cache_key` 与 `cache_key` 不同，它们分属两层：

```text
_fx_graph_cache_key  →  fxgraph/<key[1:3]>/<key>/<sha256(pickle)>   （L1：图 + 元数据 + config 的身份）
cache_key            →  <cache_key[1:3]>/<cache_key>.main.cpp/.so   （L3：生成码 + 编译器指纹的身份）
```

`prepare_for_serialization()` 把 `current_callable` 清成 `None`，只留下 `source_code` 和 `cache_key`：加载时不必重新跑代码生成，按 `cache_key` 把已编译的 `.so` 取回来重新接线。这就是第 067 期「L1 命中往往 L3 也命中」的物理原因——**两份身份被装进同一个包裹**。

### 4.3 与 AOTAutograd Cache、Inductor Code Cache 的耦合

把第 067 期的漏斗按本期证据再细化一层：

- `fxgraph_cache_hit` 与 `autograd_cache_hit` 常常成对出现（第 067 期实测），因为两者共用同一条图分解流水线；`guards_expr` 是在 Inductor 侧 `_save_graph` 里生成的，但 AOTAutograd 也有自己调用 `load_with_key(evaluate_guards=...)` 的入口（`codecache.py:2208` 注释）。
- `config.unsafe_skip_cache_dynamic_shape_guards=True` 会把 `evaluate_guards` 直接换成 `lambda x, y: True`（`codecache.py:2220`，源码）——所有 guard 一律放行，用正确性换命中率。这是调缓存时的高危旋钮。

### 4.4 与 `torch.export` guard 的对照（第 063 期）

第 063 期里 `torch.export` 对静态图喂入 batch=3 会明确报 `AssertionError Guard failed: x.size()[0] == 2`；用 `Dim("batch", min=1, max=16)` 后才出现 `range_constraints` 里的 `VR[1,16]`。和本期对照：

- `export` 把假设**显式化、外置化**：guard 是产物契约的一部分，违反就报错，由部署方负责满足。
- `compile` 把假设**隐式化、内部化**：guard 一部分在 Dynamo、一部分在 pickle 的 `guards_expr` 里，违反就自动重编译，用户几乎无感。

同一个 `2 <= L['t0']`，在 export 里是你写下的 `Dim(min=2)`，在 compile 里是框架替你算出来的一行字符串。

### 4.5 与编译配置的关系：订正第 067 期

3.2 节已经用真跑推翻了「改 `cpp.simdlen` 只失效 L3」的推断。机制上（`codecache.py:1645` 源码 + 配料表 603 行 `inductor_config`）：`FxGraphHashDetails` 一行不落地把 portable 配置纳入了**最外层 key**，因此任何影响 Inductor 代码生成的 config 改动都会让 L1 失配。第 053 期还讲过 `cpp.simdlen` 单位是 bit、在 ARM 上设 `256` 会静默退标量——现在你知道它连缓存一起失效，调试时更容易解释「为什么改了配置之后第一次特别慢」。

---

## 五、什么时候该用 / 不该用

**该关注这套机制的场景：**

- **多进程 / 反复冷启动**：服务重启、分布式 worker 拉起、CI 里跑多次 benchmark，L1 命中直接省掉抓图 + 图分解（第 067 期冷热差 5 倍以上）。
- **动态形状服务**：同一模型要 serving 变化的 batch/seq，必须理解 key 与 guard 的分工，才能解释为什么某些 shape 命中、某些 shape 重编。
- **排查「改了代码没生效」或「没改代码却重编」**：直接 `pickle.loads` 拆 `_fx_graph_cache_debug_lines`，比对行首 hash，比猜快得多。

**不该依赖它的场景：**

- **交互式开发期频繁改模型**：每次改常数/结构都会改 key，缓存帮不上忙，反而要记得清 `TORCHINDUCTOR_CACHE_DIR` 避免磁盘膨胀。
- **需要严格可复现的生成码**：缓存命中意味着你拿到的是旧产物，不是当前 `config` 新生成的码；做编译产物对照实验时应给每次实验独立 cache dir。
- **用 `dynamic=True` 替代 shape 规划**：0/1 特化、guard 下界都会带来额外编译，动态不是免费的。

---

## 六、常见坑（4 个）

1. **`guards_expr=None` 不代表没有 guard。** 静态 shape 的约束已经体现在 key 的 `TensorMetadata(shape=...)` 里，目录名就是门禁；只有动态 SymInt 才会留下字符串 `guards_expr`。误读这一点会以为「缓存没有校验」而乱用 `unsafe_skip_cache_dynamic_shape_guards`。
2. **改 `inductor_config` 会连 L1 一起失效。** `inductor_config` 整份配置在 `FxGraphHashDetails` 里（源码 `codecache.py:1645`）；第 067 期练习答案曾推断「只失效 L3」，本期已订正。做 config A/B 时若想复用 L1，只能接受它重新编译，或把实验拆到独立 cache dir 保持口径干净。
3. **`dynamic=True` 下小维度仍会特化。** 3.4 节 `n=1` 实测生成了 `guards_expr=None` 的新 key；`2 <= L['t0']` 的下界 2 也说明动态维度从 2 起。以为一次 `dynamic=True` 就覆盖所有 shape，会在 batch=1 的线上流量里吃到意外冷编译。
4. **手工改 pickle 不算合法扩容。** 3.5 节往同目录塞候选只是为了演示 `iterate_over_candidates` 的求值机制；真实 guard 由 `ShapeEnv.produce_guards_expression` 与 Dynamo 的 guard 体系共同维护，手写的 guard 不会同步到 Dynamo 帧缓存，可能让生成的符号代码在不合法的 shape 上跑出错误或崩溃。

---

## 七、一句话总结

`fxgraph/` 里那份 pickle 同时装了两样东西：**`_fx_graph_cache_key` 是身份证**（图、输入元数据、整份 config，决定你去哪个目录），**`guards_expr` 是门禁条**（只对 SymInt，静态时为 `None`、动态时为 `2 <= L['t0']` 这类字符串，决定同目录下哪个候选能放行）——动态形状不是取消了 guard，而是把 guard 从 key 里的常量挪到了文件里的条件。

---

## 八、今日练习

<details><summary>今日练习 · 参考答案</summary>

在 3.2 节的脚本基础上，把 `cfg.cpp.simdlen = 256` 换成 `torch._inductor.config.cpp.dynamic_threads = True`，在同一缓存目录里连续跑「默认 → `dynamic_threads=True` → 再默认」三个独立进程：

1. 预测：`_fx_graph_cache_key` 会不会变？`fxgraph_cache_hit` / `miss` 各是多少？
2. 把新生成的 pickle 的 `_fx_graph_cache_debug_lines` 与默认那份做集合差，找出导致 key 变化的那一行。
3. 思考：为什么这一行必须进 key？（提示：第 053 期讲过 `#pragma omp parallel num_threads(N)` 是**编译期写死**的。）

```py
# 参考做法：复用 3.2 节的 CHILD，把 cfg.cpp.simdlen 换成 cfg.cpp.dynamic_threads
# 并在子进程里打印 [l for l in o._fx_graph_cache_debug_lines if "cpp.dynamic_threads" in l]
# 预期：dynamic_threads 也是 inductor_config 的一项 → 进 _fx_graph_cache_key → L1 miss；
# 对应 debug line 为 inductor_config[cpp.dynamic_threads]: True。
# 由于它改变生成码里的线程数策略，复用旧 .so 会用错线程数，所以必须失效。
```

</details>
