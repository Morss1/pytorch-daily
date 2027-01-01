# PyTorch 每日一课 · 第 075 期

## Dynamo 图区域去重（GraphRegionTracker → invoke_subgraph）—— 一次编译内部，重复子图是怎么被认出来的

- 日期：2027-01-02
- 难度：⭐⭐⭐⭐⭐
- 前置知识：`torch.compile` 基本用法、FX Graph 的 node/args 概念（本期独立可读，不依赖前几期）
- 预计阅读时间：22 分钟
- 关联：第 067 期（编译缓存四层漏斗）、第 068 期（L1 FX Graph Cache 配料表）、第 071 期（Dynamo 帧缓存 guard）、第 072 / 073 期（全局状态 11 字段与三张清单）、第 074 期（L2 AOTAutograd Cache）、第 062 期（FakeTensor 元数据）

> **结论先行**：`GraphRegionTracker` **不是 CSE**。它给每个 FX 节点算的 key 是「10 元组全局状态 + 源码文件名/行号/指令指针 + 规范化后的输入参数元数据」的 SHA256（`graph_region_tracker.py:235-247`）。因此**不同行手写两遍相同表达式完全不会去重，同一个循环跑四遍才会**。本机 torch 2.14.0 CPU 全真跑：4 次等元数据循环 → 5 个 size=4 重复桶、1 组 4 个 ×4 节点的相同区域；开 `use_graph_deduplication=True` 后 24→17 节点、插入 4 个 `invoke_subgraph` 与 1 个共享子模块，数值与 eager 一致。对 073 期留下的「推断」做实测收口：10 元组里唯一独立于 L0/L1 的 `saved_tensors_hooks` 字段，**跨编译切换只换 hash 值、命中数不变；同图内中途切换才把 5 个 size=4 桶劈成 5 组 size=2、1 组 4×4 区域劈成 2 组 2×4**。

---

## 1. 这个领域解决什么问题

Dynamo 捕获 FX 图的方式是**忠实地按 Python 字节码线性展开**。循环展开 4 次，图里就老老实实出现 4 份一模一样的算子链；同一个 helper 函数被调用 4 次，也会出现 4 份。这在两种场景下会变成浪费：

1. **重复计算**：四份等价子图在 Inductor 里各自走一遍调度、分配 buffer、生成代码；如果这份子图里含 reduction 或大尺寸中间张量，还需要四份临时显存。
2. **编译与调度膨胀**：大模型里「同一个 block 重复 N 层」是常态，N 很大时图规模和编译时间跟着线性涨。

常见直觉是「让编译器做 CSE 把相同节点合并掉」。但 CSE 只能合并**单个节点**，且要求输入节点完全相同；而「一段多节点、带多个外部输出的区域」要整体折叠成一份共享实现，需要的是**图区域级去重**：

- 先找出「哪些节点彼此等价」；
- 再沿着依赖边把等价节点**成片扩张**成若干条结构一致的区域；
- 最后把每一片区域替换成对**同一个子图**的 `invoke_subgraph` 高阶算子（HOP）调用。

PyTorch 2.14 把这条链路拆在三个文件里：`torch/_dynamo/graph_region_tracker.py`（识别）、`torch/_dynamo/graph_deduplication.py`（抽子图与替换）、`torch/_dynamo/config.py:609-618`（三个实验性开关）。它默认关闭，是理解 Dynamo 图变换能力边界的一块拼图，也是 073 期「三张全局状态清单」里那张 10 元组真正发挥作用的地方。

**类比**：把编译想成一条流水线。CSE 是「同一工位、同一批来料 → 只做一次」；图区域去重是「同一条工序卡（源码位置）+ 同样规格的来料（shape/dtype/stride）+ 同样的车间规章（全局状态）→ 四份订单共用同一张工序卡」。注意：**同一个工序卡在不同产线（不同代码行）手写两遍，系统不认为它们是同一张卡**——这是它和 CSE 最本质的差别。

---

## 2. 核心思想：按「工位 + 来料规格」寻址，而不是按内容寻址

### 2.1 三段机制

**第一段 · 追踪期（track_node）**：`OutputGraph.create_node` 在每次往图里加节点时，只要 `use_graph_deduplication` 或 `track_nodes_for_deduplication` 为真，就调用 `region_tracker.track_node(tx, node)`（`output_graph.py:4188-4192`）。核心哈希是：

$$
h = \text{SHA256}\big(\text{pickle}(K_{\text{global}},\ \text{filename},\ \text{lineno},\ \text{IP},\ \text{normalize}(\text{args}))\big)
$$

其中 $K_{\text{global}} = \text{get\_global\_state\_key()}$ 是 10 元组。两个字典记录结果：`hash_to_duplicates[h]` 存所有同 key 节点，`node_to_duplicates[node]` 反向指回这个列表。若某个参数不可 pickle，抛 `NodeHashException` 后静默跳过该节点，不中断编译。

**第二段 · 区域扩张（get_identical_regions）**：只看 `len(group) > 1` 的桶，按拓扑序**从后往前**处理，保证先拿到最大且不重叠的区域。每个区域从 1 个节点起步，用 `BackwardBfsArgIter` 沿 `args/kwargs` 反向 BFS 逐节点扩张；判据是 `_is_identical(candidate, current_node)`——即两个节点在 `node_to_duplicates` 里指向**同一个列表**。此外还需满足：不在 `seen_nodes`、不是 `placeholder`/`get_attr`、不会引入环（`RegionWrapper.will_inclusion_create_cycle`）。最后只保留长度 > 1 的区域组。

**第三段 · 替换（apply_graph_deduplication）**：取每组第一个区域抽成独立 `torch.fx.GraphModule`，外部输入变成 placeholder，用 `install_subgraph` 挂进 `nn_modules`；再把每个区域替换成 `invoke_subgraph` 调用 + 若干 `getitem`，擦除原节点，最后 `_stable_topological_sort` 整理顺序。

### 2.2 先看定义面：三个开关与 10 元组


```python
import torch
from dataclasses import fields
from torch._dynamo import config, graph_region_tracker as grt
from torch._inductor.codecache import extract_tensor_metadata_for_cache_key

print("FLAGS", config.use_graph_deduplication,
      config.track_nodes_for_deduplication, config.graph_deduplication_lint)
k = grt.get_global_state_key()
print("KEY_LEN", len(k))
for i, v in enumerate(k):
    print("  G", i, repr(v))
p = grt.InputPickler()
picked = [c.__name__ for c in p.dispatch_table if c.__name__ in
          ("FakeTensor", "SymInt", "SymBool", "SymFloat")]
print("PICKER_SPECIAL", picked)
print("LOG_ARTIFACT", grt.graph_expansion_log.name.split(".")[-1])
x = torch.randn(8, 8)
meta = extract_tensor_metadata_for_cache_key(x)
print("TENSOR_META_FIELDS", len(fields(meta)))
```

```text
FLAGS False False False
KEY_LEN 10
  G 0 True
  G 1 False
  G 2 4
  G 3 (True, True)
  G 4 (True, True)
  G 5 torch.float32
  G 6 False
  G 7 False
  G 8 False
  G 9 True
PICKER_SPECIAL ['FakeTensor', 'SymInt', 'SymBool', 'SymFloat']
LOG_ARTIFACT __graph_region_expansion
TENSOR_META_FIELDS 17
```

`G 0..G 9` 是源码里 `get_global_state_key()`（`graph_region_tracker.py:153-165`）的 10 个位置。注意 `G 3`/`G 4` 是二元组 `(True, True)`，而 072/073 期的 L0 guard 里对应字段是标量 `0/1`——两张表结构就不同。`InputPickler.dispatch_table` 注册了 4 个特殊类型，把 `FakeTensor` 压成 17 个元数据字段、把 `SymInt/SymBool/SymFloat` 压成字符串，避免把真实张量或符号对象 pickle 进 key。

### 2.3 反直觉验证：手写重复 ≠ 循环重复


```python
import torch
import torch._dynamo as dynamo
from torch._dynamo import config, output_graph as og

captured = {}
_orig = og.OutputGraph.dedup_pass
def _spy(self):
    captured["tracker"] = self.region_tracker
    return _orig(self)
og.OutputGraph.dedup_pass = _spy
def backend(gm, example_inputs):
    captured["gm"] = gm
    return gm.forward

def fn_lines(x):
    a = torch.sin(x) + 1.0
    b = torch.sin(x) + 1.0
    c = torch.cos(a) * b
    d = torch.cos(a) * b
    return c + d

def fn_loop(xs):
    outs = []
    for x in xs:
        t = x + 1.0
        u = torch.sin(t) * torch.cos(t)
        outs.append(u)
    return outs[0] + outs[1] + outs[2] + outs[3]

config.track_nodes_for_deduplication = True
config.use_graph_deduplication = False
x = torch.randn(8, 8)
xs = tuple(torch.randn(8, 8) for _ in range(4))
for name, fn, inp in [("LINES", fn_lines, x), ("LOOP", fn_loop, xs)]:
    captured.clear()
    dynamo.reset()
    out = torch.compile(fn, backend=backend)(inp)
    ref = fn(inp)
    tr, gm = captured["tracker"], captured["gm"]
    regions = tr.get_identical_regions(gm.graph)
    sizes = sorted([len(v) for v in tr.hash_to_duplicates.values()], reverse=True)
    dups = sum(1 for s in sizes if s > 1)
    print(name, "NODES", len(list(gm.graph.nodes)), "OK", torch.allclose(out, ref),
          "BUCKETS", len(sizes), "DUPS", dups, "TOP_SIZES", sizes[:dups],
          "REGION_GROUPS", len(regions),
          "REGION_SIZES", [[len(r) for r in g] for g in regions])
```

```text
LINES NODES 11 OK True BUCKETS 10 DUPS 0 TOP_SIZES [] REGION_GROUPS 0 REGION_SIZES []
LOOP NODES 24 OK True BUCKETS 8 DUPS 5 TOP_SIZES [4, 4, 4, 4, 4] REGION_GROUPS 1 REGION_SIZES [[4, 4, 4, 4]]
```

`LINES` 里 `a` 与 `b`、`c` 与 `d` 在数值上完全等价，图里也确实是 4 个独立节点，但 `DUPS 0`、`REGION_GROUPS 0`——因为 `lineno` 和 `instruction_pointer` 不同，每个节点的 key 都是单身桶。`LOOP` 里四轮迭代走的是**同一行源码**，所有 4 个算子（add/sin/cos/mul）都拿到同 key，于是 5 个 size=4 桶、1 组 4 个 ×4 节点的区域。**记住这条判据：想让去重生效，重复必须来自同一份代码被多次执行（循环、同一个函数被多次调用），而不是复制粘贴。**

---

## 3. 在 PyTorch 中怎么用：打开开关、观测命中、看替换结果

三个开关都在 `torch._dynamo.config`（`config.py:609-618`）：

| 开关 | 默认 | 作用 |
|---|---|---|
| `use_graph_deduplication` | `False` | 真正执行区域识别 + `invoke_subgraph` 替换 |
| `track_nodes_for_deduplication` | `False` | 只追踪不替换（测试用）；`use_graph_deduplication=True` 时**被忽略** |
| `graph_deduplication_lint` | `False` | 每替换一个区域后打印 `_detect_cycles` 结果并跑 `graph.lint()` |

`region_tracker` 挂在 `OutputGraph` 上（`output_graph.py:758`），不在最终 `GraphModule` 上；要读命中计数，可以在自定义 backend 之外包一层 `OutputGraph.dedup_pass` 拿 `self.region_tracker`——下面 `TRACK` 与 `DEDUP` 两档用同一份负载对照：


```python
import io, contextlib
import torch
import torch._dynamo as dynamo
from torch._dynamo import config, output_graph as og

captured = {}
_orig = og.OutputGraph.dedup_pass
def _spy(self):
    captured["tracker"] = self.region_tracker
    return _orig(self)
og.OutputGraph.dedup_pass = _spy
def backend(gm, example_inputs):
    captured["gm"] = gm
    return gm.forward

def fn_loop(xs):
    outs = []
    for x in xs:
        t = x + 1.0
        u = torch.sin(t) * torch.cos(t)
        outs.append(u)
    return outs[0] + outs[1] + outs[2] + outs[3]

xs = tuple(torch.randn(8, 8) for _ in range(4))
for name, track, use, lint in [("TRACK", True, False, False), ("DEDUP", False, True, True)]:
    config.track_nodes_for_deduplication = track
    config.use_graph_deduplication = use
    config.graph_deduplication_lint = lint
    captured.clear()
    dynamo.reset()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = torch.compile(fn_loop, backend=backend)(xs)
    ref = fn_loop(xs)
    tr, gm = captured["tracker"], captured["gm"]
    regions = tr.get_identical_regions(gm.graph)
    invoke = [n for n in gm.graph.nodes if "invoke_subgraph" in str(n.target)]
    lint_lines = buf.getvalue().strip().splitlines()
    print(name, "NODES", len(list(gm.graph.nodes)), "OK", torch.allclose(out, ref),
          "INVOKE", len(invoke), "REGIONS_AFTER", len(regions),
          "BUCKETS", len(tr.hash_to_duplicates),
          "DUPS", sum(1 for v in tr.hash_to_duplicates.values() if len(v) > 1),
          "SUBMODS", len(list(gm.modules())) - 1)
    print("  LINT_LINES", len(lint_lines),
          "ALL_CYCLE_FREE", all(s == "no cycle detected" for s in lint_lines))
```

```text
TRACK NODES 24 OK True INVOKE 0 REGIONS_AFTER 1 BUCKETS 8 DUPS 5 SUBMODS 0
  LINT_LINES 0 ALL_CYCLE_FREE True
DEDUP NODES 17 OK True INVOKE 4 REGIONS_AFTER 0 BUCKETS 8 DUPS 5 SUBMODS 1
  LINT_LINES 4 ALL_CYCLE_FREE True
```

两档的 `BUCKETS 8`、`DUPS 5` 完全一致，说明**替换阶段不改哈希桶**。差别在输出端：`TRACK` 保留 24 个节点、`REGIONS_AFTER 1`；`DEDUP` 把 24 压到 17 个节点，插入 4 个 `invoke_subgraph` 和 1 个共享子模块，数值与 eager 一致（`OK True`），4 次 lint 全部 `no cycle detected`。

这里有个容易误读的地方：**`DEDUP` 的 `REGIONS_AFTER 0` 不代表「没命中」**，恰恰相反——`get_identical_regions` 是在替换**之后**调用的，旧区域已被擦除，所以返回空。要统计本次命中了几个区域，得在 `dedup_pass()` 之前取值，或改数 `invoke_subgraph` 节点。

---

## 4. 围绕该领域展开

### 4.1 10 元组的第四道门：把 073 期的「推断」收口成实测

073 期把三张全局状态清单摆在一起：L0 `GlobalStateGuard` 11 字段守准入、10 元组 `get_global_state_key()` 认节点身份、L1 `FxGraphHashDetails` 定磁盘料号。沿 11 字段轴是 $11 \supset 9 \supset 8$ 的嵌套；但反向拨动 `saved_tensors_hooks` 时嵌套被打破——**它只改 10 元组的 `G 9`，L0 与 L1 全无感**。073 当时只能推断「10 元组变化会改变图分区身份」，没有直接打印去重命中计数。下面用三态实测补上：


```python
import torch
import torch._dynamo as dynamo
from torch._dynamo import config, output_graph as og

captured = {}
_orig = og.OutputGraph.dedup_pass
def _spy(self):
    captured["tracker"] = self.region_tracker
    return _orig(self)
og.OutputGraph.dedup_pass = _spy
def backend(gm, example_inputs):
    captured["gm"] = gm
    return gm.forward

def set_hooks(on):
    if on:
        torch._C._autograd._saved_tensors_hooks_enable()
    else:
        torch._C._autograd._saved_tensors_hooks_disable("disabled")

def fn_loop(xs):
    outs = []
    for x in xs:
        t = x + 1.0
        u = torch.sin(t) * torch.cos(t)
        outs.append(u)
    return outs[0] + outs[1] + outs[2] + outs[3]

def fn_split(xs):
    outs = []
    for i, x in enumerate(xs):
        set_hooks(i < 2)
        t = x + 1.0
        u = torch.sin(t) * torch.cos(t)
        outs.append(u)
    set_hooks(True)
    return outs[0] + outs[1] + outs[2] + outs[3]

xs = tuple(torch.randn(8, 8) for _ in range(4))
config.track_nodes_for_deduplication = True
config.use_graph_deduplication = False
cases = [
    ("BASE", fn_loop, None),
    ("CROSS", fn_loop, torch.autograd.graph.disable_saved_tensors_hooks("off")),
    ("SPLIT", fn_split, None),
]
keys = {}
for name, fn, ctx in cases:
    captured.clear()
    dynamo.reset()
    if ctx is not None:
        with ctx:
            out = torch.compile(fn, backend=backend)(xs)
            ref = fn(xs)
    else:
        out = torch.compile(fn, backend=backend)(xs)
        ref = fn(xs)
    tr, gm = captured["tracker"], captured["gm"]
    regions = tr.get_identical_regions(gm.graph)
    sizes = sorted([len(v) for v in tr.hash_to_duplicates.values()], reverse=True)
    dups = sum(1 for s in sizes if s > 1)
    keys[name] = sorted(k for k, v in tr.hash_to_duplicates.items() if len(v) > 1)
    print(name, "NODES", len(list(gm.graph.nodes)), "OK", torch.allclose(out, ref),
          "BUCKETS", len(sizes), "DUPS", dups, "TOP_SIZES", sizes[:dups],
          "REGION_GROUPS", len(regions),
          "REGION_SIZES", [[len(r) for r in g] for g in regions])
print("KEY_EQUAL_BASE_CROSS", set(keys["BASE"]) == set(keys["CROSS"]))
```

```text
BASE NODES 24 OK True BUCKETS 8 DUPS 5 TOP_SIZES [4, 4, 4, 4, 4] REGION_GROUPS 1 REGION_SIZES [[4, 4, 4, 4]]
CROSS NODES 24 OK True BUCKETS 8 DUPS 5 TOP_SIZES [4, 4, 4, 4, 4] REGION_GROUPS 1 REGION_SIZES [[4, 4, 4, 4]]
SPLIT NODES 29 OK True BUCKETS 17 DUPS 11 TOP_SIZES [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2] REGION_GROUPS 2 REGION_SIZES [[4, 4], [4, 4]]
KEY_EQUAL_BASE_CROSS False
```

三态给出三条不同层次的结论：

| 态 | 触发方式 | 重复桶 | 相同区域组 | 哈希 key | 判定 |
|---|---|---|---|---|---|
| `BASE` | 4 轮全程 hooks 开启 | 5 个 size=4 | 1 组 `[[4,4,4,4]]` | 基准 | 全部 4 份折叠 |
| `CROSS` | 整次编译在 hooks 关闭下完成 | 5 个 size=4 | 1 组 `[[4,4,4,4]]` | **与 BASE 不同**（`KEY_EQUAL_BASE_CROSS False`） | key 换了，命中数不变 |
| `SPLIT` | 同一张图内前 2 轮开、后 2 轮关 | 5 组 size=2（外加 C API 切换节点自身形成的桶） | 2 组 `[[4,4],[4,4]]` | 分成两套 | 去重命中被劈成两半 |

**这就是 073 期推断的精确边界**：`saved_tensors_hooks` 确实进入去重 key（`G 9`），但**跨编译改变它只是把整张图的 key 平移到另一格，不影响一次编译内部的折叠率**；只有在**同一张图追踪过程中**切换它，才会把原本同 key 的节点撕成两个桶、让区域组从 1×4 变成 2×2。由此四道门的位置关系也清楚了：

| 层 | 清单 | 粒度 | `saved_tensors_hooks` 的影响 |
|---|---|---|---|
| L0 帧缓存 guard | 11 字段 JSON | 一次调用能否复用编译产物 | 无感（073 实测） |
| **图区域去重** | **10 元组 + 源码位置 + 输入元数据** | **单张图内部哪些节点/区域等价** | **换 key；同图内切换会砍半命中** |
| L1 FX Graph Cache | 30 属性 → 659 行配料表 | 磁盘上单图产物料号 | 无感（073/074 实测） |
| L2 AOTAutograd Cache | L1 key + `autograd_config` 等 | 前后向图对与提货单 | 未改 key（074 实测） |

注意 `SPLIT` 的 `NODES 29` 比 `BASE` 多 5 个：Dynamo 把 `torch._C._autograd._saved_tensors_hooks_enable/disable` 这几次 C API 调用**也作为 FX 节点记进了图里**。也就是说，用切换全局开关的方式做实验，开关本身会污染图和 hash 桶；这是源码级事实，不是噪声。

### 4.2 输入元数据怎么进 key：`_normalize_args` 与 FakeTensor

`_extract_args`（`:121-127`）把 `Node` 参数换成 `node.meta["example_value"]`，把 `int`/`Tensor` 原样留下，其余返回 `None`；`InputPickler` 遇到 `FakeTensor` 就调 `extract_tensor_metadata_for_cache_key`，编码成 17 个字段（dtype、shape、stride、device、layout、memory_format、storage_offset、storage_bytes、requires_grad、is_quantized、is_conj、is_neg、is_inference、is_sparse、is_coalesced、dense_dim、sparse_dim）。所以「同一行代码、不同输入形状」也不会命中：


```python
import torch
import torch._dynamo as dynamo
from torch._dynamo import config, output_graph as og

captured = {}
_orig = og.OutputGraph.dedup_pass
def _spy(self):
    captured["tracker"] = self.region_tracker
    return _orig(self)
og.OutputGraph.dedup_pass = _spy
def backend(gm, example_inputs):
    captured["gm"] = gm
    return gm.forward

def fn_shape(xs):
    outs = []
    for x in xs:
        u = torch.sin(x + 1.0) * torch.cos(x + 1.0)
        outs.append(u.sum())
    return outs[0] + outs[1] + outs[2] + outs[3]

xs_same = tuple(torch.randn(8, 8) for _ in range(4))
xs_diff = tuple(torch.randn(8 * (i + 1), 8) for i in range(4))
config.track_nodes_for_deduplication = True
config.use_graph_deduplication = False
for name, xs in [("SAME_SHAPE", xs_same), ("DIFF_SHAPE", xs_diff)]:
    captured.clear()
    dynamo.reset()
    out = torch.compile(fn_shape, backend=backend)(xs)
    ref = fn_shape(xs)
    tr, gm = captured["tracker"], captured["gm"]
    regions = tr.get_identical_regions(gm.graph)
    sizes = sorted([len(v) for v in tr.hash_to_duplicates.values()], reverse=True)
    dups = sum(1 for s in sizes if s > 1)
    big = [v for v in tr.hash_to_duplicates.values() if len(v) > 1]
    ops = sorted({str(n.op) for grp in big for n in grp})
    print(name, "NODES", len(list(gm.graph.nodes)), "OK", torch.allclose(out, ref),
          "BUCKETS", len(sizes), "DUPS", dups, "TOP_SIZES", sizes[:dups],
          "REGION_GROUPS", len(regions), "DUP_OPS", ops)
```

```text
SAME_SHAPE NODES 32 OK True BUCKETS 10 DUPS 7 TOP_SIZES [4, 4, 4, 4, 4, 4, 4] REGION_GROUPS 1 DUP_OPS ['call_function', 'call_method', 'placeholder']
DIFF_SHAPE NODES 32 OK True BUCKETS 28 DUPS 1 TOP_SIZES [4] REGION_GROUPS 0 DUP_OPS ['placeholder']
```

`SAME_SHAPE` 7 个重复桶、1 组区域；`DIFF_SHAPE` 只剩 1 个 size=4 桶，且 `DUP_OPS ['placeholder']`——四个 placeholder 没有参数，`_normalize_args` 为空，它们的 hash 只由**创建位置**决定，与自身输出元数据无关（节点自身输出不进 key，进 key 的是**输入参数**的元数据）。而 `fully_expand_region_group`（`:464-465`）明确排除 `placeholder`/`get_attr`，所以这个桶无法扩张，`REGION_GROUPS 0`。这条细节同时解释了为什么「输入 shape 不同」会同时打断单节点命中与区域扩张。

### 4.3 识别到了也不一定替换：三条拒绝条件

`apply_graph_deduplication` 在替换阶段还会主动放弃某些区域（源码 `graph_deduplication.py`）：

1. **输入发生原地修改**：`track_node_mutations` 记录 `node_to_mutated_arg_positions`（`:277-297`）；`_replace_region_with_subgraph` 发现被修改的参数位置就 `NYI: Failed to substitute ... due to mutation` 直接返回（`:144-149`）。子图 HOP 当前不支持输入 mutation。
2. **存在 storage 别名**：`_has_aliasing`（`:487-544`）用 `StorageWeakRef` 检查「输入-输入」「输出-输出」「输入-输出」三种共享 storage，任一命中即放弃；HOP 不支持输入输出别名。
3. **无外部输入**：`if not list(external_node_usages): continue`（`:86-88`），连占位符都不需要、可在编译期求值的区域跳过。

此外，`_add_global_state_dependencies`（`:426-459`）把 `torch.amp._enter_autocast` / `_exit_autocast` 设成全局依赖锚点，保证稳定拓扑排序不会把节点挪出 autocast 区间——这与 072/074 期「autocast 状态守 L0 但不换 L1」是同一个关注点在**图内顺序**上的投影。

### 4.4 在整个生态中的位置

| 已发期 | 关联点 |
|---|---|
| 073（三张全局状态清单） | 10 元组 `get_global_state_key()` 的真实用途；本期把「分区复用变化」从推断升级为实测 |
| 074（L2 AOTAutograd Cache） | 都是「复用一份已算好的东西」：074 跨进程复用自动微分结果，075 单图内复用重复区域 |
| 068 / 071（L1 / L0） | 四道门各自裁出的状态切片不同，嵌套关系在 `saved_tensors_hooks` 上破裂 |
| 062（FakeTensor） | 17 个元数据字段由 FakeTensor 经 `InputPickler` 编码进 hash |
| 063 / 064（export / AOTI） | 替换产物是 `invoke_subgraph` HOP，与 export 的图内子图抽象同源 |
| 040（算子融合） | Inductor 的 fusion 作用在区域去重**之后**；去重减少重复区域数，也减少了后续调度与融合的候选 |

---

## 5. 什么时候该用 / 不该用

**该考虑**（前提：2.14 里仍是实验性 flag，先验证数值等价再谈收益）：

- 捕获后的图里有大量由**同一循环/同一函数调用**展开出的、输入元数据一致的区域，且单区域节点数 ≥ 3；
- 区域内无 mutation、无 aliasing，且对外部有输入；
- 想减少图规模与编译时间，或希望重复 block 在 Inductor 侧只调度一次。

**不该用**：

- 手写的重复代码分布在不同行——`lineno`/`IP` 不同，追踪阶段就命中不了，白付追踪开销；
- 循环迭代里带常量偏移（例如上一节的 `x + i`）：`i` 以 `int` 进 `_normalize_args`，把 `add` 节点拆成 4 个单身桶，区域被截短；换成「4 个同元数据输入张量」才折叠得完整；
- 含 in-place 操作或别名语义的图，会被替换阶段拒绝；
- 生产环境默认配置：三个开关默认全 `False`，`track_nodes_for_deduplication` 源码注释明确写着 `testing only`。

---

## 6. 常见坑

1. **把 `GraphRegionTracker` 当 CSE**：key 含 `filename/lineno/instruction_pointer`，同内容不同行 = 0 命中。要验证「是否等价」看的是源码位置，不是数值或图结构。
2. **替换后再调 `get_identical_regions` 统计命中**：会拿到 0（旧区域已擦除），误判为「没生效」。应在 `dedup_pass()` 前统计，或数 `invoke_subgraph`。
3. **用 `with torch.autograd.graph.disable_saved_tensors_hooks():` 在 Dynamo 追踪里做扰动**：会被 `torch/_dynamo/variables/torch.py:888` 特判拦下，报 `AssertionError: disable_saved_tensors_hooks expects 1 arg, got 0`；要么在编译外整次开关，要么用底层 C API（但后者会被记录成 FX 节点，见 4.1）。
4. **以为 `track_nodes_for_deduplication=True` 会做替换**：它只追踪；反过来，`use_graph_deduplication=True` 时 `track_nodes_for_deduplication` 被忽略，别把两档叠加当成「更全的追踪」。
5. **忽略输入元数据**：shape/dtype/stride 任一不同就换桶；而节点自身输出元数据不进 key（placeholder 的 size-4 桶就是证据）。

---

## 7. 一句话总结

`GraphRegionTracker` 用「10 元组全局状态 + 源码位置 + 输入元数据」给 FX 节点发身份证，把**同一份代码在相同状态下反复跑出来的等价区域**折叠成一份 `invoke_subgraph`；它不是 CSE，也不会跨编译改变命中率——但同图内哪怕只拨动一次 `saved_tensors_hooks`，就足以把命中一劈为二。

---

## 8. 今日练习

把第 2.3 节的 4 轮循环输入 `xs` 保持不变，只把第 4 个张量改成 `dtype=torch.float64`（其余三个仍是 `float32`）。在 `track_nodes_for_deduplication=True`、`use_graph_deduplication=False` 下预测：

1. 重复桶的**个数**与各桶**大小**变成什么？
2. `get_identical_regions()` 返回几组区域、每组几个区域、每个区域几个节点？
3. 为什么 4 个算子不是全军覆没，而是剩下一组 3 份折叠？

<details><summary>今日练习（参考答案）</summary>


```python
import torch
import torch._dynamo as dynamo
from torch._dynamo import config, output_graph as og

captured = {}
_orig = og.OutputGraph.dedup_pass
def _spy(self):
    captured["tracker"] = self.region_tracker
    return _orig(self)
og.OutputGraph.dedup_pass = _spy
def backend(gm, example_inputs):
    captured["gm"] = gm
    return gm.forward

def fn_loop(xs):
    outs = []
    for x in xs:
        t = x + 1.0
        u = torch.sin(t) * torch.cos(t)
        outs.append(u)
    return outs[0] + outs[1] + outs[2] + outs[3]

xs_base = tuple(torch.randn(8, 8) for _ in range(4))
xs_mix = (torch.randn(8, 8), torch.randn(8, 8),
          torch.randn(8, 8), torch.randn(8, 8, dtype=torch.float64))
config.track_nodes_for_deduplication = True
config.use_graph_deduplication = False
for name, xs in [("BASE", xs_base), ("MIX_DTYPE", xs_mix)]:
    captured.clear()
    dynamo.reset()
    out = torch.compile(fn_loop, backend=backend)(xs)
    ref = fn_loop(xs)
    tr, gm = captured["tracker"], captured["gm"]
    regions = tr.get_identical_regions(gm.graph)
    sizes = sorted([len(v) for v in tr.hash_to_duplicates.values()], reverse=True)
    dups = sum(1 for s in sizes if s > 1)
    print(name, "NODES", len(list(gm.graph.nodes)), "OK", torch.allclose(out, ref),
          "BUCKETS", len(sizes), "DUPS", dups, "TOP_SIZES", sizes[:dups],
          "REGION_GROUPS", len(regions),
          "REGION_SIZES", [[len(r) for r in g] for g in regions])
```

```text
BASE NODES 24 OK True BUCKETS 8 DUPS 5 TOP_SIZES [4, 4, 4, 4, 4] REGION_GROUPS 1 REGION_SIZES [[4, 4, 4, 4]]
MIX_DTYPE NODES 24 OK True BUCKETS 12 DUPS 5 TOP_SIZES [4, 3, 3, 3, 3] REGION_GROUPS 1 REGION_SIZES [[4, 4, 4]]
```

**答案**：`MIX_DTYPE` 仍有 5 个重复桶，大小从 `[4,4,4,4,4]` 变成 `[4,3,3,3,3]`；`REGION_GROUPS 1`、`REGION_SIZES [[4,4,4]]`，即前 3 个 `float32` 分支的 4 节点区域仍被完整折叠，第 4 个 `float64` 分支各自落单。

**原因**：`InputPickler` 编码的 17 个元数据字段里含 `dtype`，第 4 个输入的 `FakeTensor` 元数据与前 3 个不同，导致该分支的 add/sin/cos/mul 4 个节点全部换 key，各自落进单身桶；前 3 个分支的 4 个算子仍同 key，构成 4 个 size=3 桶。剩下那个 size=4 桶是 4 个 `placeholder`——它们没有输入参数，`_normalize_args` 为空，hash 只看创建位置，与自身 dtype 无关；但扩张阶段明确排除 `placeholder`，所以它不参与成片。区域扩张只接受 `_is_identical` 全部成立的三条区域，于是得到 1 组 3×4。数值仍与 eager 一致（`OK True`）。

</details>
