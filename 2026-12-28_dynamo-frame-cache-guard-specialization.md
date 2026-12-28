# PyTorch 每日一课 · 第 071 期

## Dynamo 帧缓存：一次编译的「放行条件」是怎么来的

**日期**：2026-12-28 ｜ **难度**：⭐⭐⭐⭐ ｜ **前置知识**：`torch.compile` 基本用法、Python `code` 对象概念 ｜ **预计阅读**：18 分钟

> 关联：第 003 期（torch.compile）、第 021 期（动态形状）、第 062 期（FakeTensor）、第 067 期（四层缓存漏斗）、第 068 期（FX Graph Cache 的 guard）、第 069/070 期（缓存污染与编译上下文）。本期独立可读，不依赖以上任何一期。

---

## 1. 这个领域解决什么问题

`torch.compile` 是把 Python 函数**追踪（trace）成一张图再编译**。追踪的那一刻，Dynamo 看到的是「具体的一次调用」：这个张量是 `(8, 8)`、float32、CPU；那个标量是 `2.0`；全局 `grad_mode` 是开着的。它据此把 Python 字节码特化成一个固定形状的图，再把编译结果挂到**函数对应的 `code` 对象**上。

问题来了：**下一次调用凭什么可以复用这张图？**

如果只按 `code` 对象索引，传 `(16, 16)` 或 `k=3.0` 就会跑到为 `(8, 8), k=2.0` 专门生成的代码上，结果直接错。如果每次调用都重新编译，Python 层的灵活优势就被编译税吃光了。

所以 L0 帧缓存里真正存的不是「一个 code object → 一份编译结果」，而是「**一个 code object → 若干特化版本，每个版本配一套准入条件**」。这套准入条件就是 **guard**，而「哪些值被写进 guard、哪些被放松成符号」就是**特化规则（specialization）**。

一句话抓住这个领域的张力：

> 特化越深，编译出的代码越简单越快，但能命中的调用越少；特化越浅，命中率越高，但图里必须带符号形状与运行时分支。Dynamo 帧缓存的全部工程智慧，都花在**「先赌静态、撞墙再放松」**这条折中线上。

在第 067 期的四层漏斗里，L0 帧缓存是最内侧的一层：进程内、微秒级命中、唯一直接持有 Python 帧局部变量（`f_locals`）和全局状态的缓存。L1 FX Graph Cache、L2 AOTAutograd Cache、L3 Inductor Code Cache 都在它后面；**L0 没过 guard，后面三层根本不会被问到**。所以想知道「为什么又重编译了」，第一现场永远在 L0。

---

## 2. 核心思想：把编译结果当成一张「带核验条款的通行卡」

**类比**。把 `f.__code__` 想成高速入口，把每个编译出的特化版本想成一张通行卡，guard 是卡背面的核验条款：

- 车型条款：`check_tensor(L['x'], ..., size=[8, 8], stride=[8, 1])`
- 数字条款：`L['k'] == 2.0`
- 天气/路况条款：`___check_global_state()`（包含 `grad_mode`、`num_threads`、`allow_tf32` 等 11 个字段）
- 特殊标记条款：5 条 `hasattr(L['x'], '_dynamo_*_indices') == False`

每次调用 `f`，先拿当前帧的局部变量逐条核验（短路：第一条不满足就停）。全过 → 直接执行编译后的版本，跳过 Python 解释；任一失败 → 记录失败原因，退回 Dynamo 重新追踪、生成一张**新卡**，并按 LRU 挂进同一个 `code` 对象的条目列表。

**机制分三层（本机 torch 2.14.0 源码里看到的）**：

1. **Source**：描述「去哪取值」。`LocalSource`（`L['x']`）、`GlobalSource`（`G`）、`TensorPropertySource`、`ShapeEnvSource` 等，定义在 `torch/_dynamo/source.py`。
2. **Guard**：描述「满足什么条件」。`Guard(originating_source, create_fn)` 是 dataclass（`guards.py`），`GuardBuilder` 里对应的 `EQUALS_MATCH`（`guards.py:2820`）、`TYPE_MATCH`（`:2349`）、`GLOBAL_STATE`（`:3334`）、`DEFAULT_DEVICE`（`:3367`）等方法把条件翻译成可执行的检查代码。
3. **GuardManager 树 + CheckFunctionManager**：C++ 侧的 `RootGuardManager` / `GuardManager` / `LeafGuard`（pybind11 暴露为 `torch._C._dynamo.guards.*`）按 `FrameLocalsGuardAccessor` 把叶子组织成树；`CheckFunctionManager.compile_check_fn`（`guards.py:441`）还会为符号形状额外编译一个 Python 形状守卫函数 `__make_guard_fn`，并把 `GuardManagerWrapper` 挂到 `_CacheEntry` 上。运行期 `eval_frame.c` 按 LRU 顺序遍历条目、调用 `root.check(f_locals)`。

**默认特化策略（源码 `torch/_dynamo/config.py`）**：

| 开关 | 2.14 默认值 | 源码位置与含义 |
|---|---|---|
| `assume_static_by_default` | `True` | `config.py:174-178`：只给 `mark_dynamic` 标过的维度分配符号，其余先当静态 |
| `automatic_dynamic_shapes` | `True` | `config.py:184-190`：**第一次总是全静态编译；若因 shape 抖动 guard 失败，就把所有抖动过的维度标成动态重编一次** |
| `specialize_float` | `False` | `config.py:159-162`：float 输入默认不永久按值特化（先值后放松） |
| `specialize_int` | `False` | `config.py:152-157`：动态形状下 int 输入不强制按值特化 |
| `cache_size_limit` | `8`（别名 `recompile_limit`） | `config.py:137`：单个 `code` 对象最多重编 8 次 |
| `dynamic_shapes` | `True` | `config.py:168`：注释明写 **legacy config, does nothing now!** |

注意默认策略里的「**先静态、撞墙再放松**」：这不是两个互斥模式，而是同一条自动升级路径。下面六组实验全部在本机 torch 2.14.0（CPU）真跑，把这条路径的每一步摊开。

---

## 3. 在 PyTorch 中怎么用：把 L0 帧缓存拆开看

`_debug_get_cache_entry_list(code)`（`eval_frame.py:433`）是官方调试入口，返回该 `code` 对象的 L0 条目列表，**按 LRU 顺序（最近使用的在前）**。每个 `_CacheEntry` 的 `guard_manager.code_parts` 就是展平后的 guard 表达式。

### 3.1 一张「通行卡」上到底写了几条

```python
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def f(x, k):
    return (x * k).relu()

opt = torch.compile(f, backend="eager")
opt(torch.randn(8, 8), 2.0)
ents = _debug_get_cache_entry_list(f)
gm = ents[0].guard_manager
parts = gm.code_parts
print("ENTRY", len(ents), "COMPILE_ID", ents[0].compile_id, "GUARD_LINES", len(parts))
# 按来源把 11 条 guard 分成四类
buckets = {"GLOBAL_CTX": 0, "SCALAR": 0, "TENSOR": 0, "DYN_INDEX": 0}
for p in parts:
    if p.startswith("L['k']") or p.startswith("___check_type_id(L['k']"):
        buckets["SCALAR"] += 1
    elif p.startswith("check_tensor"):
        buckets["TENSOR"] += 1
    elif p.startswith("hasattr(L['x'], '_dynamo_"):
        buckets["DYN_INDEX"] += 1
    else:
        buckets["GLOBAL_CTX"] += 1
print("BUCKETS", buckets)
for p in parts:
    if p.startswith("L['k']") or p.startswith("check_tensor"):
        print("LINE", p.split("#")[0].strip())
print("CONFIG", d.config.assume_static_by_default, d.config.automatic_dynamic_shapes,
      d.config.specialize_float, d.config.specialize_int, d.config.cache_size_limit)
```

```text
ENTRY 1 COMPILE_ID 0/0 GUARD_LINES 11
BUCKETS {'GLOBAL_CTX': 4, 'SCALAR': 1, 'TENSOR': 1, 'DYN_INDEX': 5}
LINE L['k'] == 2.0
LINE check_tensor(L['x'], Tensor, DispatchKeySet(CPU, BackendSelect, ADInplaceOrView, AutogradCPU), torch.float32, device=None, requires_grad=False, size=[8, 8], stride=[8, 1])
CONFIG True True False False 8
```

11 条不是随便凑的：`4` 条全局/环境（autograd hooks、`GLOBAL_STATE`、torch function 栈、默认 device）+ `1` 条标量值 + `1` 条张量元数据 + `5` 条 `_dynamo_*_indices` 动态维度标记（由 `DIMENSION_DYNAMIC_MARKING_GUARD` 展开）。`compile_id = 0/0` 是「第 0 个 code 对象的第 0 次编译」。

注意 `check_tensor` 里连 `DispatchKeySet(CPU, BackendSelect, ADInplaceOrView, AutogradCPU)` 都一起 guard 了——换设备/换后端会触发重编译，这是**源码中直接可见**的事实。

### 3.2 特化规则 A：浮点标量「先按值、再按类型」

```python
import re
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def f(x, k):
    return (x * k).relu()

def k_guard(gm):
    # ___check_type_id 尾部的地址每次运行都变，归一化成 <id> 再打印
    line = [p for p in gm.code_parts if "L['k']" in p][0].split("#")[0].strip()
    return re.sub(r"___check_type_id\(L\['k'\], \d+\)",
                  "___check_type_id(L['k'], <id>)", line)

opt = torch.compile(f, backend="eager")
for k in [2.0, 3.0, 4.0, 2.0]:
    opt(torch.randn(8, 8), k)
    ents = _debug_get_cache_entry_list(f)
    print("K", k, "ENTRIES", len(ents), "HEAD_ID", ents[0].compile_id,
          "HEAD_K_GUARD", k_guard(ents[0].guard_manager),
          "GF", sum(len(v) for v in d.guard_failures.values()))
```

```text
K 2.0 ENTRIES 1 HEAD_ID 0/0 HEAD_K_GUARD L['k'] == 2.0 GF 0
K 3.0 ENTRIES 2 HEAD_ID 0/1 HEAD_K_GUARD ___check_type_id(L['k'], <id>), type=<class 'float'> GF 1
K 4.0 ENTRIES 2 HEAD_ID 0/1 HEAD_K_GUARD ___check_type_id(L['k'], <id>), type=<class 'float'> GF 1
K 2.0 ENTRIES 2 HEAD_ID 0/1 HEAD_K_GUARD ___check_type_id(L['k'], <id>), type=<class 'float'> GF 1
```

这就是「先赌静态、撞墙再放松」在标量上的样子：`k=2.0` 先拿 `EQUALS_MATCH`（把 `2.0` 当编译期常量，图里可以直接折叠）；`k=3.0` 打穿它，Dynamo 新编一张 `0/1`，条款从「等于 2.0」**放松成「是 float 就行」（`TYPE_MATCH`）**；之后 `4.0`、`2.0` 都直接命中 `0/1`，不再重编。总账：`2` 个条目、`1` 次 guard 失败。

### 3.3 特化规则 B：新 shape 自动重编译的实证

这一节顺带收掉了长期挂着的「`torch.compile` 遇新 shape 到底重编几次」这个问题。

```python
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def g(x):
    return (x + 1).sin().sum()

def size_stride(gm):
    line = [p for p in gm.code_parts if p.startswith("check_tensor")][0]
    return line.split("size=")[1].split(")")[0]

opt = torch.compile(g, backend="eager")
for n in [8, 8, 16, 24, 32, 16]:
    opt(torch.randn(n, n))
    ents = _debug_get_cache_entry_list(g)
    print("N", n, "ENTRIES", len(ents), "HEAD_ID", ents[0].compile_id,
          "SIZE_STRIDE", size_stride(ents[0].guard_manager),
          "FRAMES", d.utils.counters["frames"]["total"],
          "GF", sum(len(v) for v in d.guard_failures.values()))
```

```text
N 8 ENTRIES 1 HEAD_ID 0/0 SIZE_STRIDE [8, 8], stride=[8, 1] FRAMES 1 GF 0
N 8 ENTRIES 1 HEAD_ID 0/0 SIZE_STRIDE [8, 8], stride=[8, 1] FRAMES 1 GF 0
N 16 ENTRIES 2 HEAD_ID 0/1 SIZE_STRIDE [None, None], stride=[None, 1] FRAMES 2 GF 1
N 24 ENTRIES 2 HEAD_ID 0/1 SIZE_STRIDE [None, None], stride=[None, 1] FRAMES 2 GF 1
N 32 ENTRIES 2 HEAD_ID 0/1 SIZE_STRIDE [None, None], stride=[None, 1] FRAMES 2 GF 1
N 16 ENTRIES 2 HEAD_ID 0/1 SIZE_STRIDE [None, None], stride=[None, 1] FRAMES 2 GF 1
```

六次调用（8、8、16、24、32、16），只编译了**两次**：`0/0` 是静态 `[8, 8]`；第一次换形状（16）触发 1 次 guard 失败，编出 `0/1`，条款变成 `size=[None, None], stride=[None, 1]`（符号化）；此后 24、32、16 全部命中 `0/1`。

这正是 `config.py:184-190` 那段注释的实测兑现：「第一次全静态；因 shape 抖动失败后，把所有抖动维度标成动态重编」。所以**默认配置下，新 shape 不是每个编一次，而是「一次静态 + 一次一劳永逸的动态」**。

### 3.4 guard 树本体：不是字符串列表，是一棵短路的树

`code_parts` 只是用来打印的展平视图；真正执行的是 `RootGuardManager` 树。

```python
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def f(x, k):
    return (x * k).relu()

opt = torch.compile(f, backend="eager")
opt(torch.randn(8, 8), 2.0)
gm = _debug_get_cache_entry_list(f)[0].guard_manager
root = gm.root
print("ROOT", type(root).__name__, "FAIL_COUNT", root.fail_count(),
      "TOP_LEAVES", [type(g).__name__ for g in root.get_leaf_guards()],
      "ACCESSORS", [type(a).__name__ for a in root.get_accessors()])
for i, child in enumerate(root.get_child_managers()):
    print("CHILD", i, type(child).__name__,
          "LEAVES", [type(g).__name__ for g in child.get_leaf_guards()],
          "N_ACCESSORS", len(child.get_accessors()),
          "N_CHILDREN", len(child.get_child_managers()))
# 直接拿伪造的 f_locals 喂给同一个 guard manager，观察短路位置
for k in [2.0, 3.0]:
    rv = gm.check_verbose(dict(x=torch.randn(16, 16), k=k))
    print("CHECK", k, "RESULT", rv.result, "EXECUTED", rv.num_guards_executed,
          "REASON", [p.split("#")[0].strip() for p in rv.verbose_code_parts])
```

```text
ROOT RootGuardManager FAIL_COUNT 0 TOP_LEAVES ['LAMBDA_GUARD', 'GLOBAL_STATE', 'TORCH_FUNCTION_MODE_STACK', 'DEFAULT_DEVICE'] ACCESSORS ['FrameLocalsGuardAccessor', 'FrameLocalsGuardAccessor']
CHILD 0 GuardManager LEAVES ['EQUALS_MATCH'] N_ACCESSORS 0 N_CHILDREN 0
CHILD 1 GuardManager LEAVES ['TENSOR_MATCH', 'DIMENSION_DYNAMIC_MARKING_GUARD'] N_ACCESSORS 0 N_CHILDREN 0
CHECK 2.0 RESULT False EXECUTED 6 REASON ["tensor 'L['x']' size mismatch at index 0. expected 8, actual 16"]
CHECK 3.0 RESULT False EXECUTED 5 REASON ["L['k'] == 2.0"]
```

树形一眼可见：根上 4 个环境叶子（`LAMBDA_GUARD` / `GLOBAL_STATE` / `TORCH_FUNCTION_MODE_STACK` / `DEFAULT_DEVICE`），两个 `FrameLocalsGuardAccessor` 分别指向 `L['k']` 与 `L['x']` 两个子 manager；`L['x']` 下挂 `TENSOR_MATCH` 和 `DIMENSION_DYNAMIC_MARKING_GUARD`。

`check_verbose` 的短路也很干净：同一份「错误输入」`(16,16), k=2.0` 和 `(16,16), k=3.0`，前者先撞张量尺寸（执行 6 条），后者先撞标量值（执行 5 条）。**失败原因只有一个，是最先失败的那条**，这正是 `TORCH_LOGS="recompiles"` 只打印一条 reason 的原因（源码 `guards.py:5432` 注释：`Only the first failed check of guard_manager is reported`）。

### 3.5 三档开关对照，以及撞上重编译上限会发生什么

```python
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def shape_fn(x):
    return (x + 1).sin().sum()

def run_shape(tag, fn, shapes):
    opt = torch.compile(fn, backend="eager")
    out = []
    for n in shapes:
        opt(torch.randn(n, n))
        ents = _debug_get_cache_entry_list(fn)
        line = [p for p in ents[0].guard_manager.code_parts if p.startswith("check_tensor")][0]
        out.append(f"{n}:{len(ents)}:{line.split('size=')[1].split(')')[0]}")
    print(tag, " ".join(out))

# A 默认：静态起步 + 自动动态化
d.reset()
run_shape("DEFAULT", shape_fn, [8, 16, 24, 32])
# B 关掉自动动态化：每个新 shape 各编一次
d.config.automatic_dynamic_shapes = False
d.reset()
run_shape("NO_AUTO_DYN", shape_fn, [8, 16, 24, 32])
# C 关掉静态默认假设：一上来就是符号形状
d.config.automatic_dynamic_shapes = True
d.config.assume_static_by_default = False
d.reset()
run_shape("NO_STATIC_DEFAULT", shape_fn, [8, 16, 24, 32])

# D 关自动动态 + 把上限压到 2：超过后静默回退 eager
d.config.assume_static_by_default = True
d.config.automatic_dynamic_shapes = False
d.config.cache_size_limit = 2
d.reset()
opt = torch.compile(shape_fn, backend="eager")
base_t, base_o = d.utils.counters["frames"]["total"], d.utils.counters["frames"]["ok"]
for n in [8, 16, 24, 32]:
    y = opt(torch.randn(n, n))
    print("LIMIT", n, "ENTRIES", len(_debug_get_cache_entry_list(shape_fn)),
          "DT", d.utils.counters["frames"]["total"] - base_t,
          "DOK", d.utils.counters["frames"]["ok"] - base_o,
          "FINITE", bool(torch.isfinite(y)))
```

```text
DEFAULT 8:1:[8, 8], stride=[8, 1] 16:2:[None, None], stride=[None, 1] 24:2:[None, None], stride=[None, 1] 32:2:[None, None], stride=[None, 1]
NO_AUTO_DYN 8:1:[8, 8], stride=[8, 1] 16:2:[16, 16], stride=[16, 1] 24:3:[24, 24], stride=[24, 1] 32:4:[32, 32], stride=[32, 1]
NO_STATIC_DEFAULT 8:1:[None, None], stride=[None, 1] 16:1:[None, None], stride=[None, 1] 24:1:[None, None], stride=[None, 1] 32:1:[None, None], stride=[None, 1]
LIMIT 8 ENTRIES 1 DT 1 DOK 1 FINITE True
LIMIT 16 ENTRIES 2 DT 2 DOK 2 FINITE True
LIMIT 24 ENTRIES 2 DT 3 DOK 2 FINITE True
LIMIT 32 ENTRIES 2 DT 3 DOK 2 FINITE True
```

三档对照把「谁在制造新条目」分得很清：`DEFAULT` 4 个 shape → 2 条目；`NO_AUTO_DYN` → 4 条目（每个 shape 一张静态卡）；`NO_STATIC_DEFAULT` → 从第一张卡起就是符号形状，1 条目走到底。

D 档是最容易被忽视的坑：`cache_size_limit=2` 时第 3 个 shape 并没有抛异常，输出依然 `FINITE True`，但 `DT=3 / DOK=2` 分叉、`ENTRIES` 停在 2 —— 这次调用**悄悄退回 eager** 了。源码 `convert_frame.py:2000-2053` 写明：超过上限先打 warning 到 stderr，再把帧策略设成 `FrameExecStrategy(RUN_ONLY, RUN_ONLY)`；只有 `fail_on_recompile_limit_hit=True` 或 `fullgraph=True` 才硬失败。

### 3.6 不做内部探测时，用户侧看什么

不需要碰 `_debug_get_cache_entry_list`，有两个官方入口：

```python
import torch
import torch._dynamo as d

def f(x, k):
    return (x * k).relu()

ex = d.explain(f)(torch.randn(8, 8), 2.0)
print("GRAPH_COUNT", ex.graph_count, "BREAKS", ex.graph_break_count,
      "OP_COUNT", ex.op_count, "OUT_GUARDS", len(ex.out_guards))
for g in ex.out_guards:
    print("GUARD", getattr(g.create_fn, "func", g.create_fn).__name__, "|", g.source.name)
```

```text
GRAPH_COUNT 1 BREAKS 0 OP_COUNT 1 OUT_GUARDS 9
GUARD SHAPE_ENV | SHAPE_ENV
GUARD DETERMINISTIC_ALGORITHMS | GLOBAL
GUARD GRAD_MODE | GLOBAL
GUARD DEFAULT_DEVICE | GLOBAL
GUARD GLOBAL_STATE | GLOBAL
GUARD TORCH_FUNCTION_STATE | GLOBAL
GUARD AUTOGRAD_SAVED_TENSORS_HOOKS | GLOBAL
GUARD TENSOR_MATCH | LOCAL
GUARD CONSTANT_MATCH | LOCAL
```

`d.explain(f)(...)`（注意 2.14 是「先 `explain(f)` 再调参数」，老写法 `explain(f, *args)` 会报 `FutureWarning`）给出的是**追踪阶段注册的 9 条 Guard**，按类型分桶：7 条环境/形状，2 条局部变量（`TENSOR_MATCH` 与 `CONSTANT_MATCH`）。它与 3.1 的 11 条 `code_parts` 是同一件事的两种口径：后者把 `DIMENSION_DYNAMIC_MARKING_GUARD` 展成了 5 条 `hasattr`，而 `CONSTANT_MATCH` 在编译后的 C++ 树里落实为 `EQUALS_MATCH`。

更常用的是环境变量 `TORCH_LOGS="guards,recompiles"`，它会打印完整的 `TREE_GUARD_MANAGER` 树、每次 guard 评估延迟的量级、`[0/1] triggered by the following guard failure(s): - 0/0: k == 2.0` 这类重编译原因，以及符号形状生成的 Python 守卫函数 `__make_guard_fn`。排查线上重编译，先看它的 `recompiles` 流就够。

---

## 4. 围绕该领域展开：它在 PyTorch 生态里的位置

```
                    Python 帧进入
                          │
                          ▼
        ┌─────────────────────────────────────┐
        │ L0 Dynamo 帧缓存（本期）              │
        │ code object → [CacheEntry LRU 列表]   │
        │ 每条 = 编译结果 + RootGuardManager 树  │
        │ Source → Guard → GuardManager 树      │
        └───────┬─────────────────────┬─────────┘
       guard 全过│                     │任一 guard 失败
                ▼                     ▼
        直接执行特化图         重编译（compile_id 0/N）
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
           L1 FX Graph Cache   L2 AOTAutograd    L3 Inductor Code Cache
           (pickle + guards_expr)  (前后向图)       (*.cpp / *.so)
```

| 关联对象 | 关联点 | 与本期的关系 |
|---|---|---|
| **第 021 期 · 动态形状** | 符号维度 `s77`、ShapeEnv | 本期 3.3/3.5 给出了「静态如何自动升级为动态」的实测路径 |
| **第 062 期 · FakeTensor** | 零数据影子执行 | trace 期只拿到 shape/dtype/device/stride，这些正是 `check_tensor`  guarding 的素材；FakeTensor 不携带数据，因此 guard 必须显式列出所有被依赖的元数据 |
| **第 067 期 · 四层缓存漏斗** | L0 在漏斗最内侧 | L0 guard 不过，L1~L3 不会有机会命中；`reset()` 只清 L0，不清磁盘 |
| **第 068 期 · FX Graph Cache** | 两级 guard 形态不同 | L0：`RootGuardManager` 树（Python 帧局部变量 + 全局状态）；L1：pickle 里的 `guards_expr` 只对 SymInt，静态 guard 焊进 cache key。动态不是取消 guard，而是把 guard 从 key 的常量挪到文件里的符号条件 |
| **第 070 期 · `GlobalStateGuard`** | 11 个字段 | 就是本期 3.1 那条 `___check_global_state()`；`grad_mode`、`num_threads` 任一变动都让这棵树的根叶子失败 |
| **第 063 期 · `torch.export`** | 显式假设 vs 自动重编 | export 把 guard 升级成运行期的硬断言（静态图喂 batch=3 直接 `AssertionError`），因为部署产物不能现场重编；compile 则可以静默多编一张卡 |
| **第 069 期 · benchmark 污染** | 编译税与清洗 | 第一次调用独占绝大部分耗时；`torch._dynamo.reset()` 清 L0 会重建整棵 guard 树，但热盘 L1 仍在 |

**跨硬件迁移（标注证据边界）**：guard 与 Source/GuardManager 是 Python/框架层抽象，与 NVIDIA GPU 无关；但 `TENSOR_MATCH` 把 `DispatchKeySet` 一并作为条款（3.1 输出里直接可见），所以后端/设备切换必然引发 L0 重编译。对 PrivateUse1 这类新后端接入，这意味着**同一份模型代码在主机与加速器之间切换时，第一件事是重新过一遍 guard，而不是复用旧图**——这一条属于从本机 CPU 输出做的机制性推断，未在非 CPU 后端实测。

**代价的量级**：guard 是每次调用都要付的固定成本，重编译是偶发但昂贵的成本。若一个 `code` 对象维护 $N$ 张卡，每次调用最坏要按 LRU 试 $N$ 棵 guard 树；这就是为什么 `cache_size_limit` 默认只有 8、以及为什么「为每个 batch size 编一张静态图」在长跑服务里会慢慢腐烂。

---

## 5. 什么时候该用 / 不该用

| 场景 | 该不该依赖 L0 帧缓存的默认特化 | 建议 |
|---|---|---|
| 训练 / 推理中 shape 基本固定 | 该用，默认最好 | 第一次静态编译拿到最简单最快的图，零额外符号开销 |
| 推理服务 batch size 或序列长度连续变化 | 该用，但依赖自动动态化 | 默认「一次静态 + 一次动态」足够；若冷启动就想省一次编译，设 `assume_static_by_default=False` |
| 少数几个离散 shape 反复出现、且图结构随 shape 变化很大 | 可以关自动动态化 | `automatic_dynamic_shapes=False`，用有限的几个静态特化换更优图 |
| 输入 shape 无界、又关掉了自动动态化 | **不该** | 迟早撞 `recompile_limit` 并静默回退 eager；要么打开自动动态化，要么用 `torch.export` 的 `Dim(min,max)` 显式约束 |
| 标量/超参每个 batch 都变（如动态 `scale`、`step`） | 默认已放松，别手动加 `specialize_*` | 2.14 默认 `specialize_float=False`；强行 `specialize_float=True` 会每个值编一张 |
| 只跑一两次的短脚本 | 不该 | 编译税远大于收益，直接 eager |
| 要稳定复现 / 做性能基准 | 必须先清洗 | 见第 069 期：`TORCHINDUCTOR_CACHE_DIR` 换目录 + warmup + 确认 `fxgraph_cache_hit` |

---

## 6. 常见坑（4 个）

1. **`dynamic_shapes=True` 是空开关**。本机 `config.py:168` 注释直接写着 `legacy config, does nothing now!`。真正控制特化行为的是 `assume_static_by_default` 与 `automatic_dynamic_shapes`，调 `dynamic_shapes` 不会有任何效果。
2. **撞 `recompile_limit` 默认不报错**。只有 stderr 一条 warning，帧被标 `RUN_ONLY` 静默跑 eager（3.5 的 D 档）。线上表现为「忽快忽慢但没报错」，排查要看 `TORCH_LOGS="recompiles"` 或 `counters["frames"]` 的 `total` 与 `ok` 是否分叉。
3. **改 config 后不 `reset()`，会撞上旧条目**。L0 挂在 `code` 对象上，同一个函数换个配置再调用，可能直接命中按旧配置编出的卡；`compile_id` 是 `0/N` 这种「code 对象内局部编号」，不是全局编译次数。做对照实验时要么换函数、要么先 `d.reset()`。
4. **调试 API 的几个Shape细节**：`root.fail_count` 是**方法**不是整数（本期亲踩，要写 `root.fail_count()`）；`_debug_get_cache_entry_list` 返回的是 LRU 顺序（最新在前），不是插入顺序；`verbose_code_parts` 里带源码路径和行号（`# ...` 之后），做确定性输出比对前必须先按 `#` 截断；`___check_type_id` 尾部的内存地址每次进程都变，必须归一化。

---

## 7. 一句话总结

**Dynamo 帧缓存不是「按函数存一份编译结果」，而是「按 `code` 对象存一串带 guard 条款的特化版本」；默认先赌静态、撞到 shape 或标量抖动就放松条款重编一次，guard 树负责用最便宜的检查把绝大多数调用拦在重编译之前。**

---

<details><summary>今日练习</summary>

**题目**：不修改模型代码，只改开关，让下面这个函数在 `n = 8, 12, 16, 20, 24, 32` 六个形状上**只编译一次**，并说明代价是什么。

```py
import torch
import torch._dynamo as d
from torch._dynamo.eval_frame import _debug_get_cache_entry_list

def h(x):
    return (x * 2.0).tanh().sum()

# 在这里设置开关
opt = torch.compile(h, backend="eager")
for n in [8, 12, 16, 20, 24, 32]:
    opt(torch.randn(n, n))
print("ENTRIES", len(_debug_get_cache_entry_list(h)))
```

<details><summary>参考答案</summary>

设置 `d.config.assume_static_by_default = False`（或者等价地调用 `torch.compile(h, dynamic=True, backend="eager")`）。此时第一次就分配符号维度，`check_tensor` 里的尺寸从一开始就是 `size=[None, None]`，`ENTRIES 1`，六个形状共用一张卡。

代价有三条：① 第一次编译不再享受全静态图的最简形状，图里要带符号维度和相应的形状计算；② 如果某些算子对特定静态尺寸有专用 kernel 或常量折叠，符号化后会失去这部分优化；③ 符号形状仍受 ShapeEnv 的符号约束守卫（例如维度下界），不是完全无 guard。

若改成了 `d.config.automatic_dynamic_shapes = False` 而不是关 `assume_static_by_default`，结果恰好相反：六个形状编六张卡（`ENTRIES 6`），这正是 3.5 的 `NO_AUTO_DYN` 档。

</details>
</details>
