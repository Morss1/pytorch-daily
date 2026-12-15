# PyTorch 每日一课 · 第 062 期

## FakeTensor 与 Meta Device：编译器的「零数据执行层」

- **日期**：2026-12-15
- **难度**：⭐⭐⭐⭐
- **前置知识**：张量的 shape/stride/device 三元组、`__torch_dispatch__`（第 039 期）、`torch.compile` 的基本流程（第 003 期）、自定义算子注册（第 061 期）
- **预计阅读时间**：约 18 分钟
- **关联**：第 061 期（自定义算子的 fake impl）· 第 059 期（绑定时点）· 第 003 期（Dynamo 图捕获）

---

## 一、这个领域解决什么问题

`torch.compile`、`torch.export`、functionalization 都有一个共同的前置需求：**在真正分配显存、真正跑 kernel 之前，先知道这张图里每一层输出的 shape、dtype、device**。

听起来简单，但卡在一个死循环上：

- 要知道中间张量的形状，就得把算子「跑」一遍；
- 可一旦真跑，就要分配内存、就要在目标设备上执行——而编译/导出阶段根本不该产生这些副作用。

更糟的是大模型场景：一个 70B 模型的权重骨架就要几百 GB。你只是想看一眼「第 20 层的输出是什么形状」，总不能先在 GPU 上把整个模型实例化出来。

**抽象执行层**就是为打断这个死循环而生的：造一种"只有元信息、没有数据"的张量，让它把整张图跑一遍。算子照常调用，shape/dtype/device 照常推导，唯独不碰真实数据、不分配真实存储。PyTorch 里这套机制的两个主角就是 **Meta device**（最朴素的空壳张量）和 **FakeTensor**（带目标设备标签的增强空壳）。

一句话定位：**它们是编译器的图纸——你在图纸上量尺寸、走管线，但不会真的往里浇水泥。**

---

## 二、核心思想：身份证 vs 实体

把张量想象成一个人：

- **真实张量** = 活人，有身份证（shape/dtype/device），也有血肉（data 指针指向的真实存储）；
- **Meta tensor** = 只有一张身份证，没有实体。它知道自己是 `(3,4)`、`float32`、住在 `meta` 这个"虚构地址"，但身体（data 指针）是空的；
- **FakeTensor** = 一张写着**真实目标地址**的身份证。它住在 `cpu`/`cuda:0` 这样的真实 device 上（这点比 meta 聪明），但同样没有实体——它就是专门给编译器在"目标设备的语境下"推演形状用的。

关键差别就在那句官方 docstring 里（本机 torch 2.14.0，逐字）：

> Meta tensors give you the ability to run PyTorch code without having to actually do computation through tensors allocated on a `meta` device. Because the device is `meta`, meta tensors do not model device propagation. **FakeTensor extends MetaTensors to also carry an additional `fake_device` which tracks devices that would have been used.**

翻成白话：meta tensor 的 device 就是 `meta`，它**无法模拟设备传播**（你没法用它推断"这个 op 的输出该落在 cuda:0 还是 cpu"）；FakeTensor 补上了一个 `fake_device` 字段，专门记住"如果真跑，这张量该在哪个设备上"。这就是它比 meta 多出来的全部东西，也是它能当编译底座的原因。

### 三个层级的对照

| 层级 | dtype/shape/stride | device | data 指针 | 谁在用 |
|---|---|---|---|---|
| 真实 Tensor | 有 | 真实 | 非 0 | 普通计算 |
| Meta Tensor | 有 | `meta` | 0（虚构） | 显存零占用的形状推演、大模型建骨架 |
| FakeTensor | 有 | 真实（`fake_device`） | 0 | compile / export / functionalization 的图捕获 |

---

## 三、在 PyTorch 中怎么用

### 3.1 Meta device：一个不占内存的空壳

`device="meta"` 造出来的张量有完整的元数据，但 `data_ptr()` 是 0。注意一个反直觉点：`untyped_storage().nbytes()` 返回的是**逻辑字节数**（和真实张量一样），它描述"如果实例化该占多少"，不代表真的占了。

```python
import torch
m = torch.empty(3, 4, device="meta")
print("shape:", tuple(m.shape), "stride:", m.stride())
print("dtype:", m.dtype, "device:", m.device)
print("data_ptr:", m.data_ptr(), "logical_nbytes:", m.untyped_storage().nbytes())
c = torch.empty(3, 4, device="cpu")
print("cpu_nbytes:", c.untyped_storage().nbytes(), "cpu_ptr_nonzero:", c.data_ptr() != 0)
```

```text
shape: (3, 4) stride: (4, 1)
dtype: torch.float32 device: meta
data_ptr: 0 logical_nbytes: 48
cpu_nbytes: 48 cpu_ptr_nonzero: True
```

看到没：`meta` 和 `cpu` 的 `nbytes()` 都是 48（$3\times4\times4$ 字节，逻辑账），但前者的 `data_ptr()` 是 0。逻辑大小和真实占用是两笔账——这是理解 meta 的第一道坎。

### 3.2 40 GB 的张量，一字节内存都不占

这是 meta device 最实用的性质。造一个一亿元素的 `float32` 张量（逻辑上 40 GB），在 meta 上瞬间完成：

```python
import torch
big = torch.empty(100000, 100000, device="meta")
print("numel:", big.numel())
print("logical_GB:", round(big.numel() * 4 / 1e9, 1), "data_ptr:", big.data_ptr())
```

```text
numel: 10000000000
logical_GB: 40.0 data_ptr: 0
```

$10^{10}$ 个元素、逻辑 40 GB、`data_ptr=0`。这就是大模型能在单卡上"先建骨架再填充"的物理基础（见 4.4）。

### 3.3 FakeTensor：带着真实 device 的空壳

`FakeTensorMode` 是一个上下文管理器，在它里面创建的张量都是 FakeTensor。关键看两点：`isinstance` 为真、device 是 `cpu` 而不是 `meta`——这正是 `fake_device` 在起作用。

```python
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
mode = FakeTensorMode()
with mode:
    fake = torch.empty(2, 3, device="cpu")
    out = fake + 1
print("is_fake:", isinstance(out, FakeTensor))
print("device:", out.device, "shape:", tuple(out.shape))
print("data_ptr:", out.data_ptr())
```

```text
is_fake: True
device: cpu shape: (2, 3)
data_ptr: 0
```

算子 `fake + 1` 照常执行、形状照常推导，但 `data_ptr` 仍是 0——没有任何真实内存被碰过。（顺带：从 PyTorch 2.5 起直接访问 FakeTensor 的 `data_ptr()` 会报警告，因为真实程序里这几乎总是 bug。）

---

## 四、围绕该领域展开

### 4.1 机制核心：`__torch_dispatch__` 拦截

FakeTensor 不是靠"重载加法"工作的，它走的是 PyTorch 的统一拦截点 `__torch_dispatch__`。每一次算子调用都会先落到 Mode 的这个方法上，Mode 只算元数据、不调真 kernel。我们继承 `FakeTensorMode` 数一下一次 `a+1` 再 `sum()` 到底触发了哪些 op：

```python
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
class CountingMode(FakeTensorMode):
    def __init__(self):
        super().__init__()
        self.seen = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen.append(func.__name__)
        return super().__torch_dispatch__(func, types, args, kwargs)

cm = CountingMode()
with cm:
    a = torch.empty(2, 3)
    b = a + 1
    d = b.sum()
print("ops:", cm.seen[:8])
print("total:", len(cm.seen))
```

```text
ops: ['empty.memory_format', 'add.Tensor', 'sum.default', 'sum.dim_IntList']
total: 4
```

四个 op 全被拦截：`empty`（建张量）、`add`（加法）、`sum`（归约，拆成 `sum.default` 和 `sum.dim_IntList` 两次查询）。**这正是第 039 期讲的 DispatchKey 机制的一个具体实例**——FakeTensor 就是注册在 dispatcher 上的一个模式（mode），它把整个算子流拦截下来做"影子执行"。理解了 dispatch，FakeTensor 就不再是魔法。

### 4.2 为什么 data-dependent 操作会打断图

这是 FakeTensor 最重要的边界：**输出形状依赖数据值的算子，在空壳上根本算不出形状**。看实验：

```python
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
for name, fn in [
    ("sum", lambda x: x.sum()),
    ("item", lambda x: x.item()),
    ("nonzero", lambda x: x.nonzero()),
    ("bool_index", lambda x: x[x > 0]),
]:
    with FakeTensorMode():
        x = torch.randn(4)
        try:
            fn(x)
            print(name, "OK")
        except Exception as e:
            print(name, "FAIL", type(e).__name__)
```

```text
sum OK
item FAIL RuntimeError
nonzero FAIL DynamicOutputShapeException
bool_index FAIL DynamicOutputShapeException
```

`sum` 的形状和数据无关（标量），所以 OK。`nonzero` 和布尔索引 `x[x>0]` 的输出大小取决于有多少元素满足条件——空壳里没有数据，无从得知，于是抛 `DynamicOutputShapeException`。`item()` 要把张量转成 Python 标量，同样需要真实值，抛 `RuntimeError`。

**这件事的直接后果**：`torch.compile` 遇到 `if x.sum() > 0:` 这类以张量值为条件的代码就会 graph break——因为编译器在假执行阶段无法决定走哪个分支。这不是编译器偷懒，是抽象执行层的物理边界。写模型时把 data-dependent 控制流隔离在图外（或用 `torch.compile(dynamic=...)` 的路径），根源就在这里。

### 4.3 三个下游共用同一块底座

这是"领域"视角的关键——FakeTensor 不是孤立技巧，是三个大特性的共同地基。我们在源码里能直接看到证据（本机 torch 2.14.0，**文档/源码里看到的**）：

- `torch/_dynamo/output_graph.py:791` —— Dynamo 图捕获时 `FakeTensorMode(...)` 建假模式；
- `torch/_export/non_strict_utils.py:29` —— export 直接 `from torch._subclasses.fake_tensor import FakeTensorMode`；
- functionalization（把原地操作改成函数式）同样架在 fake 张量之上。

这也解释了第 061 期那个实验结果：自定义算子如果只注册了真实 kernel、没注册 `register_fake`，`torch.compile` 会在图捕获阶段报 `RuntimeError when making fake tensor call`——因为编译器正拿 FakeTensor 跑图，轮到你的算子时找不到"空壳版本"。补上 fake impl 才能进图。我们复现一下（承接第 061 期）：

```python
import torch
import torch._dynamo as dynamo
@torch.library.custom_op("demo::scaleArt", mutates_args=())
def scale_art(x: torch.Tensor, k: float) -> torch.Tensor:
    return x * k
def f(x):
    return scale_art(x, 2.0)
x = torch.randn(4)
try:
    dynamo.explain(f)(x)
    tag = "no exception"
except Exception as e:
    tag = str(e)
print("no_fake_msg:", tag[:40])
@torch.library.register_fake("demo::scaleArt")
def scale_art_fake(x, k):
    return torch.empty_like(x)
expl = dynamo.explain(f)(x)
print("with_fake graphs:", expl.graph_count, "breaks:", expl.graph_break_count)
print("compiled_correct:", torch.allclose(torch.compile(f)(x), f(x)))
```

```text
no_fake_msg: RuntimeError when making fake tensor cal
with_fake graphs: 1 breaks: 0
compiled_correct: True
```

三段输出连起来就是完整因果链：缺 fake → 假执行时报错；补 fake（`empty_like` 只描述输出形状、不碰数据）→ 图捕获成功（1 个图、0 break）、compile 结果正确。**第 061 期讲的是"怎么注册 fake"，本期讲的是"为什么非注册不可"**——答案就在这个零数据执行层里。

### 4.4 实战：用 meta 建大模型骨架，再填充

大模型训练里一个标准套路：`with torch.device("meta")` 下建出整个模型——此刻权重都在 meta 上、不占显存；然后 `to_empty(device="cuda")` 分配真实存储（内容未初始化），再用初始化函数或 checkpoint 填充。这样避免了"建模型时就地分配一份、再加载权重又分配一份"的峰值翻倍。

```python
import torch
with torch.device("meta"):
    model = torch.nn.Linear(1000, 1000)
print("device:", model.weight.device, "numel:", model.weight.numel(), "ptr:", model.weight.data_ptr())
model.to_empty(device="cpu")
print("after device:", model.weight.device, "ptr_nonzero:", model.weight.data_ptr() != 0)
```

```text
device: meta numel: 1000000 ptr: 0
after device: cpu ptr_nonzero: True
```

建骨架时 `weight` 在 meta、`data_ptr=0`（一百万个元素不占内存）；`to_empty("cpu")` 之后落到 cpu、`data_ptr` 非 0（真实存储到位，但值未定义，必须随后初始化）。注意 `to_empty` **不复制旧数据**——旧数据本来就不存在。

### 4.5 一张心智图

```
                     抽象执行层（零数据）
                  ┌──────────────────────┐
                  │  Meta Tensor       device=meta，无 fake_device
                  │  FakeTensor        device=真实，fake_device 记录目标
                  └──────────┬───────────┘
                             │  __torch_dispatch__ 拦截，只推元数据
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
  torch.compile        torch.export        functionalization
  (Dynamo 假执行)      (non_strict_utils)   (原地→函数式)
        │
        └─ 边界：data-dependent op → DynamicOutputShapeException → graph break
```

---

## 五、什么时候该用 / 不该用

**该用 meta / FakeTensor：**
- 编译、导出、图分析：需要在不执行的前提下拿到完整计算图；
- 大模型初始化：`device("meta")` 建骨架 + `to_empty` 填充，规避峰值显存翻倍；
- 给自定义算子写 `register_fake`：让算子能被 compile/export 看见（第 061 期）；
- 只想验证一段模型的 shape 流转，不想真的开算。

**不该用：**
- 任何需要真实数值的场合：训练、推理、`loss.item()`、打印中间结果——空壳里没数据；
- 含 data-dependent 控制流的函数：会被 `DynamicOutputShapeException` 打断；
- 直接当普通张量传给第三方库：很多库会读 `data_ptr()` 或 `.item()`，在 FakeTensor 上会报错。
- 想测速度：空壳不跑 kernel，计时毫无意义（这是"影子执行"，不是真执行）。

---

## 六、常见坑

1. **混淆 `nbytes()` 与真实占用**。meta 张量的 `untyped_storage().nbytes()` 返回逻辑字节数（40 GB 那例返回 40000000000），但 `data_ptr=0`、一字节没占。判断"是否真占内存"要看 `data_ptr()`，不是 `nbytes()`。

2. **以为 FakeTensor 的 device 是 `meta`**。不是。FakeTensor 的 `.device` 是它伪装的目标设备（`cpu`/`cuda:0`），`meta` 只是它内部 empty 数据的来源。这正是它比 meta tensor 强的地方——能模拟设备传播。官方 docstring 说得很清楚。

3. **直接访问 FakeTensor 的 `data_ptr()` / `.item()`**。前者 2.5 起报警告（真实程序里几乎总是 bug），后者直接 `RuntimeError`。真需要包装时，把它塞进 opaque custom op，或用 `isinstance(x, FakeTensor)` 守卫（**源码文档里看到的**警告原文）。

4. **给自定义算子写 `register_fake` 时"偷懒"返回形状不对的张量**。fake impl 只描述输出属性（shape/dtype/device），不碰数据；但如果它和真实 kernel 的输出形状对不上，编译期推演就会以错误形状向下传，导致后续 op 在假执行时炸掉。契约必须和真实 kernel 一致——这和第 061 期 `mutates_args` 必须准确是同一类"契约"问题。

---

## 七、一句话总结

**FakeTensor / Meta device 是 PyTorch 的"零数据图纸"——让编译器在真实分配与执行之前，先用只有元数据、没有数据的空壳把整张图影子执行一遍，从而拿到每一层的 shape/dtype/device；它是 compile、export、functionalization 三者共用的底座，代价是碰不得任何依赖真实数据的操作。**

---

## 八、今日练习

<details>
<summary>今日练习（点击展开参考答案）</summary>

**题目**：你在 `torch.compile` 一个模型时遇到 graph break，日志指向 `aten.nonzero.default`。请回答：

1. 为什么 `nonzero` 会在图捕获阶段失败，而 `sum` 不会？
2. 如果你确实需要在模型里用到"取出非零元素"，有什么办法绕开这个限制？（提示：从抽象执行层的边界出发想）

**参考答案**：

1. 图捕获时编译器用 FakeTensor 做影子执行。`sum` 的输出是标量，形状与数据无关，空壳就能推出来；`nonzero` 的输出形状 = 满足条件的元素个数，取决于真实数据值，而空壳里没有数据 → 抛 `DynamicOutputShapeException`（本期 B5 块实测），触发 graph break。

2. 核心思路是"别让输出形状依赖数据"：
   - 用固定形状的替代：先算一个布尔 mask，用 `torch.where(mask, x, 0)` 保持形状不变，下游自己处理被 mask 掉的位置；
   - 如果非零元素个数有上界 $k$，可以用 top-k 之类输出形状固定的算子替代；
   - 把 `nonzero` 这段隔离成图外逻辑（`torch.compile` 只编译其余部分，用 `torch._dynamo.disable` 装饰这段函数）——代价是这段退回 eager，但图的其余部分仍能编译。
   本质上都是把"动态形状"重新变成"静态形状"，让它能被零数据执行层推演。

</details>
