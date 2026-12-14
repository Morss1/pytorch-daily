# PyTorch 每日一课 · 第 061 期

## torch.library 自定义算子：一个算子如何成为框架里的「一等公民」

**日期**：2026-12-14　**难度**：⭐⭐⭐⭐　**预计阅读时间**：21 分钟

**前置知识**：第 039 期（ATen 与 Dispatch 机制）、第 059 期（多态入口的四个绑定时点）；知道 `torch.add` 背后不是一段 Python 就够了

**关联**：第 059 期讲「一个算子入口在编译/链接/加载/运行四个时点各自绑定到什么」，停在**怎么用现成算子**；本期换到创造者的视角——当你自己造一个算子时，怎么把它接进同一套 dispatcher，让它像 `torch.add` 一样支持 autograd、`torch.compile`、fake tensor。第 039 期的 DispatchKey 是这里的底层地图。

> **证据边界先行**：本期的 schema 文本、Dynamo 行为、梯度、functionalize 结果全部在本机 torch 2.14.0（CPU）**真跑**得到，代码块可直接复制复现。API 语义（`mutates_args`、`register_fake`、alias annotation）用本机 docstring 与上游文档交叉核实，文中明确标注「文档所述」与「本机实测」。

---

## 一、这个领域解决什么问题

PyTorch 内置了上千个算子，`torch.add`、`torch.matmul` 每一个都是「一等公民」：它们能被 autograd 自动求导、能被 `torch.compile` capture 成图、能在不同设备上有不同实现、能被 profiler 按名字统计。

现在假设你要做一件内置算子做不到的事：接入一个第三方库的 kernel、实现一个新的激活函数、或者把一段 Python 逻辑「封死」不让编译器看进去。你会写个普通 Python 函数：

```python
def my_op(x):
    return some_cpp_library(x)  # 一段自定义逻辑
```

它能跑，但它是**二等公民**——autograd 看不见它（没有反向）、`torch.compile` 要么把它拆开 trace、要么直接 graph break、FX 图里留不下它的名字。你想让它「像内置算子一样」被整个框架认识，就缺一个东西：

> **一个把普通函数登记进 PyTorch 核心算子库的正式入口。这就是 `torch.library`。**

它解决的核心问题是**边界**：让框架把你的函数当成一个不可再分的原子（opaque operator），同时告诉框架这个原子的「契约」——它吃什么、吐什么、会不会改输入、各个设备上怎么执行、反向怎么算、没数据时怎么推断形状。框架拿到契约，就能把这个算子纳入它所有的通用机制里。

一句话记：**`torch.library` 不是让你「写一个算子」，是让你「注册一个契约」。**

---

## 二、核心思想：一张身份证 + 一张分发表

把内置算子想成一个公民，它有两样东西：

**第一样，身份证（schema）。** 这是算子的名字和签名，长这样：

$$\texttt{aten::add(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor}$$

schema 不只是「参数列表」，它编码了**别名契约（alias annotation）**：哪个输入会被原地修改、哪个输出和哪个输入共享内存。这是框架做 functionalization、内存规划、梯度正确性的依据。

**第二样，分发表（dispatch table）。** 同一个 `aten::add`，在 CPU 上走 CPU kernel，在 CUDA 上走 CUDA kernel，在 Autograd key 下走「包装了反向节点」的版本，在 FakeTensor key 下走「只算形状不算数据」的版本。调用 `torch.add` 时，dispatcher 根据当前输入的 DispatchKey 集合，查表决定落到哪一行。这就是第 039 期讲的 Dispatch 机制。

`torch.library` 做的事，就是让你为**你自己的算子**填全这两样东西：

1. 用类型注解声明 schema（身份证）；
2. 用 `register_kernel("cpu", ...)` 填各设备的真实实现；
3. 用 `register_fake(...)` 填「没有数据时怎么推断输出形状」；
4. 用 `register_autograd(...)` 填反向公式。

类比：**你开了一家新店（算子），先去工商局登记营业执照（schema），再在各个商圈挂上分店（各设备 kernel），然后给导航系统报备营业时间（fake kernel，让 compile 能规划路线），最后配好售后（autograd）。** 缺了哪一步，框架这个「城市管理系统」就认不全你的店。

关键认知：**普通 Python 函数只有一个实现；注册算子则是一组实现的集合，由 dispatcher 按 key 选择。** 这是领域和「函数」的根本区别。

---

## 三、在 PyTorch 中怎么用

### 3.1 三步造一个最小算子

用 `custom_op` 装饰器 + `register_kernel` 是最推荐的现代写法。注意类型注解是**必需**的——框架靠它推断 schema。

```python
import torch
import torch.library as L

@L.custom_op("mylib::add_relu", mutates_args=())
def add_relu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x + y).relu()          # 默认实现（Python 逻辑）

@add_relu.register_kernel("cpu")    # 为 CPU 注册专用实现
def _(x, y):
    return (x + y).relu()

print("schema  :", torch.ops.mylib.add_relu.default._schema)
print("overload:", torch.ops.mylib.add_relu.overloads())
x = torch.tensor([-1.0, 2.0]); y = torch.tensor([3.0, -4.0])
print("result  :", add_relu(x, y).tolist())
```

```text
schema  : mylib::add_relu(Tensor x, Tensor y) -> Tensor
overload: ['default']
result  : [2.0, 0.0]
```

注册后，算子挂在 `torch.ops.<namespace>::<name>` 下。`torch.ops.mylib.add_relu` 是一个 opener，`.default` 是它的默认 overload——这个 `torch.ops` 命名空间正是第 059 期说的「多态入口」：编译期你写下的这个指针，运行期才决定落到哪张表。

### 3.2 fake kernel：让算子能进计算图

这是最容易被忽略、也最关键的一步。如果你把上面的算子拿去 `torch.compile`，Dynamo 会直接报错——因为它用不带数据的 FakeTensor 跑一遍图来推断形状，而这个算子没告诉它「输出形状怎么算」。

```python
import torch, torch.library as L, torch._dynamo as dynamo

@L.custom_op("demo::nofake", mutates_args=())
def nofake(x: torch.Tensor) -> torch.Tensor:
    return x * 2
@nofake.register_kernel("cpu")
def _(x):
    return x * 2

try:
    dynamo.explain(lambda t: nofake(t) + 1)(torch.ones(3))
    print("compile: 通过")
except Exception as e:
    print("compile: 失败")
    print("报错提到 fake impl:", "fake impl" in str(e))
```

```text
compile: 失败
报错提到 fake impl: True
```

补上 `register_fake` 就好了。按文档所述，fake impl（也叫 meta kernel / abstract impl）只描述「输入属性确定的张量进来，输出张量属性是什么」，不碰真实数据——通常返回 `torch.empty_like` 或 `new_empty`。

```python
import torch, torch.library as L, torch._dynamo as dynamo

@L.custom_op("demo::withfake", mutates_args=())
def withfake(x: torch.Tensor) -> torch.Tensor:
    return x * 2
@withfake.register_kernel("cpu")
def _(x):
    return x * 2
@withfake.register_fake            # 只声明形状契约，不读数据
def _(x):
    torch._check(x.dim() == 1)
    return torch.empty_like(x)

expl = dynamo.explain(lambda t: withfake(t) + 1)(torch.ones(3))
print("graph 数:", expl.graph_count, "break 数:", expl.graph_break_count)
compiled = torch.compile(lambda t: withfake(t) + 1, backend="eager")
print("编译结果:", compiled(torch.tensor([1.0, 2.0])).tolist())
```

```text
graph 数: 1 break 数: 0
编译结果: [3.0, 5.0]
```

### 3.3 反向公式：register_autograd

想让算子支持训练，用 `register_autograd`。当前版本（本机 2.14）的 `setup_context` 签名是 `(ctx, inputs, output)`——注意不是老教程里的 `(ctx, *args)`，这是个高频坑。

```python
import torch, torch.library as L

@L.custom_op("demo::square", mutates_args=())
def square(x: torch.Tensor) -> torch.Tensor:
    return x * x
@square.register_kernel("cpu")
def _(x):
    return x * x
@square.register_fake
def _(x):
    return torch.empty_like(x)

def _square_backward(ctx, grad_output):
    (x,) = ctx.saved_tensors
    return 2 * x * grad_output          # 返回个数 = 需要梯度的输入个数

def _square_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])

square.register_autograd(_square_backward, setup_context=_square_setup)

x = torch.tensor([2.0, 3.0], requires_grad=True)
square(x).sum().backward()
print("grad     :", x.grad.tolist())
print("gradcheck:", torch.autograd.gradcheck(
    lambda t: square(t), torch.tensor([2.0, 3.0], dtype=torch.double, requires_grad=True)))
```

```text
grad     : [4.0, 6.0]
gradcheck: True
```

---

## 四、围绕该领域展开

### 4.1 schema 语言：身份证上到底写了什么

`mutates_args` 不只是个声明，它**直接改写生成的 schema**。本机实测三种声明：

```python
import torch, torch.library as L

for ns, mut in [("p0", ()), ("p1", ("x",)), ("p2", ("x", "y"))]:
    @L.custom_op(f"{ns}::f", mutates_args=mut)
    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x + y
    @f.register_kernel("cpu")
    def _(x, y):
        return x + y
    ns_obj = getattr(torch.ops, ns)
    print(f"mutates_args={str(mut):14} -> {ns_obj.f.default._schema}")
```

```text
mutates_args=()                -> p0::f(Tensor x, Tensor y) -> Tensor
mutates_args=('x',)            -> p1::f(Tensor(a0!) x, Tensor y) -> Tensor
mutates_args=('x', 'y')        -> p2::f(Tensor(a0!) x, Tensor(a1!) y) -> Tensor
```

看到 `Tensor(a0!)` 里的 `a0!` 了吗？这是 alias annotation：`a0` 是一个别名集合的编号，感叹号 `!` 表示**这个参数会被原地修改**。docstring 明确警告：

> `mutates_args`: "This MUST be accurate, otherwise, the behavior is undefined."

「行为未定义」不是吓唬人。第 059 期说过 functionalization 这类 transform 依赖这套契约工作。本机实测两种声明的对照——注意它们的失败方式完全不同：

```python
import torch, torch.library as L
from torch.func import functionalize

# 情形 A：撒谎——声明不修改，kernel 里却偷偷 add_
@L.custom_op("demo::liar", mutates_args=())
def liar(x: torch.Tensor) -> torch.Tensor:
    return x.clone()
@liar.register_kernel("cpu")
def _(x):
    x.add_(1.0)                    # 实际修改了 x
    return x.clone()
a = torch.ones(3)
_, a2 = functionalize(lambda t: (liar(t), t))(a)
print("撒谎 -> 原张量:", a.tolist(), "返回:", a2.tolist())

# 情形 B：诚实——声明修改 x
@L.custom_op("demo::honest", mutates_args=("x",))
def honest(x: torch.Tensor) -> torch.Tensor:
    return x.clone()
@honest.register_kernel("cpu")
def _(x):
    x.add_(1.0)
    return x.clone()
try:
    functionalize(lambda t: honest(t))(torch.ones(3))
    print("诚实 -> 通过")
except RuntimeError as e:
    print("诚实 -> 被拒绝:", "alias annotations" in str(e))
```

```text
撒谎 -> 原张量: [2.0, 2.0, 2.0] 返回: [2.0, 2.0, 2.0]
诚实 -> 被拒绝: True
```

两个结果都值得盯住。**撒谎的情形**（A）：functionalize 信了「不修改」的声明，于是没对输入做写时复制，`add_` 直接污染了原张量——`a` 从全 1 变成全 2，而且不报任何错，这是最危险的静默错误。**诚实的情形**（B）：schema 里带上了 `Tensor(a0!)` 别名注解，functionalization 看到后**主动拒绝**了这个算子，抛出「found a custom operator whose output has alias annotations」的 RuntimeError——因为当前实现只 functionalize 输出无别名注解的算子。

结论不是「声明对了就一定能用」，而是：**契约准确，transform 至少有机会要么正确处理、要么明确报错；契约错了，框架无法察觉，只能静默产生错误结果。** 这就是 docstring 那句 "behavior is undefined" 的真实含义。

### 4.2 老式 API：`Library.define` 与手写 alias

`custom_op` 是较新的高层封装。更底层的是 `torch.library.Library.define`，直接用 schema 字符串定义，可以手写任意 alias annotation：

```python
import torch, torch.library as L

lib = L.Library("probe2", "FRAGMENT")
lib.define("inplace_add(Tensor(a!) x, Tensor y) -> Tensor(a!)")
def _cpu_inplace(x, y):
    x.add_(y)
    return x
lib.impl("inplace_add", _cpu_inplace, "CPU")
print("schema  :", torch.ops.probe2.inplace_add.default._schema)
b = torch.ones(3)
out = torch.ops.probe2.inplace_add(b, torch.tensor([1.0, 2.0, 3.0]))
print("b       :", b.tolist())
print("out is b:", out.data_ptr() == b.data_ptr())
```

```text
schema  : probe2::inplace_add(Tensor(a!) x, Tensor y) -> Tensor(a!)
b       : [2.0, 3.0, 4.0]
out is b: True
```

`Tensor(a!) x -> Tensor(a!)` 的写法声明了「输出和输入 x 是同一块内存」，`out is b` 为 True 印证了这一点。这正好对应 `torch.Tag.inplace` 那类内置算子的契约。两套 API 的关系：**`custom_op` 从 Python 类型注解推断 schema（推荐，安全），`Library.define` 让你手写 schema（灵活，但要自己对契约负责）。**

### 4.3 三代 API 与它们对应的层次

把 `torch.library` 里的几套入口按抽象层次排一下，你会看到一条清晰的演进线：

| 入口 | 层次 | 适合场景 |
|---|---|---|
| `Library.define` + `impl` | 最底层，手写 schema 字符串 | 需要精确控制 alias、复刻 C++ `TORCH_LIBRARY` 写法 |
| `custom_op` + `register_kernel` | 高层，类型注解推断 schema | 包装第三方库、封死 Python 逻辑、日常首选 |
| `triton_op`（2.14 已有） | 面向 Triton kernel 的专用封装 | 直接注册 Triton 实现 |

无论哪一代，最终都落到同一张 dispatch table 上。这呼应第 059 期的主题：**入口形态在变，绑定机制不变**——编译期你写下的 `torch.ops.foo.default`，运行期由 dispatcher 按 DispatchKey 决定去向。

### 4.4 它和 PrivateUse1 后端接入的关系

话题池里另有一条「自定义算子与 PrivateUse1 后端：把新硬件接进 PyTorch」。那是**硬件侧**的完整路径（DispatchKey::PrivateUse1、backend 注册、设备 guard）。本期是**框架侧的注册规范**：无论你最终把 kernel 挂在 CPU、CUDA 还是 PrivateUse1 上，schema 契约、fake kernel、autograd 注册这套逻辑是一样的。换句话说——

> **本期讲「怎么把一个算子描述清楚」，硬件接入讲「把这个算子送到一块新硬件上执行」。前者是后者的前置语言。**

`custom_op` 支持 `device_types` 参数（`"cpu"` / `"cuda"` 等），`register_kernel` 可以为每个设备类型注册不同实现。新硬件适配时，你会发现这里的每一列都要填满。

---

## 五、什么时候该用 / 不该用

**该用 `torch.library`：**
- 包装第三方/C++ kernel，想让它支持 autograd 和 compile；
- 一段逻辑你**不想**被 Dynamo 拆开看（用 custom_op 封成原子，图里只留一个节点）；
- 需要 fake kernel 来支撑形状推断、FakeTensor、export；
- 造新硬件后端，需要标准化算子注册流程。

**不该用 / 有更轻的选择：**
- 纯 Python、不需要进图也不需要求导的函数——普通函数就够，注册是额外成本；
- 只是想 trace PyTorch 内部某个算子——用 hook（第 015 期），不要造新算子；
- 想改现有算子的行为——用 dispatch 拦截或 patch，而不是重新注册同名算子。

记住一个判据：**当你需要框架「认识」这个算子（求导、编译、export、profiler 统计），才值得注册。**

---

## 六、常见坑

1. **`mutates_args` 撒谎，行为未定义。** 声明 `()` 却原地改输入，functionalize/vmap 会静默给错结果（4.1 节实测）。宁可写 `"unknown"` 让它保守假设所有输入都被改，也别错报。

2. **`register_fake` 忘了写，`torch.compile` 直接挂。** 报错信息里出现 "no fake impl registered" 就是它。fake kernel 只算形状属性，别在里面读数据、别依赖具体数值。

3. **`setup_context` 签名用老教程的写法。** 本机 2.14 要求 `(ctx, inputs, output)`；用 `(ctx, *args)` 会报 `unexpected keyword argument 'inputs'`。版本差异大，以本机 docstring / 报错为准。

4. **backward 返回个数不对。** 必须「每个需要梯度的输入返回一个梯度」，多一个少一个都报错（实测 `expected 1, got 2`）。不需要梯度的输入返回 `None`。

5. **命名空间撞车。** 用项目名做 namespace（如 `"myproj::op"`），别用通用名——`torch.ops` 是全局命名空间，重名会静默覆盖。

---

## 七、一句话总结

**`torch.library` 把「一个函数」升级成「一个有契约的算子」——schema 定义身份与别名，dispatcher 按 key 分派实现，fake kernel 让它进图，autograd 让它能训练；这是把自定义逻辑接入 PyTorch 全部通用机制的唯一正门。**

---

<details>
<summary>今日练习</summary>

**题目**：造一个算子 `scale_add(x, y, alpha)`，计算 `x + alpha * y`（alpha 是 float 标量）。要求：
（1）用 `custom_op` 注册，正确声明 `mutates_args`；
（2）为 CPU 注册 kernel；
（3）注册 fake kernel 让它能 `torch.compile`（graph break 数为 0）；
（4）注册 autograd：`∂out/∂x = 1`，`∂out/∂y = alpha`（alpha 不需要梯度，返回 `None`）。

**参考答案**：

```python
import torch, torch.library as L, torch._dynamo as dynamo

@L.custom_op("hw::scale_add", mutates_args=())
def scale_add(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    return x + alpha * y
@scale_add.register_kernel("cpu")
def _(x, y, alpha):
    return x + alpha * y
@scale_add.register_fake
def _(x, y, alpha):
    torch._check(x.shape == y.shape)
    return torch.empty_like(x)

def _bwd(ctx, grad_out):
    alpha = ctx.alpha
    return grad_out, alpha * grad_out, None   # alpha 不需要梯度
def _setup(ctx, inputs, output):
    ctx.alpha = inputs[2]
scale_add.register_autograd(_bwd, setup_context=_setup)

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = torch.tensor([3.0, 4.0], requires_grad=True)
out = scale_add(x, y, 2.0).sum(); out.backward()
print("out:", out.item(), "gx:", x.grad.tolist(), "gy:", y.grad.tolist())

expl = dynamo.explain(lambda a, b: scale_add(a, b, 2.0))(torch.ones(3), torch.ones(3))
print("break 数:", expl.graph_break_count)
```

```text
out: 17.0 gx: [1.0, 1.0] gy: [2.0, 2.0]
break 数: 0
```

**要点**：`mutates_args=()` 因为三个输入都没被改；scale_add 的反向对 x 是 1、对 y 是 alpha、对标量 alpha 返回 `None`；fake kernel 里用 `torch._check` 断言形状一致，只返回 `empty_like`。

</details>
