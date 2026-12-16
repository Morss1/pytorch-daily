# PyTorch 每日一课 · 第 063 期

## torch.export 与 AOT Inductor：从动态 Python 程序到可部署产物

- **日期**：2026-12-16
- **难度**：⭐⭐⭐⭐
- **前置知识**：`torch.compile` 的基本使用（第 003 期）、计算图的概念、FakeTensor / Meta device（第 062 期）
- **预计阅读时间**：18 分钟
- **关联**：第 061 期（custom op 的 fake 契约）· 第 062 期（FakeTensor 零数据执行层）· 第 003 期（Dynamo + Inductor 的 JIT 路线）——本期讲的是同一套编译栈的**另一条出口：AOT**

---

## 一、这个领域解决什么问题

先讲一个所有人都会遇到的场景。

你用 PyTorch 写了一个模型，`python infer.py` 跑得好好的。现在要把它交给 C++ 服务、塞进移动端、或者部署到一台**没有 Python 解释器**的机器上。会发生什么？

你会发现：`nn.Module.forward` 是一段 Python 代码。`if`、`for`、属性查找、动态类型——这些都活在 Python 解释器里。C++ 进程没有解释器，它不认识 `.py` 文件。

于是就有了两条路：

1. **把 Python 一起打包进去**（TorchScript 时代的思路，现在逐渐淡出）；
2. **把模型"冻结"成一张图 + 一组权重**，再把这个图编译成一段独立的机器码，让 C++ 直接加载运行。

`torch.export` + `AOT Inductor` 走的是第二条路。它要回答两个问题：

- **export**：怎么把一段动态的、带 Python 控制流的程序，**可靠地**变成一张静态的、只含张量算子的图？在这个过程中，模型的"假设"（比如 batch size 等于 2）会被显式记录下来。
- **AOT Inductor**：怎么把这张图**提前（Ahead-Of-Time）**编译成一个 `.so`，让一个不带 Python 的 C++ 进程 `dlopen` 它就能跑？

一句话概括动机：**`torch.compile` 是"运行时编译、当场执行"，`export` + `AOT Inductor` 是"编译时编译、产出可交付的二进制"。** 前者优化的是"这一次跑得快"，后者优化的是"把模型交出去之后能独立跑"。

> 术语对齐：`AOT` = Ahead-Of-Time（提前编译），对立面是 `JIT` = Just-In-Time（运行时编译）。`Inductor` 是 PyTorch 2.x 的编译器后端，第 003 期已经讲过它在 JIT 路线里的角色；本期看它在 AOT 路线里的角色。

---

## 二、核心思想：三层抽象

理解这个领域，抓住三层递进的抽象就够了。

### 第 1 层：图捕获 —— 用"影子执行"把 Python 程序拍成一张图

`torch.export` 不会真的跑你的模型。它用一个**只有元数据、没有数据**的张量（FakeTensor，见第 062 期）把整个 `forward` 走一遍，记录每一步调用了什么算子、shape 怎么变。

这就像建筑设计师先用**没有实体的图纸**走一遍施工流程，确认每一步的尺寸对得上，再真正动工。图捕获完成后，你得到的东西里**没有 Python 控制流**——它已经被"特化"成了针对这次输入的固定执行序列。

### 第 2 层：守卫（Guard）—— 把"假设"显式化

图捕获时，`batch=2` 这个信息会被写进图里。export 会把这个假设变成一条**守卫**：`x.size()[0] == 2`。下次你喂 batch=3 的输入，图会**直接拒绝执行**。

这一点和 `torch.compile` 截然不同：compile 发现 shape 变了会**自动重新编译**一张新图；export 是"我把这张图交给 C++ 了，C++ 可不会给你重编译"，所以它必须在导出时就把 shape 约束写清楚。

如果你希望图接受任意 batch，就必须在 export 时**声明**这一点——用 `Dim("batch", min=1, max=16)` 告诉编译器"这一维是符号，允许在 1~16 之间变化"。编译器会把约束从"等于 2"放宽到"在 1~16 之间"，图里会出现符号整数（SymInt）。

### 第 3 层：参数提升 —— 让权重成为图的输入

一个 `nn.Linear` 的权重藏在 `self.l.weight` 里，这是 Python 对象的属性。图里不能保留"去某个 Python 对象上取属性"这种操作。所以 export 会做**参数提升（parameter lifting）**：把每个权重从模型属性里"拔出来"，变成图的一个 `placeholder` 输入，和真正的输入 `x` 平级。权重本身则单独存进 `state_dict`。

结果就是：图变成纯粹的"输入张量 + 权重张量 → 输出张量"，没有任何 Python 对象的影子。这样的图才能被序列化、被 C++ 加载。

**三层的因果链**：图捕获让程序脱离 Python → 守卫让脱离后的假设可检查 → 参数提升让权重脱离对象。三步走完，你手上就有了一个**自包含的、可交付的图产物**。

---

## 三、在 PyTorch 中怎么用

### 3.1 最基本的一次 export

先做一个最小的模型，看 export 之后图长什么样。

```python
import torch
import torch.export as E

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)

    def forward(self, x):
        return torch.relu(self.l(x))

m = M().eval()
ep = E.export(m, (torch.randn(2, 4),))   # example inputs 决定特化

print("graph 节点:", [(n.op, n.name) for n in ep.graph.nodes])
print("输入规格:", [(str(i.kind).split('.')[-1], i.arg.name, i.target)
                for i in ep.graph_signature.input_specs])
print("state_dict keys:", list(ep.state_dict.keys()))
print("range_constraints:", ep.range_constraints)
```

```text
graph 节点: [('placeholder', 'p_l_weight'), ('placeholder', 'p_l_bias'), ('placeholder', 'x'), ('call_function', 'linear'), ('call_function', 'relu'), ('output', 'output')]
输入规格: [('PARAMETER', 'p_l_weight', 'l.weight'), ('PARAMETER', 'p_l_bias', 'l.bias'), ('USER_INPUT', 'x', None)]
state_dict keys: ['l.weight', 'l.bias']
range_constraints: {}
```

读这张表，三层抽象全在里面了：

- `p_l_weight`、`p_l_bias` 是**被提升的参数**（`PARAMETER`），`target` 字段记录了它们原本是 `l.weight`、`l.bias`；
- `x` 是唯一的用户输入（`USER_INPUT`）；
- `linear`、`relu` 是 `call_function` 节点——纯 ATen 算子，没有 Python 对象；
- `range_constraints` 为空，是因为我们这次没声明任何动态维度，所有 shape 都被写死了。

### 3.2 静态图会拒绝新 shape

上面那张图是按 batch=2 特化的。喂一个 batch=3 的输入看看。

```python
import torch
import torch.export as E

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

ep = E.export(M().eval(), (torch.randn(2, 4),))
try:
    ep.module()(torch.randn(3, 4))
    print("静态图喂 batch=3: 意外通过")
except Exception as e:
    print("静态图喂 batch=3:", type(e).__name__, str(e).strip().splitlines()[0])
```

```text
静态图喂 batch=3: AssertionError Guard failed: x.size()[0] == 2
```

`Guard failed: x.size()[0] == 2` ——这就是第 2 层抽象里说的守卫，白纸黑字写进了产物。这是 export 和 compile 最重要的行为差异：**compile 遇到新 shape 会静默重编译，export 会明确拒绝**。对部署来说，拒绝比静默更安全——你不会希望 C++ 服务在半夜因为一个异常 shape 悄悄跑出错误结果。

### 3.3 用 Dim 声明动态维度

要让图接受一段 shape 范围，就显式声明符号维度。

```python
import torch
import torch.export as E
from torch.export import Dim

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

batch = Dim("batch", min=1, max=16)
ep = E.export(M().eval(), (torch.randn(2, 4),),
              dynamic_shapes={"x": {0: batch}})
print("range_constraints:", {str(k): (str(v.lower), str(v.upper))
                            for k, v in ep.range_constraints.items()})
for bs in (3, 7):
    out = ep.module()(torch.randn(bs, 4))
    print(f"动态图 batch={bs}:", tuple(out.shape))
```

```text
range_constraints: {'s77': ('1', '16')}
动态图 batch=3: (3, 4)
动态图 batch=7: (7, 4)
```

守卫从"等于 2"放宽成了 `VR[1, 16]`（ValueRanges，下界 1、上界 16）。图里的 `s77` 就是符号尺寸的代号（每次 export 编号可能不同，它是内部符号名）。这张图对 batch=3、7 都能跑——因为 `Dim` 把第 0 维声明成了符号，编译器在需要重新计算尺寸的地方插入了符号算术，而不是写死常数。

> **注意**：`min`/`max` 是**给编译器的承诺**，不是运行时检查。喂 batch=32（超出 max=16）属于"违反契约"，行为未定义——不要指望它报错，也不要指望它对。

### 3.4 AOT Inductor：真正产出可部署的 `.so`

这是本期的重头戏。把 export 得到的图交给 `aoti_compile_and_package`，它会调用 Inductor 后端，把图编译成一个 `.pt2` 产物——里面是一个货真价实的 C++ `.so`。然后用 `aoti_load_package` 加载它，验证输出和 eager 一致。

```python
import torch, os, tempfile, zipfile
import torch.export as E

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

torch.manual_seed(0)
m = M().eval()
x = torch.randn(2, 4)
ref = m(x)                                   # eager 参考输出
ep = E.export(m, (x,))
pkg = os.path.join(tempfile.mkdtemp(prefix="aoti_"), "model.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)

with zipfile.ZipFile(pkg) as z:
    names = z.namelist()
print("产物存在:", os.path.exists(pkg))
print("含 .so:", any(n.endswith(".so") for n in names))
print("含 .cpp:", sum(n.endswith(".cpp") for n in names))
loaded = torch._inductor.aoti_load_package(pkg)
print("加载输出与 eager 一致:", torch.allclose(loaded(x), ref, atol=1e-5))
```

```text
产物存在: True
含 .so: True
含 .cpp: 2
加载输出与 eager 一致: True
```

这就是"可部署"的实物证据：`.pt2` 是一个 zip 包，拆开有 **1 个 `.so` + 2 个 `.cpp`**（一个 wrapper 负责对外接口，一个 kernel 负责计算）。`aoti_load_package` 加载的正是那段编译好的机器码，它跑出来的结果和 eager 逐元素吻合。

在本机（Apple M5，torch 2.14.0，CPU）上，这次编译约 6 秒，产物约 340 KB。**注意**：耗时和字节数都在抖动（hash 化的文件名、编译器版本都会改变字节数），所以正文不写死这两个数——它们只是量级参考，不是契约。

### 3.5 动态形状的 AOT 产物同样有效

把 3.3 的动态图交给 AOT，产物对多个 batch 都正确。

```python
import torch, os, tempfile
import torch.export as E
from torch.export import Dim

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

torch.manual_seed(0)
m = M().eval()
batch = Dim("batch", min=1, max=16)
ep = E.export(m, (torch.randn(2, 4),), dynamic_shapes={"x": {0: batch}})
pkg = os.path.join(tempfile.mkdtemp(prefix="aotidyn_"), "dyn.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
loaded = torch._inductor.aoti_load_package(pkg)
for bs in (1, 3, 7):
    x = torch.randn(bs, 4)
    print(f"batch={bs}:", tuple(loaded(x).shape),
          "allclose:", torch.allclose(loaded(x), m(x), atol=1e-5))
```

```text
batch=1: (1, 4) allclose: True
batch=3: (3, 4) allclose: True
batch=7: (7, 4) allclose: True
```

一个产物，三种 batch 全对——符号维度一路穿透到了编译后的 `.so` 里。这才是动态形状在部署场景里的真正价值：**你不需要为每个 batch 编译一份产物**。

---

## 四、围绕这个领域展开

### 4.1 和 `torch.compile` 是同一套 Inductor，但出口不同

这是最容易混淆的地方。第 003 期讲的 `torch.compile` 路线是：

```
Python 代码 → Dynamo 捕获图 → Inductor 编译 → 缓存在 ~/.cache → 本次进程直接执行
```

本期讲的是：

```
Python 代码 → export 捕获图(+守卫) → 序列化 .pt2 → Inductor AOT 编译 → 产出 .so → 交给 C++ 加载
```

两条路共享**同一台引擎**（Dynamo 的图捕获 + Inductor 的代码生成），区别在**编译发生的时机**和**产物交给谁**：

| 维度 | `torch.compile`（JIT） | `export` + AOT Inductor |
|---|---|---|
| 编译时机 | 运行时，第一次执行前 | 构建时，部署之前 |
| shape 变化 | 自动重编译新图 | 必须预先 `Dim` 声明，否则拒绝 |
| 产物 | 缓存在本机 `~/.cache` | 可拷贝的 `.pt2`（含 `.so`） |
| 运行环境 | 需要 Python | 可以无 Python（C++ `dlopen`） |
| 适合场景 | 训练、研究、迭代快的实验 | 生产部署、边缘设备、跨语言 |

把 `torch.compile` 的产物"交出去"是不行的——它绑在编译它的那台机器、那个 Python 环境上。AOT 的产物是**可搬迁的**。

### 4.2 custom op 必须有 fake 实现（承接第 061 期）

第 061 期讲过：自定义算子要进 `torch.compile`，必须注册 fake impl（只有元数据、不碰数据的影子实现）。export 的要求更严格——**没有 fake impl，export 直接失败**。

```python
import torch, torch.nn as nn
import torch.export as E

torch.library.define("demo::my_scale", "(Tensor x, float s) -> Tensor")
@torch.library.impl("demo::my_scale", "cpu")
def _impl(x, s):
    return x * s

class M(nn.Module):
    def forward(self, x):
        return torch.ops.demo.my_scale(x, 2.0)

try:
    E.export(M(), (torch.randn(3),))
    print("无 fake 的 custom op export: 意外通过")
except Exception as e:
    print("无 fake 的 custom op export:", type(e).__name__)
```

```text
无 fake 的 custom op export: UnsupportedOperatorException
```

原因回到第 062 期：export 用 FakeTensor 走一遍图，走到 `my_scale` 时它需要知道"输出是什么 shape/dtype"，但 FakeTensor 上跑不了你注册的 CPU 实现（那是真数据实现）。没有 fake impl，追踪就断了。补上 `@torch.library.register_fake("demo::my_scale", ...)` 之后，export 才能继续——这正是 061 期那条契约在部署路线上的兑现。

### 4.3 data-dependent 控制流是硬边界（承接第 062 期）

第 062 期讲过：`x[x>0]`、`nonzero`、`item()` 这类"输出 shape 依赖数据值"的操作，会触发 `DynamicOutputShapeException`，导致 compile graph break。export 遇上同类问题更干脆——直接拒绝。

```python
import torch, torch.export as E

class DataDep(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:      # 条件依赖数据值，不是 shape
            return x + 1
        return x - 1

try:
    E.export(DataDep(), (torch.randn(3),))
    print("data-dependent export: 意外通过")
except Exception as e:
    print("data-dependent export:", type(e).__name__)
```

```text
data-dependent export: GuardOnDataDependentSymNode
```

`GuardOnDataDependentSymNode` ——编译器想给 `if` 的条件结果加一条守卫，但那个值只有真跑数据才知道，无法从 shape 推导出来，于是放弃。这是理解 export 边界的关键：**export 只能表达"由 shape 和结构决定"的计算，不能表达"由数据值决定分支"的计算**。部署前如果你的模型里有这种分支，得先把它改写成无分支的等价形式（比如用 `torch.where`）。

### 4.4 `ExportedProgram` 是一个自包含的数据包

export 返回的 `ExportedProgram` 不只是一张图，它是一个完整的、可序列化的包：

- **`graph_module`**：纯 ATen 算子的 `fx.GraphModule`，没有 Python 控制流；
- **`graph_signature`**：输入/输出的分类（参数、缓冲区、用户输入、user output）；
- **`state_dict`**：被提升出来的权重，按 `target` 名字索引；
- **`range_constraints`**：符号维度的取值范围（守卫）；
- **`example_inputs`**：当初导出用的示例输入（用于校验）。

`torch.export.save(ep, "model.pt2")` / `torch.export.load(...)` 能把这个包完整存取往返。它是"中间产物"——而 AOT Inductor 在这个中间产物之上，再编译出面向执行的最终 `.so`。可以这么记：

```
ExportedProgram = 可搬迁的"图 + 权重 + 约束"（IR 层）
AOT .pt2         = 在 IR 层之上编译出的机器码（执行层）
```

### 4.5 两种部署产物，别搞混

`torch.export.save` 和 `aoti_compile_and_package` 都产出 `.pt2` 后缀的文件，但内容完全不同：

- 前者存的是 **ExportedProgram**（图 IR + 权重），加载时还需要 Inductor 现场编译；
- 后者存的是 **编译好的 `.so` + wrapper**，加载即可执行，不需要再编译。

给 moss 这类做框架适配的实战提醒：如果你的目标硬件是国产加速器，`aoti_compile_and_package` 的后端取决于你注册的 Inductor 后端和 DispatchKey。这条链路的第 039 期（ATen/Dispatch）、第 061 期（算子注册）是它的前置。

---

## 五、什么时候该用 / 不该用

**该用 export + AOT Inductor：**

- 模型要部署到**没有 Python** 的环境（C++ 服务、移动端、嵌入式）；
- 需要**提前编译**、运行时零编译开销（首次请求不能被 JIT 编译拖慢）；
- 想要一个**可审计、可搬迁**的产物——图是静态的，权重和约束都在明面上；
- shape 变化**可被有限个 `Dim` 覆盖**（比如 batch 在 1~16、序列长在固定几档）。

**不该用（先用着 `torch.compile`）：**

- 还在**快速迭代**模型结构——每次改代码都要重跑 export，不如 compile 灵活；
- 模型里有大量 **data-dependent 控制流**（动态分支、while 循环依赖数据值），改造成本高；
- 输入 shape **完全不可预测**（无法用有限范围描述），静态图会一直拒绝；
- 只是想让单机训练/推理快一点——`torch.compile` 更省事。

---

## 六、常见坑

1. **静态 export 默认把 shape 写死**。不声明 `dynamic_shapes`，batch=2 导出的图喂 batch=3 直接 `Guard failed`。部署前先想清楚哪些维度要动态，用 `Dim` 声明。

2. **`Dim` 的 `min`/`max` 是承诺，不是校验**。超出范围的输入属于未定义行为——不会报错，但别指望正确。把范围设得比你实际需要略宽一点更稳妥。

3. **custom op 忘了注册 fake impl**。export 会抛 `UnsupportedOperatorException`（不是 compile 那样的 graph break）。第 061 期的 `register_fake` 契约在这里是硬要求。

4. **同一个 `.pt2` 后缀，两种完全不同的产物**。`export.save` 存的是 IR，`aoti_compile_and_package` 存的是机器码。拿错文件会在加载阶段才暴露问题。

5. **AOT 产物和编译环境绑定**。`.so` 是在特定架构、特定编译器、特定 torch 版本下编出来的。换机器、换 torch 版本要重新编译——不要把 `.pt2` 当成跨环境通用的"模型文件"。

---

## 七、一句话总结

**`torch.export` 把动态 Python 程序"冻结"成一张带守卫、权重已提升的静态图，`AOT Inductor` 再把这张图提前编译成可脱离 Python 运行的 `.so`——前者让模型可搬迁，后者让模型可独立执行，两者共享 `torch.compile` 的同一套 Inductor 引擎，只是把编译从"运行时"挪到了"构建时"。**

---

<details>
<summary>今日练习</summary>

**问题**：你导出了一张 batch 固定为 2 的静态图，部署到 C++ 服务。上线后发现流量高峰时 batch 会涨到 8，服务直接抛 `Guard failed`。你手上有三个方案：

- A. 把 `example_inputs` 改成 batch=8 重新 export 一次；
- B. 用 `Dim("batch", min=1, max=16)` 重新 export，并重新跑 AOT 编译；
- C. 在 C++ 侧把 batch=8 的输入拆成四份 batch=2 分别喂给原来的图。

哪个方案最合理？为什么？

<details>
<summary>参考答案</summary>

**B 最合理。**

- A 只是把写死的值从 2 换成 8：batch=1~7 或 9+ 的请求照样 `Guard failed`，没解决根本问题，只是在"写死的常数"上挪了一格。
- C 能跑通，但把调度复杂度推给了 C++ 侧——要拆 batch、要合并结果，还得处理边界；这些逻辑本该由编译器用符号形状统一处理。
- B 用 `Dim` 把第 0 维声明成范围是 1~16 的符号维度，一张图覆盖全部合法 batch，符号算术一路穿透到 AOT 编译后的 `.so`。这正是动态形状在部署场景存在的意义：**一次编译，多种 shape**。

补充：选 B 时要确认 `max=16` 真的覆盖了流量的上界——超出 `max` 属于违反契约，行为未定义。如果流量可能无上限增长，就要在 C++ 侧加一层分桶（按 batch 区间选不同的产物），而不是指望一张图吃下所有形状。

</details>
</details>

---

*本期所有代码均在 torch 2.14.0（CPU / Apple M5）上真实执行，输出块为真实 stdout。AOT 编译耗时与产物字节数因环境而异，正文只作量级说明。*
