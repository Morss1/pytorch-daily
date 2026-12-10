# PyTorch 每日一课 · 第 059 期

## 多态入口的四个绑定时点 —— 从 `#define` 到 DispatchKey，一个算子什么时候才决定「调谁」

**日期**：2026-12-10　**难度**：⭐⭐⭐⭐　**预计阅读时间**：20 分钟

**前置知识**：函数指针、动态库与符号解析（`dlsym`）的基本概念；第 039 期 ATen/Dispatch 的直觉；第 058 期 Sleef 符号名里的三层决策

**关联**：第 058 期（`Sleef_*u10advsimd` 三层结构）留下的问题——「本机链接期固化，x86 却运行时探测，这两种『选实现』到底属于同一件事的哪两面」。本期把这个问题抽象成一个领域：**一个函数从源码到机器码，到底有哪几个时刻可以决定「调哪个实现」**。第 039 期（ATen Dispatch）是这里第四节的落点。

> **证据边界先行**：本期的 C 微基准、weak symbol 覆盖、`dlsym` 解析、`__torch_dispatch__` 全部在本机 **Apple M5 / arm64 / clang 21 / torch 2.14.0（CPU）** 真跑，三独立进程复测。x86 上基于 CPUID 的 IFUNC 多版本是**引二手、非本机实测**（见第 5.3 节，逐处标注）。Mach-O 无 ELF IFUNC，本机无法复现那条路径——这正是「绑定时点受平台约束」的活例子。

---

## 一、这个领域解决什么问题

先从一个真实的矛盾讲起。

同一个操作 `y = x + 1`，在 PyTorch 里可能落到完全不同的机器码：CPU 上是 NEON/AVX 的向量加，GPU 上是 CUDA kernel，开了 Autograd 要额外记录反向图，接了国产加速器就走 PrivateUse1 后端。再加上第 058 期看到的：一个 `Sleef_logf4` 还有 `u10`/`u35` 精度档、`advsimd`/`nofma` 后端档。

**「同一个名字，多个实现」是常态。真正的问题只有一个：什么时候、由谁、根据什么，决定调用哪一个？**

这个问题看起来零碎，其实有一个统一的坐标系——**绑定时点（binding time）**。名字到实现的映射，可以在四个时刻确定：

| 时点 | 谁决定 | 依据的信息 | 决定后能否改 |
|---|---|---|---|
| **编译期** | 编译器 | 宏、模板参数、编译常量 | 不能，写死进机器码 |
| **链接期** | 链接器 | 有哪些 `.o`/`.a` 被链进来 | 不能，写进可执行文件 |
| **加载期** | 动态链接器 | 进程启动时有哪些 `.so`/`.dylib` | 每次进程启动可不同 |
| **运行期** | 程序自己 | 本次调用的 tensor 类型/device/shape | 每次调用都可不同 |

这四个时点不是四个无关的技巧，而是**同一根轴上的四个刻度**：越靠左越早、越便宜、信息越少；越靠右越晚、越灵活、要付出一次「查找」。理解这根轴，你就能回答一串原本很散的问题：为什么 Sleef 在 ARM 上编译期就定死？为什么 PyTorch 非要维护一张 DispatchKey 表？为什么接新后端要注册一堆 kernel 而不是写个 `if`？

---

## 二、核心思想：一根轴，两端是「信息」和「成本」

用一个类比把四个时点钉住。想象你每天要「去某地办事」：

- **编译期**就像把目的地直接写进遗嘱——最省事（路线可以提前规划到每一步），但写死之后无法变更。对应 `#define`、`if constexpr`、模板特化。
- **链接期**就像出发前才从几个固定方案里挑一个——比遗嘱灵活一点，但一旦上路就不能换。对应 weak symbol、静态链接选版本。
- **加载期**就像到车站才看今天哪些车次开——每个进程启动时可以选不同的实现，但一旦上车就定了。对应 `dlsym`、动态库符号解析、ELF IFUNC。
- **运行期**就像每一站都重新决定下一步去哪——最灵活（能根据当前情况走），但每一站都要花时间看地图。对应 PyTorch 的 DispatchKey、虚函数、`__torch_dispatch__`。

这根轴上有一个关键的经济学：**绑定的成本，和绑定发生次数成反比关系**。

- 越早绑定（编译期/链接期），绑定本身几乎零成本，但**每个使用场景都要单独编一份**（ARM 版、x86 版、无 FMA 版……），是「空间换时间」。
- 越晚绑定（运行期），一份代码通吃所有场景，但**每次调用都要付一次查找成本**，是「时间换空间」。

那运行期那次查找到底贵不贵？很多人凭直觉觉得「多一次间接跳转 + 查表，肯定慢不少」。本期第一件事就是把这个直觉拿去实测。

---

## 三、在 PyTorch 中怎么用：四个时点的可运行证据

下面四个实验，同一个操作 `x → x+1`，只改变「决定调哪个实现的时刻」。全部在本机真跑。

### 3.1 编译期：宏在编译前就定死

最简单的绑定时点，预处理阶段名字就被替换掉了：

```text
#define BIND_IMPL impl_cpu      // 编译期定死
BIND_IMPL(41) -> 42
```

编译器看到的是 `impl_cpu(41)`，还能进一步内联、常量折叠。代价是：想换实现，得改源码重编。第 058 期 `vec128_float_neon.h` 里的 `USE_SLEEF(a, b)` 宏就是这一档——`AT_BUILD_ARM_VEC256_WITH_SLEEF` 在构建时决定走 Sleef 还是逐元素 `map(std::log)`，打包完成的那一刻就锁死了。

### 3.2 链接期：weak symbol，链接器用强符号覆盖

链接期绑定的代表是 weak symbol：库给一个 weak 默认实现，使用者提供一个同名 strong 实现，链接器选 strong。本机真跑（两个 `.c` 分别编译再链接）：

```text
// weak_def.c:  __attribute__((weak)) const char* backend_name(){ return "generic_weak"; }
// weak_override.c: const char* backend_name(){ return "vendor_override"; }

只链 weak_def.c          -> backend_name() -> generic_weak
链 weak_def + weak_override -> backend_name() -> vendor_override
```

绑定的时间点从「编译」推后到了「链接」：不需要改库源码，也不需要运行期判断，只要链接时把你的实现放进去。这正是很多「可插拔后端」的经典手法——不过它还是**每个二进制只能选一个后端**。

### 3.3 加载期：`dlsym` 按名字解析，解析一次然后缓存

再晚一档：进程启动时（或运行中）按名字去符号表里查函数指针。本机真跑：

```text
dlsym("getpid") 返回非 NULL = 1
dlsym 单次解析 = 1096 ~ 1248 ns（100 万次重复，四进程区间）
```

注意这个数字：**一次 `dlsym` 解析要一千多纳秒**。这就是为什么加载期绑定的标准写法永远是「解析一次，把函数指针缓存下来，之后直接调缓存的指针」——绝不会在热循环里每次都 `dlsym`。第 058 期用 `dlsym` 把 Sleef 符号掏出来测速，也是先取指针、后循环调用，正是这个道理。

### 3.4 运行期：DispatchKey 风格的查表 —— 核心实测

最晚一档：每次调用时，根据「这次的 tensor 是哪个后端」查表决定调谁。我把 PyTorch Dispatcher 的本质抽象成一个 4 项函数指针表，在本机真跑，并且和编译期直调用**同一份输入、同一条 LCG 依赖链**（防止向量化和常量折叠），所有比值同源：

```text
编译期直调 0.90 ns/call
运行期按 key 查表 0.91 ns/call
查表/直调 = 1.00 ~ 1.01x（9 轮取最小，四进程复测区间）

DispatchKey=CPU         -> 42
DispatchKey=CUDA        -> 42
DispatchKey=Autograd    -> 42
DispatchKey=PrivateUse1 -> 42
```

**结论有点反直觉：运行期按 key 查表只比编译期直调慢 1%**。在现代 CPU 上，一次「取 key → 索引函数指针数组 → 间接调用」被分支预测器消化得几乎免费。这解释了 PyTorch 的一个核心设计取舍：它敢把分发放在运行期，因为**分发这次查找几乎不要钱，而它换来的是「一份代码通吃所有后端」的巨大灵活性**。

真正贵的不是「查表调用」，而是「找到并注册这张表」——也就是加载期/初始化期做的事（3.3 节那一千多纳秒的 `dlsym` 是同一类成本）。所以 PyTorch 的策略是：**注册只在启动时做一次，热路径上只做查表调用**。

### 3.5 落到 PyTorch：`__torch_dispatch__` 让运行期分发肉眼可见

`__torch_dispatch__` 是 PyTorch 暴露给用户态的运行期分发钩子，能让你亲眼看到「同一个 `torch.add`，不同的 tensor 走不同实现」。本机真跑：

```python
import torch

class TaggedTensor(torch.Tensor):
    """带 tag 的包装子类：__torch_dispatch__ 在运行时按 tag 决定实现。"""
    @staticmethod
    def __new__(cls, data, tag):
        t = torch.Tensor._make_wrapper_subclass(
            cls, data.shape, dtype=data.dtype, device=data.device,
            strides=data.stride(), requires_grad=False)
        t._data = data
        t._tag = tag
        return t

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        tag = args[0]._tag
        a = args[0]._data
        b = args[1] if not isinstance(args[1], TaggedTensor) else args[1]._data
        if tag == "plain":
            out = func(a, b)               # 转发给默认 kernel
        elif tag == "scaled":
            out = func(a, b) * 10          # "后端 A"：放大 10 倍
        elif tag == "negated":
            out = -func(a, b)              # "后端 B"：取反
        else:
            raise ValueError(f"未知后端 {tag}")
        return TaggedTensor(out, tag)

    def __repr__(self):
        return f"TaggedTensor(tag={self._tag!r}, data={self._data.tolist()})"

base = torch.tensor([1., 2., 3.])
for tag in ["plain", "scaled", "negated"]:
    x = TaggedTensor(base, tag)
    print(f"torch.add(TaggedTensor[{tag}], [10,20,30]) -> {torch.add(x, torch.tensor([10.,20.,30.]))}")

print("torch.add(普通 tensor, [10,20,30]) ->", torch.add(base, torch.tensor([10.,20.,30.])).tolist())
```

```text
torch.add(TaggedTensor[plain], [10,20,30]) -> TaggedTensor(tag='plain', data=[11.0, 22.0, 33.0])
torch.add(TaggedTensor[scaled], [10,20,30]) -> TaggedTensor(tag='scaled', data=[110.0, 220.0, 330.0])
torch.add(TaggedTensor[negated], [10,20,30]) -> TaggedTensor(tag='negated', data=[-11.0, -22.0, -33.0])
torch.add(普通 tensor, [10,20,30]) -> [11.0, 22.0, 33.0]
```

同一行 `torch.add(a, b)`，什么都没改，只因为 `a` 的 tag 不同，就走了三条不同的代码路径。这就是运行期绑定的威力——而 3.4 节实测告诉你，这份威力只要约 1% 的调用开销。

---

## 四、围绕该领域展开：这张轴上还有哪些概念

现在把四个时点放到 PyTorch 的真实生态里，看看这条轴上还挂着什么。

### 4.1 DispatchKey 与 Dispatcher —— 运行期绑定的工业级实现

第 3.4 节的 4 项数组是玩具；真实的 PyTorch 用 **`DispatchKey` + `Dispatcher`**。本机 torch 2.14.0 源码（头文件，web/源码事实）：

- `c10/core/DispatchKey.h` 里定义了一串 key：`CPU`、`CUDA`、`Autograd`、`PrivateUse1`（后者正是国产加速器接入 PyTorch 的官方槽位），注释明确写着「每个 backend 可以注册不同的 handler」。
- `ATen/core/dispatch/Dispatcher.h` 提供 `register(...)`（注册某 key 的实现）、`findSchema(...)`、`call(...)`、`redispatch(...)`。

一个 `Tensor` 内部带一个 **DispatchKeySet**（它是多个 key 的位集，见 `c10/core/DispatchKeySet.h`）。调用 `torch.add(a, b)` 时，Dispatcher 取出输入的 key set，按优先级顺序在这张表里找到第一个非空 kernel 并调用。**注意顺序**：Autograd key 会在 backend key 之前被命中，所以你注册一个 CPU kernel，Autograd 层会自动包在外面——这就是「Autograd 与 backend 正交」的实现基础。

我实测的「查表/直调约 1.0x」，对应的就是这条链路上最末端的那一步。真实 Dispatcher 还有 key set 提取、多层 key 遍历，开销比玩具数组大，但量级仍是纳秒级——PyTorch 敢这么做，正是因为这个量级相对 kernel 本身（微秒到毫秒）可以忽略。

### 4.2 `torch.library` —— 把运行期注册变成公开 API

如果你想自己给一个算子注册不同后端的实现，`torch.library` 是官方入口（本机 2.14.0 里 `dir(torch.library)` 实测存在）：`Library`、`define`、`impl`、`impl_abstract`、`register_kernel`、`custom_op`、`register_autograd`、`register_fake` 等。

它的本质就是 4.1 节那张表的**用户态封装**：`impl("CPU", kernel)` 往 CPU 槽位填函数，`impl("PrivateUse1", kernel)` 往国产加速器槽位填函数。注册发生在导入期（加载期一次），调用在热路径（运行期查表）。这跟 3.3 节「解析一次、缓存指针」是同一个经济学。

### 4.3 编译期绑定的另一端：`torch.compile` / AOT

Inductor（`torch.compile` 的后端，第 003、053 期）走的是这根轴的**最左端**：它在编译新模型时，把当时的 shape、dtype、device 信息固化进生成的代码，很多运行期分发被提前解析掉，甚至整个算子序列被融合成一个 kernel。换来的是更快的执行，付出的是「换 shape 可能要重编/重特化」——这正是第 021 期动态形状讨论的问题。

一句话记：**`torch.compile` 把绑定往左推（信息固化、快），`__torch_dispatch__`/PrivateUse1 把绑定往右推（灵活、通吃后端）**。它们是同一根轴的两个方向，不是两套无关的技术。

### 4.4 加载期绑定的平台差异：IFUNC（引二手，非本机实测）

第 058 期留下的对照在这里归位。在 **x86 + glibc** 上，SLEEF/数学库常用一种更精巧的加载期机制——**IFUNC（indirect function）**：符号在动态链接时被一个 resolver 函数根据 CPUID 探测结果解析成 AVX2 或 AVX-512 版本，之后调用直接跳到选中的版本，**既有运行期适配的灵活性，又只剩一次间接跳转的成本**。

这是「绑定在加载期发生一次」的经典工程：把 3.3 节 `dlsym` 的解析成本和 3.4 节的运行期查表成本折中——启动付一次 CPUID 探测，热路径零判断。

**但这是 x86/ELF 特有的**：本机 Apple M5 是 Mach-O，没有 ELF IFUNC，无法复现（这正是 058 期观察到「ARM 上 Sleef 链接期固化、没有运行时多选版本」的平台层原因）。这段机制来自二手资料与 058 期记录，**非本机实测**，读者迁移到其他加速器时要先确认目标平台的动态链接器是否提供类似能力。

### 4.5 跨硬件通用 vs 平台特有（B 组写作约定）

- **跨硬件通用的抽象**：「绑定时点」这根轴本身、早绑定=空间换时间/晚绑定=时间换空间的经济学、「注册一次/热路径查表」的模式、roofline 式的「查找成本 vs kernel 成本」量级比较。这些在任何加速器上都成立。
- **平台/生态特有的机制**：DispatchKey/Dispatcher/`torch.library` 是 PyTorch 特有；IFUNC 是 x86/ELF + glibc 特有；Mach-O 的弱符号与 `dlsym` 语义与 ELF 有差别；PrivateUse1 是 PyTorch 给第三方后端的专用槽位。

---

## 五、什么时候该用 / 不该用

把选择原则直接挂到时点轴上：

| 你的处境 | 该选的时点 | 理由 |
|---|---|---|
| 实现只有一份，追求极致、不惧重编 | 编译期 | 零查找，可内联/常量折叠 |
| 后端在打包/链接时才确定（如嵌入式、特定部署） | 链接期 | weak symbol 覆盖，不动源码 |
| 同一份二进制要适配不同机器（有无某指令集） | 加载期 | 启动时探测一次，热路径零判断（IFUNC/缓存指针） |
| 一次运行中不同输入要走不同后端（多设备、Autograd、自定义后端） | 运行期 | 按本次 tensor 的 key 分发，一份代码通吃 |
| 热路径纳秒级、调用极频繁 | 尽量往左推 | 哪怕 1% 也可能累积；但先看 kernel 量级 |
| 调用被微秒/毫秒级 kernel 淹没 | 随意往右 | 查找成本相对 kernel 可忽略，优先要灵活性 |

**一个判据**：先用 3.4 节的方法量一下「查找成本 / 单次工作量」。比值能忽略，就放心用运行期分发换灵活性；比值显著，再考虑把热点往编译期推（`torch.compile`）。

---

## 六、常见坑

1. **在热循环里 `dlsym`**。实测一次解析一千多纳秒，是直调的上千倍。正确做法：初始化时解析一次，缓存函数指针，之后调缓存值。

2. **误以为「运行期分发一定慢」**。实测按 key 查表只比直调慢约 1%。真正的成本在注册/初始化，不在热路径的查表。别凭直觉把灵活的分发架构换成一堆 `if`，可能白改还更易错。

3. **混淆「链接期固化」和「编译期固化」**。第 058 期的 Sleef 是**链接期**把实现打包进 `libtorch_cpu`（不是编译期宏直接写死函数体）——所以你能用 `dlsym` 把符号掏出来，但换实现仍要重新链接。`#define` 那种才是编译期。两者都「运行时改不了」，但可插拔程度不同。

4. **拿本机的结论套 x86/其他平台**。ARM Mach-O 没有 ELF IFUNC，弱符号与 `dlsym` 语义也有差异。看到「Sleef 在 ARM 上链接期固化」就推断「所有平台都如此」是错的——x86 上有运行时 CPUID 多版本（第 4.4 节，二手）。

5. **微基准被优化掉**。写这类实验时，`s += impl(1)` 会被常量折叠、`x+1` 循环会被向量化，测出 0.2~0.45 ns/call 的假信号（低于物理上界，纪律 21）。本期用 LCG 依赖链 `s = s*1664525 + impl(x)` + 随机输入数组才拿到可信的 0.90 ns/call。

---

## 七、一句话总结

**一个算子从源码到机器码，可以在编译期、链接期、加载期、运行期四个时点决定「调谁」；越早越便宜但写死、越晚越灵活但每次查找——而实测告诉你，运行期那次「按 key 查表」只贵 1%，真正贵的是「解析/注册」那一次，所以它只在启动时做：这正是 PyTorch 用 DispatchKey 撑起多后端、又用 `torch.compile` 把热点往左推的底层逻辑。**

---

<details><summary>今日练习</summary>

**问题 1**：本机实测「运行期按 key 查表 / 编译期直调 ≈ 1.0x」，但 `dlsym` 一次解析要一千多纳秒（约上千倍直调）。为什么 PyTorch 敢把分发放在运行期，却绝不会在热路径里做符号解析？

**参考答案**：因为这是两类成本。**查表调用**发生在每次算子调用，实测只要约 1% 额外开销，相对 kernel 本身（微秒级）可忽略；**解析/注册**是一次性成本，发生在进程启动/模块导入时。PyTorch 的策略是「注册一次（付上千倍的那次），热路径只查表（付 1%）」。如果反过来每次调用都 `dlsym`，那就把一次性成本搬进了热循环，慢上千倍。

**问题 2**：第 058 期发现 ARM 上 Sleef 是「链接期固化」，没有像 x86 那样的运行时多版本。用本期的时点轴解释：为什么在 ARM 上它没走「加载期/运行期绑定」？

**参考答案**：绑定时点受平台能力约束。x86/ELF + glibc 提供 IFUNC，能在加载期用 CPUID 探测结果把符号解析成不同 ISA 版本，所以「一份包适配多种 CPU」可行。本机是 Mach-O，没有 ELF IFUNC，且 torch 打包时只编进了 AdvSIMD 一个后端（第 058 期反汇编确认 0 个 noFMA 变体），没有「多个版本可供选择」——既然只有一个实现，就没有运行期动态的必要，链接期固化即可。这是「轴上可选刻度由平台决定」的例子。

**问题 3**：给一块国产加速器接 PyTorch，按这根轴你会把 kernel 注册放在哪个时点？为什么不是编译期？

**参考答案**：运行期（通过 `torch.library.impl("PrivateUse1", kernel)` 或 C++ `TORCH_LIBRARY_IMPL`，注册发生在本模块加载期一次，调用在运行期按 key 分发）。不放编译期是因为：① 同一个 PyTorch 二进制要同时支持 CPU/CUDA/你的加速器，编译期写死就无法共存；② 一次运行中不同 tensor 可能落在不同 device，需要按本次输入的 DispatchKey 动态选 kernel；③ Autograd 等横切关注点要靠 DispatchKey 的分层自动叠加，编译期绑定会破坏这种正交性。代价（查表）实测只有约 1%，完全可以接受。

</details>
