# PyTorch 每日一课 · 第 058 期

## Sleef 符号的三层结构 —— `u10`、`advsimd`、`nofma` 到底在说什么

**日期**：2026-12-09　**难度**：⭐⭐⭐⭐　**预计阅读时间**：18 分钟

**前置知识**：SIMD / 向量化基础（第 054 期的 `at::vec`）、ULP 精度概念、动态库符号与 `dlsym` 的基本概念

**关联**：第 054 期（`at::vec` 五种命运）· 第 056 期（`map()` 与精度契约）· 第 057 期（标量 libm 的收益边界）—— 这三期反复调用 `Sleef_*f4_u10`，却从没拆开过这个名字；本期补上。

> **证据边界先行**：本期的反汇编与真跑全部来自本机 Apple M5 / clang 21 / torch 2.14.0 的 `libtorch_cpu.dylib`。这是 **ARM AdvSIMD + 静态链接 Sleef 3.8** 这一 specific 配置的结论。x86 上的 SLEEF 走另一套 dispatch（运行时 CPU 特性探测 + AVX2/AVX512 多版本），机制不同，不要直接套用；文中会明确标注哪些是本机实测、哪些是跨硬件通用。

---

## 一、这个领域解决什么问题

上一期（057）在 `libtorch_cpu.dylib` 里扫符号时撞见一件怪事：同一个函数有两份符号——

```
_Sleef_logf4_u10          <- torch 的 at::vec 调的是这个
_Sleef_logf4_u10advsimd   <- 但旁边还躺着一个
```

057 全程只调了通用名 `_u10`，把它当"Sleef 向量档"用，和标量 libm 比了个遍。但一个自然的问题被留下来了：**这两个符号到底差什么？** 是不是一个快一个慢？是不是精度档不同？torch 为什么不直接调 advsimd 那个？

这个问题看似是关于两个符号，实际打开的是一个**领域**：一个数学函数在编译进深度学习框架时，它的"名字"里到底编码了多少层决策。你会发现 `Sleef_logf4_u10` 这短短几个字符里压着**三个正交的维度**：

1. **精度档**（`u10` / `u35`）——允许多少 ULP 误差；
2. **ISA 后端**（`advsimd` / `avx2` / `sve` / 无后缀）——用哪套指令实现；
3. **dispatch 入口**（通用名 `u10` vs 带后缀名）——运行时/编译期由谁决定调哪个。

把这三件事混在一起看，就会得出"两个符号必有一优"的错误直觉。拆开之后，答案反而简单得出奇。

---

## 二、核心思想：一个符号名 = 精度 × 后端 × 入口

先建立命名法。SLEEF 的符号遵循一个稳定的模式（在 `sleef.h` 里可以逐条查到声明）：

```
Sleef_ log f4 _ u10 advsimd
  │     │  │    │    └── ISA 后端：advsimd / noFMA / avx2 / sve / (空)
  │     │  │    └─────── 精度档：u10 (<1 ULP) / u35 (<3.5 ULP) / u15 / u05
  │     │  └──────────── 向量宽度：f4 = 4 个 float，d2 = 2 个 double
  │     └─────────────── 函数名：log / exp / cos / tanh ...
  └───────────────────── 库前缀
```

一个很贴切的类比是**点一杯咖啡**：

- 精度档 = 你要几勺糖（u10 甜一点准一点，u35 少放糖但出得快）；
- ISA 后厨 = 哪家店的机器（AdvSIMD 店、AVX2 店），同一杯咖啡不同机器做出来**味道必须一样**；
- 入口 = 你跟店员说的那句话。你说"来杯咖啡"（通用名 `u10`），店员根据当前哪家店开着，转身去对应的后厨；你说"我要那家 AdvSIMD 店的咖啡"（带后缀名），就直接指定。

关键洞察就在这里：**"通用名"和"带后缀名"之间不是竞争关系，而是"点单"与"后厨"的关系**。同一个后厨（advsimd 实现）既可以被店员通过通用名叫到，也可以被你直接点名。所以两边测出来一样，才是正常的。

这也预告了本期的实测结论：`u10` vs `u10advsimd` 逐位完全一致、速度比 1.00x；真正有差别的是 `u10` vs `u35`（精度档），而不是 `u10` vs `advsimd`（入口层）。

---

## 三、在 PyTorch 中怎么用

### 3.1 框架内部：`at::vec` 的调用点

PyTorch 的 ARM 向量层在 `ATen/cpu/vec/vec128/vec128_float_neon.h` 里这样定义 log（源码，非本机推断）：

```cpp
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(name, sleef_name) \
  Vectorized<float> name() const {                                                        \
    return USE_SLEEF(Vectorized<float>(sleef_name(values)), map(std::name));              \
  }
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(name) \
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(name, Sleef_##name##f4_u10)

DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log)
DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(exp)
DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(tanh)
```

两个细节值得停一下：

- `Sleef_##name##f4_u10` —— 宏拼接出来的是**通用名**，没有 advsimd 后缀。这是"点单"层：框架不关心当下哪家后厨开着，它只说"来杯 u10 精度的 log"。
- `USE_SLEEF(a, b)` 是一个编译期开关（同文件第 42/44 行）：定义了 `AT_BUILD_ARM_VEC256_WITH_SLEEF` 就走 Sleef，否则退回 `map(std::log)` 逐元素标量。注意文件开头有句注释坦白："for now opting for STL, since we are not building with Sleef for mobile yet"——所以**在移动端构建里，这一整套 Sleef 路径可能根本没被打开**。

作为用户，你写 `torch.log(x)` 时完全感知不到这层：`torch.log` → ATen kernel → `at::vec::Vectorized<float>::log()` → `USE_SLEEF` → Sleef 或标量。这一期我们直接拿 dylib 里的符号做实验，就是把这条链最后一环单独拎出来称重量。

### 3.2 直接把符号拎出来跑

`dlsym` 可以把静态链进 dylib 的符号按名字取出来。下面是纯 Python 的符号存在性探测（可运行，不依赖 torch 的 Python API）：

```python
import ctypes
lib = ctypes.CDLL(
    "/Users/morssi/.workbuddy/binaries/python/envs/default/lib/python3.13/site-packages/"
    "torch/lib/libtorch_cpu.dylib"
)
for op in ["log", "exp", "cos", "tanh"]:
    row = []
    for suf in ["u10", "u10advsimd", "u10advsimdnofma"]:
        try:
            getattr(lib, f"Sleef_{op}f4_{suf}")
            row.append("YES")
        except AttributeError:
            row.append("no")
    print(f"{op:<5} " + " ".join(f"{s}={v}" for s, v in zip(["u10", "advsimd", "nofma"], row)))
```

```text
log   u10=YES advsimd=YES nofma=no
exp   u10=YES advsimd=YES nofma=no
cos   u10=YES advsimd=YES nofma=no
tanh  u10=YES advsimd=YES nofma=no
```

一个意外收获：头文件 `sleef.h` 里明明声明了 `Sleef_logf4_u10advsimdnofma`（第 1057 行），但 dylib 里**一个 noFMA 变体都没导出**。这直接说明"头文件声明 ≠ 库里有实现"——noFMA 是给没有 FMA 指令的 ARM 芯片准备的，Apple M5 有 FMA，torch 打包时就没编进去。

至于数值调用，ctypes 传不了 `float32x4_t`（HFA 参数会被按结构体传，实测返回全 0），所以速度/精度实验必须用 C。核心 C 程序（本机真跑，完整代码在 scratch-058）：

```c
// 用 dlsym 取符号，直接测吞吐 + 逐位一致性 + ULP
typedef float32x4_t (*fn4_t)(float32x4_t);
fn4_t f1 = (fn4_t)dlsym(h, "Sleef_logf4_u10");         // 通用名
fn4_t f2 = (fn4_t)dlsym(h, "Sleef_logf4_u10advsimd");  // 带后缀
fn4_t f3 = (fn4_t)dlsym(h, "Sleef_logf4_u35");         // 另一个精度档
// bench(): min-of-7, n=2^22 推过 L2, 返回 ns/vector4
```

下面是这个程序的真实 stdout（三个独立进程复测，数字稳定）：

```text
=== 吞吐（ns/vector4 = 每 4 元素；min-of-7；n=2^22 推过 L2）===
op            u10    advsimd        u35    u10/u35      u10/adv
log        4.1286     4.0983     2.2679      1.820        1.007
exp        1.8978     1.8956         NA         NA        1.001
cos        3.8572     3.8270     1.6619      2.321        1.008
tanh       7.5192     7.5081     2.7014      2.784        1.001

=== 逐位一致性（u10 vs advsimd；u10 vs u35），同一份 x ===
op           u10!=advsimd       u10!=u35
log                     0         547011
exp                     0             NA
cos                     0        1194455
tanh                    0         181085

=== ULP 精度（参考 = 标量 double libm 转 float；扫全 N 取 max）===
op        u10_max    u35_max    adv_max
log             1          3          1
exp             1         NA          1
cos             1          2          1
tanh            1          3          1
```

先读这张表最重要的一列：**`u10!=advsimd` 全是 0**。4M 个输入，逐位比较，一个 bit 都不差。速度比 1.00x，ULP 也完全一样。结论没有任何含糊空间——**在本机这个构建里，通用名和 advsimd 后缀名指向同一份实现**。

---

## 四、围绕该领域展开

### 4.1 反汇编：三个符号，两种物理布局

光看运行结果还不够——两个符号也可能是"两份一模一样的算法"。反汇编能给出更硬的证据。用 `objdump --disassemble-symbols` 把函数体逐条提出来对比（本机 dylib，实测）：

| 对比 | 指令数 | 逐指令 diff |
|---|---|---|
| `logf4_u10` vs `logf4_u10advsimd` | 各 90 条 | **完全相同** |
| `tanhf4_u10` vs `tanhf4_u10advsimd` | 各 142 条 | **完全相同** |
| `expf4_u10` vs `expf4_u10advsimd` | 各 62 条 | **完全相同** |
| `cosf4_u10` vs `cosf4_u10advsimd` | 1 条 vs 258 条 | `u10` 只有一条 `b 0x4c5f844 <_Sleef_cosf4_u10advsimd>` |

最后一行是画龙点睛的：**cos 的通用名根本不是一份实现，而是一条 tail-call 跳转指令**，直接跳进 advsimd 版本。这是标准的"别名/跳板"（trampoline）手法。

把全部 54 个 `_u10` 符号扫一遍，分成了两桶：

- **14 个是纯跳板**：`cos` / `sin` / `tan` / `pow` / `sincos` / `erf` 等，函数体就是一条 `b` 跳到对应的 `_u10advsimd`；
- **40 个是完整副本**：`log` / `exp` / `tanh` / `asin` / `atan` 等，函数体被整段复制了一份，机器码和 advsimd 版逐字节相同。

为什么同一批函数会有两种布局？这是构建链接策略的产物（**推断**）：跳板版像是链接器做了 identical-code-folding 或构建脚本显式共享了函数体；副本版则是链接器没合并、原样保留了两份。无论哪种，语义都一致——这解释了为什么 4M 元素逐位比较全是 0。

### 4.2 dispatch 发生在哪一层 —— 这是整个问题的题眼

现在回答"谁在什么时候选 advsimd"。答案是：**在这台机器上，根本没有运行时选择**。三层决策各自落在不同时间：

```
[编译框架时]  USE_SLEEF 宏  ----> 用 Sleef 还是 map(std::log)   （编译期）
[打包 torch 时] 只编进 AdvSIMD 后端 ----> 没有 noFMA/AVX 变体   （构建期）
[调用 Sleef 时] 通用名就是 advsimd 的跳板/副本 ----> 无需再选    （链接期固化）
```

证据链：

1. `nm -u libtorch_cpu.dylib | grep Sleef` 查不到任何**未定义**的 Sleef 引用——它们全是 `T`（已定义），说明 SLEEF 是**静态链进** dylib 的，不走动态符号解析；
2. dylib 里没有任何 `Sleef_*dispatch` / `Sleef_*cpu` / `Sleef_init` 之类的导出符号——没有运行时 CPU 探测这套机制；
3. `advsimdnofma` 一个都没编进来——后端在构建时就定了，不是运行时挑的。

对比一下 x86（**跨硬件对照，非本机实测**）：SLEEF 在 x86 上会导出 `_u10avx2` / `_u10avx512f` / `_u10fma4` 等多版本，通用名走 IFUNC（indirect function）在**运行时**用 CPUID 探测选最快的一版。ARM 这套之所以"静态"，部分原因是 AdvSIMD 是 AArch64 的基线特性、不需要像 x86 那样在十几种扩展里做选择。这就是"同一个库、两种 dispatch 哲学"。

### 4.3 真正有意义的差别是精度档 u10 vs u35

回到那张表。把注意力从 `u10/adv`（≈1.00）挪到 `u10/u35`：

- `log` 快 **1.820 倍**，`cos` 快 **2.321 倍**，`tanh` 快 **2.784 倍**；
- 代价是 ULP 从 1 涨到 2~3；
- 逐位输出在 4M 输入里有 18 万到 120 万个元素不同。

这才是"另一档实现"该有的样子。结合 057 期那条主线——**SIMD 加速比是分数，分子是压掉多少调用，分母是标量基线本来多快**——精度档的意义就清楚了：`u35` 用更宽松的误差换更短的多项式/更少的迭代。以 `tanh` 为例，057 期发现标量库会靠"大 |x| 直接返回 ±1"的分支抄近路，而 SIMD 版不能有数据相关分支，只能全区间算；`u35` 允许更大的近似误差，就能把多项式降阶，于是多快出 2.8 倍。

### 4.4 命名法的三层如何映射到实际决策

把这一节收束成一张表，方便你以后看到任何 `Sleef_*` 符号都能秒拆：

| 层 | 选项 | 谁决定 | 影响什么 |
|---|---|---|---|
| 精度档 | `u05` / `u10` / `u15` / `u35` | 调用方（写死在符号名里） | ULP 误差 + 速度 |
| ISA 后端 | `advsimd` / `nofma` / `avx2` / `sve` | 库的构建配置 | 用哪套指令、能否在特定芯片运行 |
| 入口 | 通用名 `u10` vs 带后缀 | dispatch 机制（本机=链接期固化；x86=运行时 IFUNC） | 符号解析路径，不改变数值 |

**跨硬件迁移提示**：精度档（"允许多少 ULP"）和"通用名 vs 后端名"的分层思想是**跨硬件通用的抽象**；`advsimd` / `nofma` / `sve` 这些具体 tag 是 **ARM 特有**，x86 上对应的是 `avx2` / `avx512f` / `fma4`；本机观察到的"静态链接、无运行时 dispatch"是 **torch 这个特定打包方式**的结果，不代表 SLEEF 库本身在所有平台都这样。

---

## 五、什么时候该用 / 不该用

**该关注这层结构的时候**：

- 你在给新硬件/新架构适配 PyTorch，需要搞清楚 `at::vec` 的超越函数最终落到哪个符号、能不能跑；
- 你在做精度敏感的计算（科学计算、验证数值稳定性），需要判断该锁 `u10` 还是能放 `u35`；
- 你在对比两个 build 的性能差异，怀疑是向量后端或精度档变了而不是算法变了。

**不该钻进去的时候**：

- 普通模型训练/推理——`torch.log` 一层封装已经把这些全藏好了，直接用默认档；
- 你在 x86 上——dispatch 机制完全不同（IFUNC + CPUID），本机的"静态固化"结论不适用；
- 你只是想知道"为什么 `torch.log` 比手写循环快"——那是 056/057 期的话题，符号层不回答这个问题。

---

## 六、常见坑

1. **看到两个符号就以为是一优一劣**。实测逐位 0 差异、速度 1.00x——它们是同一实现的两种入口。真正的差别在精度档 `u10`/`u35`，不在入口层。判据：先做逐位比较，别急着下性能结论。

2. **把头文件声明当成库里有实现**。`sleef.h` 声明了 `u10advsimdnofma`，dylib 里一个都没有。直接用 `dlsym` 取会拿到 NULL；按头文件写调用会在运行时崩。取符号后务必判空（本实验第一版就因为 `Sleef_expf4_u35` 不存在、NULL 函数指针调用而段错误）。

3. **ctypes 直接调 `float32x4_t` 函数**。HFA（Homogeneous Float Aggregate）参数在 ctypes 里被按结构体传，寄存器映射不对，实测返回全 0 / NaN。这类向量 ABI 的函数只能用 C/C++ 或专门的 SIMD 调用约定测。

4. **跨架构套用 dispatch 结论**。本机 ARM 是静态链接、链接期固化；x86 是运行时 IFUNC 多版本。把"通用名=跳板"这条直接搬到 x86 会错——那边通用名是真的会按 CPUID 跳到不同实现的。

---

## 七、一句话总结

`Sleef_logf4_u10` 这个名字压着三层正交决策——精度档、ISA 后端、dispatch 入口；本机实测 `u10` 与 `u10advsimd` 逐位相同、速度比 1.00x（入口层，同一实现），真正拉开差距的是 `u10` vs `u35` 的 1.8~2.8 倍（精度档，拿 ULP 换速度）。

---

## 今日练习

<details>
<summary>点开看参考答案</summary>

**Q1**：`Sleef_cosf4_u10` 的函数体只有一条 `b` 跳到 `Sleef_cosf4_u10advsimd`，而 `Sleef_logf4_u10` 有完整 90 条指令。两者语义相同吗？为什么？

**A1**：相同。tail-call 是标准的别名手法——跳板把参数原样转交给真正的实现，返回值也原样带回。实测 4M 输入逐位比较 `u10!=advsimd` 全是 0，cos 的 ULP 两版都是 1，证明语义一致。物理布局不同（跳板 vs 副本）是链接策略的产物，不影响数值。

**Q2**：某天你升级了 torch，发现 `torch.tanh(x)` 快了 2 倍但数值有 3 ULP 偏差。结合本期三层结构，最可能改了什么？

**A2**：最可能是精度档从 `u10` 换成了 `u35`（或等价的低精度档）。本实验里 `tanh` 的 `u10/u35 = 2.784x`，ULP 从 1 涨到 3，和现象吻合。ISA 后端切换不会改数值（逐位相同），入口层切换也不会。排查方法：`nm -gU libtorch_cpu.dylib | grep Sleef_tanhf4` 看还在不在 u10，再对照 `at::vec` 的构建宏 `AT_BUILD_ARM_VEC256_WITH_SLEEF`。

**Q3**：`u10advsimdnofma` 在头文件里声明了，为什么 dylib 里没有？硬要调会发生什么？

**A3**：noFMA 是给不支持 FMA 指令的 ARM 芯片准备的后端；Apple M5 支持 FMA，torch 打包时只编了带 FMA 的 advsimd 版，没编 noFMA 版。`dlsym` 取这个符号会返回 NULL，直接调用 NULL 函数指针会段错误（本实验第一版踩过）。所以取符号后必须判空，或直接用 `getattr` 的 `AttributeError` 保护（见 3.2 的 Python 探测块）。

</details>
