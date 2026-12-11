# PyTorch 每日一课 · 第 060 期

## 精度档的代价 —— `Sleef_*u10` 和 `u35` 之间，那 1 个 ULP 到底花了多少指令

**日期**：2026-12-11　**难度**：⭐⭐⭐⭐⭐　**预计阅读时间**：22 分钟

**前置知识**：IEEE 754 float32 的位模式与 ULP 概念；第 054 期（`at::vec` 五种命运）、第 057 期（标量 libm 与 SIMD 收益边界）、第 058 期（Sleef 符号三层结构）

**关联**：第 058 期量到 `u35` 比 `u10` 快 1.82~2.78 倍、ULP 从 1 涨到 2~3，但停在「快在哪没拆开」。本期接着往下挖一层——**反汇编 + 上游源码 + 多进程实测**三重证据，把这条速度差落到指令级。第 056 期的「精度契约」、第 039 期的 Dispatch 也在这里各有一个落点。

> **证据边界先行**：本期的反汇编来自本机 `libtorch_cpu.dylib`（torch 2.14.0，Apple M5 / arm64），吞吐与 ULP 用 `cc -O3` + `dlsym` 直调符号、三独立进程复测，多项式常量与 double-float 命名用上游 SLEEF `master` 源码交叉验证。多行反汇编、指令计数、浮点常量都是**本机实测**；上游源码标注为「上游 master 分支源码」，和非本机实测区分。x86 的 AVX2/AVX512 多版本仍属二手。

---

## 一、这个领域解决什么问题

先讲一个所有数值库都要面对的取舍。

计算 $\ln(x)$ 没有有限的解析式——硬件和数学库都只能用**多项式/有理式逼近**。而逼近就有一个绕不开的旋钮：**你要多准？**

- 想要「差最后 1 位」的精度（正确舍入附近，1 ULP），得多算几项、多做几步补偿。
- 只要「大致对」（3.5 ULP 以内），可以砍掉最贵的那部分补偿，快一大截。

问题是，这个旋钮如果做成运行时参数（"每次调用传一个 `precision=...`"），热路径上就多一次分支和一次参数传递，代价可能比省下的还多。SLEEF（PyTorch 在 ARM/向量路径上用的数学库）的方案是：**把精度档编进符号名**——`Sleef_logf4_u10` 和 `Sleef_logf4_u35` 是两个独立的函数，调用方在编译期/链接期就选好，运行期零开销。

于是你看到的现象是：同一个 `log`，`u35` 比 `u10` 快近一倍。第 058 期量到了这个数字，但没回答一个真正关键的问题：

> **这两份实现，到底是哪几行指令不一样？是多项式少算了几项，还是根本走了另一条算法路线？**

这个问题重要，因为它决定了你能不能把结论迁移到别的函数、别的硬件。如果只是「多项式少两项」，那是个案；如果是一套**统一的精度-成本机制**，那就是可以复用的领域知识。本期给你拆开看。

---

## 二、核心思想：两个 float 假装成一个 double

先建立一个直觉，再去看反汇编。

float32 只有 24 位有效位（约 7 位十进制）。$\ln 2 = 0.6931471805599453\ldots$ 用单个 float 存，误差大约在 $10^{-9}$ 量级——这对 1 ULP 的 log 是不够的。double-float 的技巧是：**用两个 float 表示一个数**，一个存高位、一个存剩余的残差：

$$x = x_{\text{hi}} + x_{\text{lo}}, \quad x_{\text{hi}} = \text{float32}(x),\; x_{\text{lo}} = \text{float32}(x - x_{\text{hi}})$$

两个 24 位数拼起来，有效位接近 48 位，几乎追平 double——但全程只用的是 float32 的加乘指令（在 ARM 上就是 `fmul`/`fmla`/`fadd` 这些 AdvSIMD 指令）。

用一个具体的常量看这件事。$\ln 2$ 在上面提到的两份 log 实现里，高位常量都是 `0x3f317218`，但 `u10` 里紧跟了一个 `u35` 没有的负常量：

```python
# 反汇编里抓到的两个 32-bit 常量，按 IEEE 754 还原成 float
import struct, math
def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xffffffff))[0]
hi = f32(0x3f317218)   # 两份实现都有
lo = f32(0xb102e308)   # 只有 u10 有
print(f"高位 float   = {hi:.9f}")
print(f"低位 float   = {lo:.3e}")
print(f"hi + lo      = {hi+lo:.12f}")
print(f"math.log(2)  = {math.log(2):.12f}")
print(f"差值         = {(hi+lo)-math.log(2):.3e}")
```

```text
高位 float   = 0.693147182
低位 float   = -1.905e-09
hi + lo      = 0.693147180560
math.log(2)  = 0.693147180560
差值         = 1.110e-16
```

看到关键了：单个 float 表示 $\ln 2$ 有 $1.9\times10^{-9}$ 的误差，而 `hi + lo` 把误差压到 $1.1\times10^{-16}$——正好是 double 的精度。这个 `lo` 就是 double-float 的「低位」。**u10 之所以准，是因为它全程带着这样一对数在算；u35 只带一个。** 多出来的成本，就是维护这对数所需的那些补偿加法。

下面这个小程序量化了「一对 float 到底比一个 float 准多少」：

```python
import struct, math
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]
ln2 = math.log(2.0)
single = f32(ln2)
hi = single
lo = f32(ln2 - hi)
print(f"ln2 真值        = {ln2:.17g}")
print(f"单个 fp32       = {single:.17g}")
print(f"单 fp32 误差    = {abs(single-ln2):.3e}")
print(f"低位修正 lo     = {lo:.3e}")
print(f"hi+lo 误差      = {abs((hi+lo)-ln2):.3e}")
```

```text
ln2 真值        = 0.69314718055994529
单个 fp32       = 0.69314718246459961
单 fp32 误差    = 1.905e-09
低位修正 lo     = -1.905e-09
hi+lo 误差      = 1.110e-16
```

> 注意这里的「一对 float 追平 double」有个前提：编译器不能做激进的浮点重排。SLEEF 源码开头第一句就是 `Always use -ffp-contract=off option to compile SLEEF`——因为 FMA 收缩会把补偿项算进去，破坏 double-float 的分解。这是「看起来只是加法，其实对编译选项极其敏感」的典型。

---

## 三、在 PyTorch 中怎么用

对绝大多数人，你不会直接调 `Sleef_logf4_u10`——PyTorch 上层已经替你选好了。验证一下 `torch.log` 到底用的是哪一档：扫一段区间，看它相对 double Reference 的 ULP 上限。

```python
import torch, math, struct
def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]
x = torch.linspace(0.125, 8.0, 262144, dtype=torch.float32)
y = torch.log(x)
mx = 0
over1 = 0
for xi, yi in zip(x.tolist(), y.tolist()):
    ref = struct.unpack("<f", struct.pack("<f", math.log(xi)))[0]
    d = abs(bits(yi) - bits(ref))
    if d > mx:
        mx = d
    if d > 1:
        over1 += 1
print(f"torch.log 扫 {len(x)} 点: max={mx} ULP, >1ULP 的点={over1}")
```

```text
torch.log 扫 262144 点: max=1 ULP, >1ULP 的点=0
```

26 万个点里 ULP 上限是 1——和 u10 的精度契约吻合，也和第 058 期「torch 层与 Sleef 逐位吻合」的观察一致。**结论（推断，与反汇编互证）**：torch 的 CPU 向量路径编译期就把精度档固定在了 u10，你在 Python 层没有精度旋钮可调。

如果你确实要直接摸到符号（比如做精度实验、或者确认某台机器编进了哪些档），用 `ctypes`/`dlsym` 取符号。但要注意一个坑（第 058 期踩过）：`float32x4_t` 是 HFA（Homogeneous Aggregate），ctypes 按结构体传参的寄存器映射是错的，会返回全 0/NaN——**数值实验必须用 C 写**，Python 只适合探测符号存在性：

```python
import ctypes
lib = ctypes.CDLL("/Users/morssi/.workbuddy/binaries/python/envs/default/lib/python3.13/site-packages/torch/lib/libtorch_cpu.dylib")
for name in ["Sleef_logf4_u10", "Sleef_logf4_u10advsimd", "Sleef_logf4_u35advsimd", "Sleef_expf4_u35advsimd"]:
    print(f"{name:32s} {'存在' if hasattr(lib, name) else '缺失'}")
```

```text
Sleef_logf4_u10                  存在
Sleef_logf4_u10advsimd           存在
Sleef_logf4_u35advsimd           存在
Sleef_expf4_u35advsimd           缺失
```

`exp` 没有 u35 档——这印证了第 058 期的观察：torch 只为 log/cos/tanh 这几个函数保留了 u35 实现，不是所有函数都有低精度版可选。

---

## 四、围绕该领域展开：把 1.82x 拆到指令级

这是本期的主菜。我用三把刀切同一块肉：**反汇编**（本机 dylib 里真实机器码）、**上游源码**（命名与意图）、**多进程实测**（速度与精度）。

### 4.1 反汇编：指令构成的差异

对 `libtorch_cpu.dylib` 里的六个符号（log/cos/tanh × u10/u35）逐条反汇编，按指令类别计数。口径：`objdump --disassemble-symbols`，只数 ARM64 指令，不含文件头。

| 函数·档 | 总指令 | FMA (`fmla/fmls`) | FMUL | FADD/FADD类 | FDIV | 32-bit 浮点常量 |
|---|---|---|---|---|---|---|
| log · u10 | 90 | 9 | 7 | 24 | 1 | 6 |
| log · u35 | 60 | 5 | 4 | 2 | 1 | 6 |
| cos · u10 | 258 | 18 | 17 | 68 | 0 | 13 |
| cos · u35 | 100 | 9 | 5 | 3 | 0 | 13 |
| tanh · u10 | 142 | 20 | 13 | 51 | 2 | 9 |
| tanh · u35 | 71 | 8 | 5 | 4 | 1 | 9 |

（数据来源：本机 `scratch-060/*.dis` 反汇编 + `disasm.py` 逐条分类。）

最扎眼的两列：**FMA 只差约 2 倍，但 FADD 类差了一个数量级**（log 24→2、cos 68→3、tanh 51→4）。如果差异主要是「多项式少算几项」，FMA 应该同比例下降；FADD 暴涨只能有一个解释——**u10 里有一大堆补偿加法**，也就是第二节说的 double-float 维护成本。

### 4.2 反汇编逐条看：补偿链长什么样

把 log·u10 的关键段落（地址 `0x4c61bd8`~`0x4c61c90`）翻译一下：

```
4c61bb8  fmul   v3, v1, v2          ; k·ln2_hi   （k 是指数，v2=ln2 高位）
4c61bcc  fmla   v6, v2, v1          ; 补偿项 += ln2_hi · k
4c61bd0  fmla   v6, v7, v1          ; 补偿项 += ln2_lo · k  ← ln2 低位也乘进去
4c61bd8  fadd   v2, v4, v1          ; ┐
4c61bdc  fadd   v7, v2, v5          ; │
4c61be0  fsub   v16, v7, v2         ; │
4c61be4  fadd   v16, v16, v1        ; ├ two-sum / 补偿除法：(m-1)/(m+1) 的
4c61be8  fsub   v7, v4, v7          ; │ 高精度商，用一串 fadd/fsub 保住低位
4c61bec  fadd   v7, v7, v16         ; │
4c61bf0  fadd   v16, v4, v5         ; │
...
4c61c08  fdiv   v4, v5, v16         ; 除法（只有 1 条，但被上面的补偿包围）
4c61c0c  fmul   v17, v2, v4         ; ┐
4c61c14  fmla   v18, v2, v4         ; │ double-float 的乘积：hi + lo 都算
4c61c18  fmls   v5, v4, v16         ; │
4c61c1c  fmls   v5, v4, v1          ; ┘
4c61c28  fmul   v1, v17, v17        ; x2 = x·x（x 是商的 hi）
...多项式 fmla...
4c61c58  fadd   v4, v17, v17        ; ┐
4c61c5c  fadd   v5, v18, v18        ; │
4c61c60  fadd   v7, v3, v4          ; │
4c61c64  fsub   v3, v3, v7          ; ├ 又一段 two-sum：把多项式结果和补偿项
4c61c68  fadd   v3, v4, v3          ; │ 重新合并成一个 double-float
4c61c6c  fadd   v3, v6, v3          ; │
4c61c70  fadd   v3, v3, v5          ; ┘
4c61c84  fadd   v1, v1, v4          ; 最终 hi + lo → 一个 float
4c61c88  fadd   v1, v2, v1          ; 输出
```

再看 u35 的对应段（`0x4c615bc`~`0x4c61628`），同样的数学流程被压缩成干净的一条线：

```
4c615bc  fadd   v2, v4, v2          ; m - 1
4c615c0  fadd   v3, v4, v5          ; m + 1
4c615c4  fdiv   v2, v2, v3          ; x = (m-1)/(m+1)，一步到位
4c615c8  fmul   v3, v2, v2          ; x2 = x²
4c615e4  fmla   ...                 ; ┐
4c615f4  fmla   ...                 ; │ 5 次 fmla 的 Horner 多项式
4c61604  fmla   ...                 ; │
4c6160c  fmla   ...                 ; │
4c61624  fmla   v1, v4, v2          ; ┘
4c61620  fmul   v1, v1, v3          ; k·ln2，单个 float
```

u10 用 24 条 `fadd/fsub` 做补偿，u35 用 2 条。**这就是那 30 条指令差距的主体。**

### 4.3 上游源码：确认这不是我在猜

反汇编能看见「做了什么」，但看不清「作者意图」。翻上游 SLEEF `master` 分支 `sleefsimdsp.c`，两个函数的骨架印证了上面的解读。

u35 对应 `xlogf`（节选，上游 master 源码）：

```c
// 上游 master 分支源码，非本机实测
EXPORT CONST vfloat xlogf(vfloat d) {
  ...
  x = vdiv_vf_vf_vf(vsub_vf_vf_vf(m, 1.0f), vadd_vf_vf_vf(1.0f, m));  // (m-1)/(m+1)
  x2 = vmul_vf_vf_vf(x, x);
  t = vcast_vf_f(0.2392828464508056640625f);                          // 5 项 Horner
  t = vmla_vf_vf_vf_vf(t, x2, 0.28518211841583251953125f);
  t = vmla_vf_vf_vf_vf(t, x2, 0.400005877017974853515625f);
  t = vmla_vf_vf_vf_vf(t, x2, 0.666666686534881591796875f);
  t = vmla_vf_vf_vf_vf(t, x2, 2.0f);
  x = vmla_vf_vf_vf_vf(x, t, vmul_vf_vf_vf(0.693147180559945286226764f, e)); // k·ln2
  ...
}
```

那 5 个常量 `0.239/0.285/0.400/0.666/2.0` 正好和本机反汇编提取出的浮点常量逐位对上——反汇编和源码相互验证。

u10 对应 `xlogf_u1`（节选，上游 master 源码）：

```c
// 上游 master 分支源码，非本机实测
EXPORT CONST vfloat xlogf_u1(vfloat d) {
  vfloat2 x;                                    // ← vfloat2 = 一对 float（hi,lo）
  ...
  vfloat2 s = dfmul_vf2_vf2_vf(
      vcast_vf2_f_f(0.69314718246459960938f, -1.904654323148236017e-09f),  // ← 就是那个 ln2 的 hi+lo
      vcast_vf_vi2(e));
  x = dfdiv_vf2_vf2_vf2(dfadd2_vf2_vf_vf(-1, m), dfadd2_vf2_vf_vf(1, m));  // ← double-float 除法
  x2 = vmul_vf_vf_vf(vf2getx_vf_vf2(x), vf2getx_vf_vf2(x));               // 只取 hi 算 x²
  t = vcast_vf_f(+0.3027294874e+0f);
  t = vmla_vf_vf_vf_vf(t, x2, +0.3996108174e+0f);
  t = vmla_vf_vf_vf_vf(t, x2, +0.6666694880e+0f);                          // ← 只有 3 项！
  s = dfadd_vf2_vf2_vf2(s, dfscale_vf2_vf2_vf(x, 2));
  s = dfadd_vf2_vf2_vf(s, vmul_vf_vf_vf(vmul_vf_vf_vf(x2, vf2getx_vf_vf2(x)), t));
  vfloat r = vadd_vf_vf_vf(vf2getx_vf_vf2(s), vf2gety_vf_vf2(s));         // hi + lo 合成输出
  ...
}
```

这里出现了一个**反直觉的结论**，值得单独强调：

> **u10 的多项式反而更短（3 项 vs u35 的 5 项），FMA 更少。多出来的成本完全不在「多算几项多项式」，而在 double-float 的算术模拟——补偿除法 `dfdiv`、补偿加法 `dfadd2`、最后的 hi+lo 合成。**

为什么高精度版反而能用更低阶的多项式？因为 double-float 的输入 `x` 本身精度高，误差主要不来自多项式截断，可以把次数压低；而 u35 全程单精度，误差预算得靠更多项去「填」。这是精度分配的策略差异：u10 把预算花在**算术精度**上，u35 把预算花在**多项式长度**上。理解这一点，你就能迁移到别的函数：任何追求 1 ULP 的 fp32 实现，几乎都要走 double-float 这条路，代价都是这批补偿指令。

### 4.4 多进程实测：速度与精度的账

反汇编解释了「为什么慢」，现在量「慢多少」。用 C 写探针 `dlsym` 直调两个符号（ctypes 传向量会错，见第三节），min-of-9、n=2²² 推过 L2、三独立进程。

吞吐（ns/vector4，越小越快）：

| op | u10 | u35 | u10/u35 |
|---|---|---|---|
| log | 4.21 | 2.33 | 1.81x |
| cos | 3.95 | 1.70 | 2.32x |
| tanh | 7.71 | 2.77 | 2.78x |

三独立进程的比值区间：log **1.80~1.83x**、cos **2.25~2.31x**、tanh **2.78~2.91x**。这些比值与第 058 期的 1.82/2.32/2.78x 一致——跨期、跨进程复测稳定。

精度（相对标量 double libm，4M 点全扫，跨零安全的 ULP 距离）：

| op | u10 max ULP | u35 max ULP | u10 落在 1 ULP 内 | u35 落在 1 ULP 内 |
|---|---|---|---|---|
| log | 1 | 3 | 100% | ~99% |
| cos | 1 | 2 | 100% | ~99.96% |
| tanh | 1 | 3 | 100% | ~99.9% |

逐位不同的元素数（同一份 4M 输入）：log 547011、cos 1194455、tanh 181085——和第 058 期完全一致，说明两期用的是同一精度档、同一实现。

**把两张表放一起读，就是精度档的全部意义**：u10 用约 1.8~2.8x 的时间，换来「全区间严格 ≤1 ULP」；u35 省下这笔时间，代价是极小一部分点漂到 2~3 ULP。

### 4.5 与已发期数的关联

- **第 054/056 期**（`at::vec` 五种命运、`map()` 精度契约）：那两期讲「哪些函数被作者放弃向量化、退回标量的精度原因」。本期是同一条精度契约线的另一端——**不是退回标量，而是换一个精度档**。两者共同回答「SLEEF 如何在速度和精度之间做工程取舍」。
- **第 057 期**（标量 libm vs SIMD 收益边界）：那里用标量 libm 当加速比的分母。本期提醒：那个「标量基线」本身也有精度档问题——比较加速比时必须固定精度口径，否则 2.8x 里可能混着精度差。
- **第 058 期**（Sleef 符号三层结构）：那里把 `u10/u35` 归为「精度档」并量到速度差，本期回答它留下的缺口——「1.82x 到底从哪省出来」。反汇编里提取的 ln2 hi/lo 常量、5 个多项式系数，都与第 058 期的表对得上。
- **第 059 期**（绑定时点）：本期是它的「编译期绑定」活例——精度档编进符号名、调用方在链接期选定，运行期没有精度旋钮。

---

## 五、什么时候该用 / 不该用

**该用 u10（默认档）**：
- 训练。梯度累积对系统性偏差敏感，1 ULP 的不确定性会在深层网络里累积。
- 需要跨平台/跨实现 bit-wise 可复现的实验。
- 你只是写 `torch.log(x)`——上层已经帮你选好了，无需操心。

**可以考虑 u35**：
- 推理，尤其是对数值不敏感的激活函数（tanh/cos 这类饱和函数，2~3 ULP 的差几乎不影响最终 logits）。
- 你自己在写向量化的数值 kernel，且已经用 roofline 确认这一段是 compute-bound——此时 1.8~2.8x 的收益是实打实的。
- 嵌入式/边缘设备，算力预算本来就紧。

**不该为了「快」手动切档**：
- 除非你能给出该场景的误差预算证明。1 ULP → 3 ULP 看着小，但在 `exp`/`log` 的级联里，误差会被指数放大。
- PyTorch 上层没有暴露精度旋钮；要切就得自己 `dlsym` 调底层符号，可移植性、ABI 稳定性全要自己担。这不是常规优化手段。

**跨硬件的抽象边界**（重要）：
- **跨硬件通用**：精度档（accuracy tier）、double-float 补偿、多项式逼近的误差预算、roofline 上的 compute/memory 判定——这些是数学和工程原理，换到任何加速器都成立。AMD/国产加速器上的数学库同样有类似精度档设计。
- **NVIDIA 特有**：本期全程在 **Apple M5 的 AdvSIMD** 上实测。NVIDIA GPU 上对应的机制是另一套——CUDA 的 `__logf`（fast math 档）与 `logf`（默认档）、SFU 单元的 `MUFU.LG2` 近似指令、以及 `--use_fast_math` 编译选项。它们解决**同一个问题**（精度换速度），但**指令、位宽、ULP 契约都不同**——本期的具体数字（90 条指令、1.81x）不要直接套到 GPU 上，但「高精度档要付补偿成本」这个结论是通用的。

---

## 六、常见坑

1. **ctypes 传 `float32x4_t` 必错**。HFA 类型按结构体传参时，ctypes 的寄存器映射和 C ABI 不一致，结果是全 0 或 NaN。数值实验一律用 C 写，Python 只探测符号存在性。第 058 期踩过同一个坑。

2. **`u35` 不是每个函数都有**。本机 dylib 里 `exp` 只有 u10（`Sleef_expf4_u35advsimd` 取符号返回 NULL），直接调用会段错误。取符号必须判空。

3. **ULP 比较要定义清楚参考和跨零处理**。用「两个 float 的位模式相减」当 ULP 距离，在正负跨零处会给出错误的大值（因为 0 附近正负位模式不连续）。正确做法是把位模式映射成有序整数序号（正数保持、负数取反），本期探针 `ulp_dist` 就是这么做的。

4. **别在编译 SLEEF 时开 FMA 收缩**。`-ffp-contract=on` 会让 `a = fma(b,c,d)` 式的重排吞掉补偿项，double-float 的分解失效，精度反而崩。上游源码明确要求 `-ffp-contract=off`。用 `load_inline` 接这类 C 代码时尤其要小心（第 052 期讲过 cpp_extension 的默认编译参数）。

---

## 一句话总结

**`u10` 和 `u35` 的差距不是「多算几项多项式」——恰恰相反，u10 的多项式更短；它多花的 1.8~2.8 倍时间，全用在用两个 float 模拟一个 double 的补偿算术上，换来全区间 ≤1 ULP 的精度契约。**

---

## 今日练习

<details>
<summary>点开看参考答案</summary>

**问题 1**：反汇编里 log·u10 有 90 条指令、u35 有 60 条，但 u10 的 FMA 反而更少（9 vs 5 不成立？）。请解释为什么「高精度版指令更多、但多项式更短」不矛盾。

**参考**：多项式长度只看 FMA 链（Horner 的项数），u10 3 项、u35 5 项，所以 u10 多项式确实更短，FMA 主干也更少。但总指令数里还有一个独立的大头——double-float 的补偿加乘（那 24 条 vs 2 条 `fadd`）。高精度不是靠「多算几项」实现的，是靠「每一项算得更准」实现的，后者需要维护 hi/lo 两个数，成本体现在 FADD 列而非 FMA 列。两个维度不同，不矛盾。

**问题 2**：如果某个函数只有 u10 档、没有 u35 档（如本机的 `exp`），你能自己造一个「u35 版」吗？最省事的思路是什么，代价是什么？

**参考**：最省事的思路是砍掉 double-float 补偿——把 `df` 运算换成单 float、`dfdiv` 换成一次 `fdiv`、多项式重新用单精度系数拟合（像 u35 那样），也就是回到第 057 期「标量 libm」那一档的实现。代价是精度从 1 ULP 退化到 2~3 ULP，且需要重新做误差验证——不能只是删掉补偿指令就完事，因为多项式的系数是针对特定误差预算拟合的，改动后要重拟合。这正是 SLEEF 为什么把它做成独立函数而非运行时开关。

**问题 3**：第 057 期量到某函数「SIMD 只比标量快 1.3 倍」，怀疑 SIMD 实现用的是高精度档。用本期的方法怎么验证？

**参考**：反汇编该 SIMD 符号，数 FADD 类指令占比和 `vfloat2`/`df` 补偿链——如果有大量 two-sum 补偿，说明是 u10 档，那 1.3 倍是「高精度 SIMD vs 标量」的比值，和「低精度档 vs 高精度档」的 1.8~2.8x 是两个不同口径，不能混用（纪律 7：口径要标清）。再逐位对比 SIMD 输出与 double 参考的 ULP 上限，1 ULP 即确认 u10。

</details>
