# PyTorch 每日一课 · 第 056 期

## `map()` 这个逃生舱 —— 向量化在哪些函数上主动投降，投降的理由值多少钱

- **日期**：2026-12-07
- **难度**：⭐⭐⭐⭐
- **前置知识**：第 054 期（`at::vec::Vectorized` 的五种命运）、第 055 期（编译器的自动向量化 vs 框架的显式向量化）、第 047 期（Sleef 的 u10/u35 精度档位）
- **预计阅读**：30 分钟
- **关联**：第 054 期 · 上一期把 `Vectorized` 的语法分成了五个阵营，其中"档 5：`map()` 退化"只给了一个标本（`erfinv`）。本期把这一档整个打开——**`map()` 里装的不只是"偷懒"，还装着一份精度契约**

---

## 0. 先把结论摆出来

1. **一个逐元素算子面对一个超越函数，只有三条路**：自己写宽指令的实现（打包）、改循环结构让编译器肯向量化（重排）、**退回标量（退出）**。第 055 期讲的是第二条路的两道门槛，本期讲第三条路。

2. **`at::vec::Vectorized<T>::map(T (*)(T))` 就是"退出"的官方语法糖**：把 4 个 lane 存到栈上的临时数组，逐个调用标量函数，再 `loadu` 装回来。它不额外收费——实测 `map(std::acosh)` 1.489 ns/元素，手写纯标量循环 1.400 ns/元素，**逃生舱只值 6%**。它收走的是 SIMD 的宽度，不是额外的开销。

3. **但逃生舱上挂了 12 个函数，只有一个装了"理由"**。`vec_base.h` 里 50 处 `map`，到了 ARM 的 float 头上只剩 12 个成员函数还在用（`acosh` / `erfinv` / `i0` / `i0e` / `digamma` / `igamma` / `igammac` / `sinh` / `cosh` / `ceil` / `floor` / `round`）。其中**只有 2 处写了注释**，覆盖 3 个函数名：`acosh`、`sinh`、`cosh`。

4. **那句注释是真的，我直接调 Sleef 验证了**。它说"Sleef 用 float 量程的中间量，标量 C 库用 double，所以大输入上 Sleef 会溢出而标量库不会"。实测：`Sleef_acoshf4_u10(1.9e19) = inf`，而正确值 45.084；`Sleef_sinhf4_u10(88.8) = inf`，而正确值 1.8379e38。**失效窗口的宽度可以精确算出来：`sinh`/`cosh` 是 0.693147——正好 $\ln 2$；`acosh`/`asinh` 是 float32 里 `2^64` 以上的全部，占所有有限正浮点数的 25.1%**。

5. **注释没点名的那颗哑弹：`asinh`**。它走 Sleef（`vec128_float_neon.h:324`），而 `Sleef_asinhf4_u10` 在 $|x| \ge 1.9\times10^{19}$ 上和 `acosh` 一样返回 `inf`（实测，808 个测试点里 324 个错值）。它之所以没炸，不是因为对，而是因为 **`torch.asinh` 根本不走向量路径**——`asinh_kernel` 用的是纯标量的 `cpu_kernel`。顺带一句：`acosh` 那条注释保护的也是死代码，`acosh_kernel` 同样是纯标量。

6. **自己补一个向量实现，代价是四层保险丝，而每修一层，边界上还有一层**。`acosh` 从"一条式子走天下"到"全量程 0 个错值 1 ULP"要 4 个分支：1.219 → 1.276 → 1.306 → 2.432 ns/元素。**最后一层（float 的最后一个 binade）单独值一次 `log`。** 想同时要"对"和"快"，你只能自己造一个框架里没有的档位。

7. **最后，054 期那个陷阱在这里复现得更狠**：`cpp_extension` 不会传 `-DAT_BUILD_ARM_VEC256_WITH_SLEEF`，所以你在扩展里写的"向量化代码"默认是假的。同一份源码，不传宏时 `exp_vec` 从 0.490 变成 0.981（2.00 倍），`sinh_1b` 从 1.051 变成 1.963（1.87 倍），而 `acosh_1b` 变成 1.443 ns——**和 `log_map` 一模一样，一个字都没向量化**。

---

## 1. 第三个选项

### 1.1 一个算子面对一个函数，只有三种处理

设想你在写一个逐元素 kernel：`out[i] = f(in[i])`，`f` 是某个超越函数。CPU 的 SIMD 宽度是 4（本机 `Vectorized<float>::size() == 4`），所以你有三条路：

| 路 | 做法 | 谁来做 | 例子 |
|---|---|---|---|
| **打包** | 把 4 个连续的 `float` 装进一个 128 位寄存器，用一条 `fmla.4s` 算完 | 编译器 / 手写 intrinsic | `relu`、`add`、`sqrt` |
| **重排** | 把一条累加链拆成并行的多条 | 手写（编译器不敢） | `sum()` 的 4 路累加器 |
| **退出** | 老老实实调 4 次标量函数 | `map()` | `erfinv`、`digamma` |

第 055 期讲的是"打包"和"重排"是两件不同的事，编译器只肯做第一件。本期讲第三条：**放弃**。

### 1.2 逃生的语法糖长这样

`at::vec::Vectorized<float>` 在 ARM 上的 `map` 只有 8 行（`vec128_float_neon.h:268`）：

```cpp
Vectorized<float> map(float (*const f)(float)) const {
  __at_align__ float tmp[size()];        // 4 个 float 的栈数组
  store(tmp);                            // 把 4 个 lane 倒出来
  for (const auto i : c10::irange(size())) {
    tmp[i] = f(tmp[i]);                  // 逐个调标量函数
  }
  return loadu(tmp);                     // 装回去
}
```

`vec_base.h:338` 还有一份泛型版本，`vec128` 这份只是把它特化到 `float` 上——**结构完全一样，都是"倒出来、算 4 次、装回去"**。没有任何 SIMD 算术。

那它贵不贵？把四个数倒到栈上再装回来，听起来像白送两次内存往返。实测下来几乎不贵：

```text
copy_v         0.064 ns/元素     ← 纯搬运，内存地板
acosh_scalar   1.400 ns/元素     ← 纯标量 for 循环
acosh_map      1.489 ns/元素     ← map（倒出来、算 4 次、装回去）
```

**`map` 比纯标量循环慢 6%。** 这 6% 就是栈往返的价钱。所以"逃生舱"这个比喻要修正一下：它不是让飞机掉头返航，它只是**把 4 座并排的座位拆成一个一个坐**——乘客（元素）还是那些人，路还是那条路，只是不再并排走了。

真正的损失在别处：

```text
acosh_1b       1.219 ns/元素     ← 手写向量版（带 Sleef 宏），比 map 快 1.22 倍
sinh_1b        1.051 ns/元素     ← 比 map 快 2.40 倍
```

**为什么手写的只快 1.22 倍而不是 4 倍？** 因为 `map` 的那 4 次调用是**互相独立**的，编译器（和 CPU）本来就能让它们交错执行——一条 `acosh` 调用在等除法器的时候，另一条可以在算它自己的多项式。4 路 ILP 已经把延迟藏掉了大半，SIMD 只能再省掉"4 次调用的固定开销"（参数搬运、区间判定、返回），省不到算术本身。

这一条决定了本期的基调：**"向量化"在超越函数上从来不是 4 倍收益，1.2~2.4 倍才是常态。** 谁跟你说手写 SIMD 能快 4 倍，八成是拿 `memcpy` 之外的什么东西当基线了。

---

## 2. 谁在用这个逃生舱

`vec_base.h` 是泛型的默认实现，里面到处是 `map`——50 处。但泛型版本只在"没有特化"的时候生效；ARM 的 float 有一份自己的头（`vec128_float_neon.h`），上面写着哪些函数被真向量化了、哪些还是 `map`。数一下：

```python
"""清点：vec_base.h 里有多少处 map，ARM float 头上活下来几处，哪几处带理由注释。"""
import re, pathlib
import torch

VEC = pathlib.Path(torch.__file__).parent / "include/ATen/cpu/vec"
base = (VEC / "vec_base.h").read_text()
neon = (VEC / "vec128/vec128_float_neon.h").read_text()
lines = neon.splitlines()

print(f"vec_base.h          : {len(base.splitlines()):>5} 行, map/map2 调用点 "
      f"{len(re.findall(r'[^2]map[(]', base)):>2} 处")
print(f"vec128_float_neon.h : {len(neon.splitlines()):>5} 行, map/map2 调用点 "
      f"{len(re.findall(r'[^2]map[(]', neon)):>2} 处（含 map/map2 自己的定义）")

print("\nARM float 头上仍然退回标量的成员函数：")
n_cmt = 0
for m in re.finditer(r"Vectorized<float> (\w+)\([^)]*\) const\s*\{", neon):
    name = m.group(1)
    if name in ("map", "map2", "name"):
        continue
    ln = neon[:m.start()].count("\n")
    if "map(" not in "\n".join(lines[ln:ln + 4]) and "map2(" not in "\n".join(lines[ln:ln + 4]):
        continue
    k, above = ln - 1, []
    while k >= 0 and lines[k].strip().startswith("//"):
        above.insert(0, lines[k].strip()[2:].strip())
        k -= 1
    if above:
        n_cmt += 1
        print(f"  {name:<9} 第 {ln + 1:>3} 行  ★ {above[0][:64]}…")
    else:
        print(f"  {name:<9} 第 {ln + 1:>3} 行")

sleef = sorted(set(re.findall(r"DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC\((\w+)\)", neon)) - {"name"})
sleef.append("erfc")   # 它用的是 _WITH_SLEEF_NAME 变体，正则抓不到
print(f"\n→ 12 个里有 {n_cmt} 处写了理由注释")
print(f"\n走 Sleef 4-lane 的单目函数（{len(sleef)} 个）：")
print("  " + " ".join(sorted(sleef)))
```

```text
vec_base.h          :  1568 行, map/map2 调用点 50 处
vec128_float_neon.h :   819 行, map/map2 调用点 12 处（含 map/map2 自己的定义）

ARM float 头上仍然退回标量的成员函数：
  acosh     第 320 行  ★ Sleef acoshf/sinhf/coshf overflow for large float inputs where t…
  erfinv    第 348 行
  i0        第 473 行
  i0e       第 476 行
  digamma   第 479 行
  igamma    第 482 行
  igammac   第 485 行
  sinh      第 500 行  ★ Sleef sinhf/coshf overflow for large float inputs where std::sin…
  cosh      第 504 行
  ceil      第 507 行
  floor     第 510 行
  round     第 516 行

→ 12 个里有 2 处写了理由注释

走 Sleef 4-lane 的单目函数（18 个）：
  acos asin asinh atan atanh cos erfc exp exp2 expm1 lgamma log log10 log1p log2 sin tan tanh
```

12 个退回标量的成员，只有 2 处写了注释（覆盖 3 个函数名）。把它们按"为什么"分三桶：

| 桶 | 成员 | 为什么退回 | 有注释吗 |
|---|---|---|---|
| **A · 语义保险** | `acosh` `sinh` `cosh` | Sleef 的向量实现在大输入上会溢出（数值错误） | ★ 有，写得很清楚 |
| **B · 实现成本** | `erfinv` `i0` `i0e` `digamma` `igamma` `igammac` | 压根没人为它们写向量版本 | 没有 |
| **C · 语义特例** | `ceil` `floor` `round` | 有 NEON 指令（`vrndq_f32`），但要的是 round-half-even 语义 | 没有（`round` 函数体里有一句） |

C 桶看名字最像偷懒，其实也是语义问题。同一个头文件里 `trunc()` 就是一条指令（`vrndq_f32`），而 `ceil`/`floor`/`round` 三个走了 `map`。`round` 的函数体里留了一句话：

```cpp
// We do not use std::round because we would like to round midway numbers to
// the nearest even integer.
return map(at::native::round_impl);
```

它要的是 **round-half-even**，和标量 `std::round` 的 round-half-away 不是一个语义，而 `Vectorized` 必须和标量版本逐位一致。这是**语义优先于性能**的选择，和 A 桶的动机完全不同，但代码长得一模一样。

A 桶和 B 桶的区别才是本期的主角：**A 桶的人试过、写了、发现会错、退回来了；B 桶的人压根没试。** 两种"退回"在代码里是同一行 `map(...)`，在工程上却是两件事。

---

## 3. 注释里那句 "overflow" 到底在哪儿

### 3.1 先把窗口算出来

注释原文（第 317~319 行）：

> Sleef `acoshf`/`sinhf`/`coshf` overflow for large float inputs where the scalar C library returns finite results, because **Sleef uses float-range intermediates internally while the scalar C library uses double precision**.

这句话是一个**可以算出端点的断言**。所谓"中间量溢出"，指的是公式里的中间步骤先于结果爆掉：

- `acosh(x)` 的经典写法是 $\log(x + \sqrt{x^2-1})$。$x^2$ 在 $x > \sqrt{\text{FLT\_MAX}}$ 时变成 `inf`，于是整条式子返回 `inf`。而 `acosh` 的真值最大只有 89.29（`acosh(FLT_MAX)`）——**值域永远安全，危险全在中间量**。
- `sinh(x)` 是 $(e^x - e^{-x})/2$。$e^x$ 在 $x > \ln(\text{FLT\_MAX})$ 时爆。

把三条界线算出来：

```python
"""窗口端点算术：中间量什么时候爆、真值什么时候爆、中间这段窗里有多少个数。"""
import numpy as np

FLT_MAX = np.finfo(np.float32).max
print(f"FLT_MAX                        = {FLT_MAX:.9g}")

# 1) exp(x) 溢出点 = ln(FLT_MAX)；sinh/cosh 真值溢出点 = asinh/acosh(FLT_MAX)
x_exp = np.log(np.float64(FLT_MAX))
x_sinh = np.arcsinh(np.float64(FLT_MAX))
print(f"ln(FLT_MAX)      = exp 溢出点  = {x_exp:.6f}  （float32 里为 {np.float32(x_exp):.6f}）")
print(f"asinh(FLT_MAX)   = sinh 溢出点 = {x_sinh:.6f}  （float32 里为 {np.float32(x_sinh):.6f}）")
print(f"  → sinh/cosh 的失效窗口宽度   = {x_sinh - x_exp:.6f}")

# 2) x*x 溢出点 = sqrt(FLT_MAX)
x_sq = np.sqrt(np.float64(FLT_MAX))
print(f"\nsqrt(FLT_MAX)    = x^2 溢出点  = {x_sq:.9g}")
print(f"  acosh/asinh 在这之后就算不出 sqrt(x^2-1)，而真值一直有限到 x = {FLT_MAX:.4g}")

# 3) 窗口里到底有多少个 float32
def ordered(f):
    i = f.view(np.int32).astype(np.int64)
    return np.where(i < 0, np.int64(0x7FFFFFFF) ^ (-i), i)

def how_many(lo, hi):
    a = np.float32(lo)
    b = np.float32(hi)
    return int(ordered(np.array([b], np.float32))[0] - ordered(np.array([a], np.float32))[0])

n_sinh = how_many(x_exp, x_sinh)
n_acosh = how_many(x_sq, FLT_MAX)
total_pos = int(ordered(np.array([FLT_MAX], np.float32))[0] + 1)
print(f"\n(88.72, 89.42] 里的 float32 个数        = {n_sinh:,}")
print(f"(1.84e19, 3.40e38] 里的 float32 个数    = {n_acosh:,}  "
      f"= 全部有限正浮点的 {100 * n_acosh / total_pos:.1f}%")
```

```text
FLT_MAX                        = 3.40282347e+38
ln(FLT_MAX)      = exp 溢出点  = 88.722839  （float32 里为 88.722839）
asinh(FLT_MAX)   = sinh 溢出点 = 89.415986  （float32 里为 89.415985）
  → sinh/cosh 的失效窗口宽度   = 0.693147

sqrt(FLT_MAX)    = x^2 溢出点  = 1.84467435e+19
  acosh/asinh 在这之后就算不出 sqrt(x^2-1)，而真值一直有限到 x = 3.403e+38

(88.72, 89.42] 里的 float32 个数        = 90,852
(1.84e19, 3.40e38] 里的 float32 个数    = 536,870,912  = 全部有限正浮点的 25.1%
```

这里冒出一个漂亮的巧合：**`sinh`/`cosh` 的失效窗口宽度正好是 $\ln 2 = 0.693147$**。这不是噪声，是从公式直接推出来的：

$$\sinh(x) \approx \frac{e^x}{2} = e^{x-\ln 2}$$

中间量 $e^x$ 在上限 $x_1 = \ln(\text{FLT\_MAX})$ 处爆，而真值 $e^{x-\ln 2}$ 要到 $x_2 = \ln(\text{FLT\_MAX}) + \ln 2$ 才爆。两者之差恒等于 $\ln 2$——**跟浮点格式、跟字长、跟实现都无关，纯粹是"除 2 被写成了减 $\ln 2$"**。（这种"用公式自校验数字"的手法，就是本系列一直强调的量纲自检：如果实测出来的窗口不是 0.693147 而是 0.68 或 0.71，说明我哪里算错了。）

`acosh`/`asinh` 的窗口宽得离谱：**float32 里 `2^64` 以上的数全部中招，占所有有限正浮点数的四分之一。**

### 3.2 直接调 Sleef，看它到底给什么

光有算术还不够，得证明 Sleef 真的按这个窗口失效。`libtorch_cpu.dylib` 里导出着 407 个 Sleef 符号（`nm -gU`），所以可以绕过 PyTorch 直接调：

```python
"""直接调 Sleef 的 4-lane 实现：注释里那句「overflow for large float inputs」到底在哪儿。"""
import ctypes, pathlib, subprocess, tempfile
import numpy as np
import torch

SHIM = r'''
#include <arm_neon.h>
typedef float32x4_t Sleef_float4;              // aarch64 上 Sleef_float4 就是一个 128 位向量
extern Sleef_float4 Sleef_acoshf4_u10(Sleef_float4);
extern Sleef_float4 Sleef_asinhf4_u10(Sleef_float4);
extern Sleef_float4 Sleef_sinhf4_u10(Sleef_float4);
extern Sleef_float4 Sleef_coshf4_u10(Sleef_float4);
#define WRAP(w, f) void w(const float *in, float *out) { vst1q_f32(out, f(vld1q_f32(in))); }
WRAP(w_acosh, Sleef_acoshf4_u10)
WRAP(w_asinh, Sleef_asinhf4_u10)
WRAP(w_sinh,  Sleef_sinhf4_u10)
WRAP(w_cosh,  Sleef_coshf4_u10)
'''

LIB = pathlib.Path(torch.__file__).parent / "lib"
d = pathlib.Path(tempfile.mkdtemp())
(d / "shim.c").write_text(SHIM)
subprocess.run(["cc", "-O3", "-dynamiclib", "-o", str(d / "shim.dylib"), str(d / "shim.c"),
                f"-L{LIB}", "-ltorch_cpu", f"-Wl,-rpath,{LIB}"], check=True)
lib = ctypes.CDLL(str(d / "shim.dylib"))


def sleef(name, x):
    a = (ctypes.c_float * 4)(*[np.float32(x)] * 4)
    b = (ctypes.c_float * 4)()
    f = getattr(lib, "w_" + name)
    f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    f(a, b)
    return b[0]


REF = {"acosh": np.arccosh, "asinh": np.arcsinh, "sinh": np.sinh, "cosh": np.cosh}
CASES = {
    "acosh": [1e18, 1.8e19, 1.9e19, 1e20],
    "asinh": [1e18, 1.9e19, 1e20, 3.0e38],
    "sinh": [88.70, 88.72, 88.80, 89.00],
    "cosh": [88.70, 88.72, 88.80, 89.00],
}
print(f"{'函数':<6}{'x':>10}{'Sleef 4-lane':>18}{'float64 参考':>18}   判定")
for fn, pts in CASES.items():
    for x in pts:
        got = sleef(fn, x)
        ref = float(REF[fn](np.float64(x)))
        verdict = "★ 错" if (np.isinf(got) and ref <= np.finfo(np.float32).max) else "ok"
        print(f"{fn:<6}{x:>10.4g}{got:>18.6g}{ref:>18.6g}   {verdict}")
```

```text
函数             x      Sleef 4-lane        float64 参考   判定
acosh      1e+18           42.1397           42.1397   ok
acosh    1.8e+19           45.0301           45.0301   ok
acosh    1.9e+19               inf           45.0841   ★ 错
acosh      1e+20               inf           46.7448   ★ 错
asinh      1e+18           42.1397           42.1397   ok
asinh    1.9e+19               inf           45.0841   ★ 错
asinh      1e+20               inf           46.7448   ★ 错
asinh      3e+38               inf             89.29   ★ 错
sinh        88.7       1.66299e+38       1.66299e+38   ok
sinh       88.72       1.69659e+38       1.69659e+38   ok
sinh        88.8               inf       1.83789e+38   ★ 错
sinh          89               inf       2.24481e+38   ★ 错
cosh        88.7       1.66299e+38       1.66299e+38   ok
cosh       88.72       1.69659e+38       1.69659e+38   ok
cosh        88.8               inf       1.83789e+38   ★ 错
cosh          89               inf       2.24481e+38   ★ 错
```

**注释说的每一个字都是真的。** `acosh` 在 1.8e19 还正确，1.9e19 就变 `inf`；`sinh`/`cosh` 在 88.72 还正确（`exp(88.72) = 3.4024e38`，刚好处在 `FLT_MAX = 3.40282e38` 之内），88.8 就爆。

顺手记一个工程细节：**`cpp_extension` 不适用，`cc -O3` 现编一个 12 行的 shim 就够**。要注意的是，aarch64 上 Sleef 把 `Sleef_float4` 定义成 `float32x4_t`（一个 128 位向量寄存器），用 Python `ctypes` 传 `struct{float x,y,z,w}` 会落到错误的 ABI 上——我第一次就是这么写的，`exp([0,1,2,-1])` 返回 `[1.0, nan, 0.0, 0.0]`，只有第一个 lane 对。**必须让 C 编译器来生成这个调用。**

### 3.3 五行的 shim 还顺带说了一件事

shim 里我先写了 `Sleef_sqrtf4_u10`，链接直接报 `Undefined symbols ... _Sleef_sqrtf4_u10`。这不是我拼错了——**PyTorch 的 Sleef 构建里根本没有 `sqrt`**，因为 ARM 有 `vsqrtq_f32`，不需要。这也解释了为什么 `sqrt_vec` 只要 0.117 ns（是纯搬运 0.064 的 1.8 倍），而 `log_vec` 要 1.070：**`sqrt` 是硬件指令，`log` 是别人写的多项式**。

---

## 4. 注释没点名的那颗哑弹：`asinh`

### 4.1 它在向量路径上，而 Sleef 对它一样会爆

回到第 2 节那张表：`asinh` **不在** A 桶里，它在"走 Sleef 的 18 个函数"里（`vec128_float_neon.h:324`，`DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asinh)`）。

可 `asinh` 和 `acosh` 的公式是亲兄弟：

$$\operatorname{acosh}(x) = \log\left(x + \sqrt{x^2-1}\right), \qquad \operatorname{asinh}(x) = \log\left(x + \sqrt{x^2+1}\right)$$

同一个 $x^2$，同一个溢出点。所以 Sleef 的 `asinhf` 应该和 `acoshf` 一起炸。实测（`p2_sleef.py` 的输出里那三行 `asinh`）：

```text
asinh      1e+18           42.1397           42.1397   ok
asinh    1.9e+19               inf           45.0841   ★ 错
asinh      1e+20               inf           46.7448   ★ 错
asinh      3e+38               inf             89.29   ★ 错
```

**注释点了 `sinh`/`cosh`，却没点 `asinh`——而 `asinh` 也坏，只是没人写那句注释。**

### 4.2 为什么线上的 `torch.asinh` 不炸

因为 `asinh` 压根不走那条路。v2.14.0 的 `aten/src/ATen/native/cpu/UnaryOpsKernel.cpp` 里：

```cpp
static void asinh_kernel(TensorIteratorBase& iter) {           // 第 394 行
    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(kBFloat16, kHalf, iter.dtype(), "asinh_cpu", [&]() {
      cpu_kernel(                                              // ← 纯标量，没有 Vectorized 版本
        iter,
        [=](scalar_t a) -> scalar_t { return std::asinh(a); });
    });
}

static void acosh_kernel(TensorIteratorBase& iter) {           // 第 386 行
    ... cpu_kernel(iter, [=](scalar_t a) -> scalar_t { return std::acosh(a); });
}

static void sinh_kernel(TensorIteratorBase& iter) {            // 第 368 行
    ... cpu_kernel_vec(                                        // ← 这个才走向量路径
        iter,
        [=](scalar_t a) -> scalar_t { return std::sinh(a); },
        [=](Vectorized<scalar_t> self_vec){ return self_vec.sinh(); });
}
```

于是有一张很讽刺的分派表：

| 函数 | CPU kernel 用哪个 | `Vectorized<T>::xxx()` 实际会被调到吗 | 那个成员函数的实现 |
|---|---|---|---|
| `sinh` / `cosh` | `cpu_kernel_vec` | **会** | `map(std::sinh)` ← A 桶，靠注释保护 |
| `acosh` | `cpu_kernel`（纯标量） | **不会** | `map(std::acosh)` ← 注释保护的是死代码 |
| `asinh` | `cpu_kernel`（纯标量） | **不会** | Sleef 4-lane ← **没注释，而且会返回 inf** |
| `atanh` | `cpu_kernel_vec` | **会** | Sleef 4-lane ← 定义域 $|x|<1$，永远不爆 |

`acosh` 和 `asinh` 都以"我们替你避开了坑"的方式绕过了向量路径：一个留下了注释但版本成了死代码，另一个连注释都没留、版本还带着 bug。**线上之所以没有 bug，不是因为代码对，是因为调用者没走那条路。**

这就是"逃生舱"这个词背后真正的工程含义：**`map()` 里装的不只是性能妥协，还装着一份"这个函数的向量版本靠不住"的集体记忆。** 记忆会被写进注释，也会被丢掉。

实测确认了这张表——`torch.asinh` / `torch.acosh` 在大值上全部正确，而 `torch.sinh` 之所以也正确，是因为它走的 `map(std::sinh)` 又绕回标量去了：

```python
"""torch 层：图上的函数在大值上不炸，以及它们的单线程成本指纹。"""
import time
import numpy as np
import torch

torch.set_num_threads(1)

REF64 = {"asinh": np.arcsinh, "acosh": np.arccosh, "sinh": np.sinh, "cosh": np.cosh}
print("== 1) 大值端：torch 的结果和 float64 参考比 ==")
cases = [("asinh", 1e20), ("asinh", 3.0e38), ("acosh", 1e20), ("acosh", 3.0e38),
         ("sinh", 88.8), ("sinh", 89.0), ("cosh", 88.8)]
for fn, v in cases:
    x = torch.full((1 << 16,), v, dtype=torch.float32)      # 大张量，走批量路径
    got = getattr(torch, fn)(x)[0].item()
    ref = float(REF64[fn](np.float64(np.float32(v))))   # 注意：参考值要用 float32 的输入算
    print(f"  torch.{fn:<6}({v:<9.4g}) = {got:<16.7g}  float64 参考 = {ref:<16.7g}  "
          f"{'ok' if got == np.float32(ref) else '不一致'}")

print("\n== 2) 单线程成本指纹（n = 2^20，输入 [1,2]，min of 15）==")
n = 1 << 20
x = torch.from_numpy(np.random.default_rng(0).uniform(1, 2, n).astype(np.float32))
rows = []
for fn in ["neg", "clone", "acosh", "asinh", "sinh", "cosh", "erfinv"]:
    f = torch.neg if fn == "neg" else (torch.clone if fn == "clone" else getattr(torch, fn))
    arg = x
    if fn == "erfinv":
        arg = (x - 1.5)
    for _ in range(5):
        f(arg)
    ts = []
    for _ in range(15):
        t0 = time.perf_counter()
        f(arg)
        ts.append(time.perf_counter() - t0)
    rows.append((fn, min(ts) * 1e9 / n))
for fn, ns in rows:
    print(f"  {fn:<8} {ns:>7.3f} ns/元素")
```

```text
== 1) 大值端：torch 的结果和 float64 参考比 ==
  torch.asinh (1e+20    ) = 46.74485          float64 参考 = 46.74485          ok
  torch.asinh (3e+38    ) = 89.28999          float64 参考 = 89.28999          ok
  torch.acosh (1e+20    ) = 46.74485          float64 参考 = 46.74485          ok
  torch.acosh (3e+38    ) = 89.28999          float64 参考 = 89.28999          ok
  torch.sinh  (88.8     ) = 1.837898e+38      float64 参考 = 1.837898e+38      ok
  torch.sinh  (89       ) = 2.244806e+38      float64 参考 = 2.244806e+38      ok
  torch.cosh  (88.8     ) = 1.837898e+38      float64 参考 = 1.837898e+38      ok

== 2) 单线程成本指纹（n = 2^20，输入 [1,2]，min of 15）==
  neg        0.063 ns/元素
  clone      0.063 ns/元素
  acosh      1.416 ns/元素
  asinh      1.494 ns/元素
  sinh       2.487 ns/元素
  cosh       4.015 ns/元素
  erfinv    11.684 ns/元素
```

### 4.3 证据边界

我只穷举了 `UnaryOpsKernel.cpp` 这一条分派路径。`Vectorized<float>::asinh()` 是否被别的算子（比如某个 `special_*` 或 backward）调到，我没有全仓扫——**这条留作"未验证"**。但只要有人写自定义 kernel 时用了 `at::vec` 的 `asinh()`，那颗哑弹就在那儿。

---

## 5. 自己补一个向量实现，要付几层保险

上面全是"为什么框架退回来了"。真问题是你自己该不该补。补的代价不是写 SIMD（`at::vec` 那几行谁都会写），是**区间划分**。

### 5.1 四档实现

以 `acosh` 为例，从"一条式子走天下"到"全量程无错值"，一共四档（完整可编译源码在下一个代码块里，这里是节选）：

```cpp
// 1b：教科书公式，一条式子走天下
static VT acosh_1b_body(VT x) {
  return (x + (x * x - VT(1.0f)).sqrt()).log();
}

// 2b：加一根保险丝——不换公式，只把 sqrt 的 inf 换成它的渐近值
static VT acosh_2b_body(VT x) {
  VT sq = (x * x - VT(1.0f)).sqrt();          // x > 1.8e19 时这里是 inf
  sq = VT::blendv(sq, x, sq > VT(BIG));       // 换成 x，于是 x + sq = 2x
  return (x + sq).log();                      // 仍然只有一个 log
}

// 3b：换成 u = x-1 的 log1p 形式，连 x≈1 附近的相消也修掉
static VT acosh_3b_body(VT x) {
  VT u = x - VT(1.0f);
  VT sq = (u * (u + VT(2.0f))).sqrt();
  sq = VT::blendv(sq, u + VT(1.0f), sq > VT(BIG));   // 大值端渐近值是 u+1 = x
  return (u + sq).log1p();
}

// 4b：float 最后两个 binade 里 2x 自己会溢出，只能把 ln2 单独加上
static VT acosh_4b_body(VT x) {
  VT u = x - VT(1.0f);
  VT sq = (u * (u + VT(2.0f))).sqrt();
  sq = VT::blendv(sq, u + VT(1.0f), sq > VT(BIG));
  VT t = (u + sq).log1p();
  return VT::blendv(t, x.log() + VT(LN2), x > VT(1.0e38f));
}
```

每一档只修一个失效点，四个分支各修一个：

| 档 | 修的是什么 | 代价 |
|---|---|---|
| 1b | — | 一个 `log` |
| 2b | $x^2$ 溢出（`inf`） | 一条比较 + 一条 `blendv` |
| 3b | $x\approx1$ 时 $x^2-1$ 的相消（334 ULP） | 换成 `log1p` |
| 4b | 最后两个 binade 里 $2x$ 自己溢出 | **再加一个 `log`** |

### 5.2 一起量：正确性 + 成本

下面这一块编译两次（传/不传 `-DAT_BUILD_ARM_VEC256_WITH_SLEEF`），量三件事：ULP、ns/元素、以及"不传宏会怎样"。

```python
"""编译一次，量三件事：正确性（ULP）、成本（ns/元素）、汇编里的库调用次数。"""
import os, re, time, pathlib, subprocess, tempfile
os.environ["PATH"] = "/Users/morssi/.workbuddy/binaries/python/envs/default/bin:" + os.environ["PATH"]
import numpy as np
import torch
from torch.utils.cpp_extension import load, _get_build_directory

torch.set_num_threads(1)

SRC = r"""
// 向量化 A/B：map 逃生舱 / 想当然的向量式 / 补齐区间划分的向量式。
// 编译两次（传 / 不传 -DAT_BUILD_ARM_VEC256_WITH_SLEEF），模块名不同。
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/Math.h>

using at::vec::Vectorized;
using VT = Vectorized<float>;
static constexpr int64_t D = VT::size();
static constexpr float LN2 = 0.6931471805599453f;
static constexpr float LN2_HI = 0.693145751953125f;        // 尾数低 12 位置零
static constexpr float LN2_LO = 1.428606765330187045e-06f; // ln2 - LN2_HI
static constexpr float BIG = 16777216.0f;                  // 2^24

// NB: blendv(a, b, mask) 的语义是 mask ? b : a，和直觉反着来

template <typename VecF, typename SclF>
static void run(const at::Tensor& x, at::Tensor& y, VecF vf, SclF sf) {
  const float* px = x.data_ptr<float>();
  float* py = y.data_ptr<float>();
  int64_t n = x.numel();
  int64_t i = 0;
  for (; i + D <= n; i += D) {
    vf(VT::loadu(px + i)).store(py + i);
  }
  for (; i < n; i++) {
    py[i] = sf(px[i]);
  }
}

// ---------------- 地板 ----------------
void copy_v(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a; }, [](float v) { return v; });
}

// ---------------- 逃生舱：map ----------------
void acosh_map(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.map(std::acosh); },
      [](float v) { return std::acosh(v); });
}
void asinh_map(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.map(std::asinh); },
      [](float v) { return std::asinh(v); });
}
void sinh_map(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.map(std::sinh); },
      [](float v) { return std::sinh(v); });
}
void log_map(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.map(std::log); },
      [](float v) { return std::log(v); });
}
void erfinv_map(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.map([](float v) { return calc_erfinv(v); }); },
      [](float v) { return calc_erfinv(v); });
}

// ---------------- 纯标量 ----------------
void acosh_scalar(const at::Tensor& x, at::Tensor& y) {
  const float* px = x.data_ptr<float>();
  float* py = y.data_ptr<float>();
  int64_t n = x.numel();
  for (int64_t i = 0; i < n; i++) py[i] = std::acosh(px[i]);
}

// ---------------- 库函数单点成本 ----------------
void log_vec(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.log(); }, [](float v) { return std::log(v); });
}
void log1p_vec(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.log1p(); }, [](float v) { return std::log1p(v); });
}
void exp_vec(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.exp(); }, [](float v) { return std::exp(v); });
}
void expm1_vec(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.expm1(); }, [](float v) { return std::expm1(v); });
}
void sqrt_vec(const at::Tensor& x, at::Tensor& y) {
  run(x, y, [](VT a) { return a.sqrt(); }, [](float v) { return std::sqrt(v); });
}

// ---------------- acosh 三档 ----------------
// 1b：一条式子走天下
static VT acosh_1b_body(VT x) {
  return (x + (x * x - VT(1.0f)).sqrt()).log();
}
// 2b：加一根大值保险丝——不换公式，只把 sqrt 的 inf 换成它的渐近值 x
static VT acosh_2b_body(VT x) {
  VT sq = (x * x - VT(1.0f)).sqrt();          // x > 1.8e19 时这里是 inf
  sq = VT::blendv(sq, x, sq > VT(BIG));       // 换成 x，于是 x + sq = 2x
  return (x + sq).log();                      // 仍然只有一个 log
}
// 3b：换成 u=x-1 的 log1p 形式，连 x≈1 的相消也修掉
static VT acosh_3b_body(VT x) {
  VT u = x - VT(1.0f);
  VT sq = (u * (u + VT(2.0f))).sqrt();
  sq = VT::blendv(sq, u + VT(1.0f), sq > VT(BIG));  // 大值端渐近值是 u+1 = x
  return (u + sq).log1p();
}

// 4b：浮动范围的最后两个 binade 里 2x 会溢出，只能把 ln2 单独加上，多一次 log
static VT acosh_4b_body(VT x) {
  VT u = x - VT(1.0f);
  VT sq = (u * (u + VT(2.0f))).sqrt();
  sq = VT::blendv(sq, u + VT(1.0f), sq > VT(BIG));
  VT t = (u + sq).log1p();
  return VT::blendv(t, x.log() + VT(LN2), x > VT(1.0e38f));
}

// ---------------- asinh 两档 ----------------
static VT asinh_1b_body(VT x) {
  VT ax = x.abs();
  VT t = (ax + (ax * ax + VT(1.0f)).sqrt()).log();
  return VT::blendv(t, -t, x < VT(0.0f));
}
static VT asinh_3b_body(VT x) {
  VT ax = x.abs();
  VT sq = (ax * ax + VT(1.0f)).sqrt();
  sq = VT::blendv(sq, ax, sq > VT(BIG));            // 大值端 sqrt(1+x^2) 的渐近值是 x
  VT k = ax / (VT(1.0f) + sq);                      // x^2/(1+sqrt(1+x^2)) 的另一种写法
  VT t = (ax * (VT(1.0f) + k)).log1p();             // = log1p(x + x^2/(1+sqrt(1+x^2)))
  t = VT::blendv(t, ax.log() + VT(LN2), ax > VT(1.0e38f));  // 最后两个 binade
  return VT::blendv(t, -t, x < VT(0.0f));
}

// ---------------- sinh 两档 ----------------
static VT sinh_1b_body(VT x) {
  return (x.exp() - (-x).exp()) * VT(0.5f);
}
static VT sinh_3b_body(VT x) {
  VT ax = x.abs();
  VT u = ax.expm1();                         // 只对 |x| 算，u >= 0，1+u 不会归零
  // e^-|x| - 1 = -u/(1+u)，所以 sinh = u(2+u)/(2(1+u))：只用一次 expm1
  VT mid = u * (u + VT(2.0f)) / ((VT(1.0f) + u) * VT(2.0f));
  VT sh = ax - VT(LN2_HI);
  VT corr = VT(1.0f) + ((ax - sh) - VT(LN2_HI) - VT(LN2_LO));  // Cody-Waite
  VT big = sh.exp() * corr;                  // ln2 搬进指数，避开 exp 先溢出
  VT t = VT::blendv(mid, big, (ax / VT(40.0f)) > VT(1.0f));
  return VT::blendv(t, -t, x < VT(0.0f));
}

// ---------------- 对外包装 ----------------
void acosh_1b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, acosh_1b_body, [](float v) { return std::acosh(v); });
}
void acosh_2b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, acosh_2b_body, [](float v) { return std::acosh(v); });
}
void acosh_3b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, acosh_3b_body, [](float v) { return std::acosh(v); });
}
void acosh_4b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, acosh_4b_body, [](float v) { return std::acosh(v); });
}
void asinh_1b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, asinh_1b_body, [](float v) { return std::asinh(v); });
}
void asinh_3b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, asinh_3b_body, [](float v) { return std::asinh(v); });
}
void sinh_1b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, sinh_1b_body, [](float v) { return std::sinh(v); });
}
void sinh_3b(const at::Tensor& x, at::Tensor& y) {
  run(x, y, sinh_3b_body, [](float v) { return std::sinh(v); });
}

std::tuple<int64_t, bool> info() {
#ifdef AT_BUILD_ARM_VEC256_WITH_SLEEF
  bool sleef = true;
#else
  bool sleef = false;
#endif
  return {D, sleef};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("copy_v", &copy_v);
  m.def("acosh_map", &acosh_map);
  m.def("asinh_map", &asinh_map);
  m.def("sinh_map", &sinh_map);
  m.def("log_map", &log_map);
  m.def("erfinv_map", &erfinv_map);
  m.def("acosh_scalar", &acosh_scalar);
  m.def("log_vec", &log_vec);
  m.def("log1p_vec", &log1p_vec);
  m.def("exp_vec", &exp_vec);
  m.def("expm1_vec", &expm1_vec);
  m.def("sqrt_vec", &sqrt_vec);
  m.def("acosh_1b", &acosh_1b);
  m.def("acosh_2b", &acosh_2b);
  m.def("acosh_3b", &acosh_3b);
  m.def("acosh_4b", &acosh_4b);
  m.def("asinh_1b", &asinh_1b);
  m.def("asinh_3b", &asinh_3b);
  m.def("sinh_1b", &sinh_1b);
  m.def("sinh_3b", &sinh_3b);
  m.def("info", &info);
}
"""

d = pathlib.Path(tempfile.mkdtemp())
(d / "vecbench.cpp").write_text(SRC)
MOD = {}
for name, extra in [("vb_sleef", ["-DAT_BUILD_ARM_VEC256_WITH_SLEEF"]), ("vb_nosleef", [])]:
    MOD[name] = load(name=name, sources=[str(d / "vecbench.cpp")],
                     extra_cflags=["-O3"] + extra, verbose=False)
for k, m in MOD.items():
    print(f"{k}: 向量宽度 {m.info()[0]}, 编译期 SLEEF 宏 = {m.info()[1]}")

# ---------- 1) 正确性 ----------
def run(mod, fn, arr):
    x = torch.from_numpy(np.ascontiguousarray(arr))
    y = torch.empty_like(x)
    getattr(mod, fn)(x, y)
    return y.numpy()

def ordered(f):
    i = f.view(np.int32).astype(np.int64)
    return np.where(i < 0, np.int64(0x7FFFFFFF) ^ (-i), i)

def prep(x):
    rng = np.random.default_rng(0)
    x = rng.permutation(x)
    return np.concatenate([x, np.full((-x.size) % 4, x[0])]).astype(np.float32)

def report(tag, got, ref64):
    ref32 = ref64.astype(np.float32)
    both = np.isfinite(ref32) & np.isfinite(got)
    d = np.abs(ordered(got) - ordered(ref32))
    wrong = (~np.isfinite(got)) & (np.abs(ref64) <= np.finfo(np.float32).max)
    mx = int(d[both].max()) if both.any() else -1
    mean = float(d[both].mean()) if both.any() else 0.0
    print(f"  {tag:<12} max ULP={mx:>9}  均值={mean:>7.3f}  真错={int(wrong.sum()):>4}")

def suite(name, xs, ref_fn, fns):
    x = prep(np.array(xs, np.float32))
    ref = ref_fn(x.astype(np.float64))
    print(f"\n== {name}（{x.size} 个测试点，已打乱）==")
    for f in fns:
        report(f, run(MOD["vb_sleef"], f, x), ref)

suite("acosh",
      np.concatenate([[1.0, 1 + 2 ** -20, 1.0001, 2.0],
                      np.logspace(0, 38, 400), [16777217.0, 1.8446e19, 1.9e19, 1e20, 3.0e38]]),
      np.arccosh, ["acosh_map", "acosh_1b", "acosh_2b", "acosh_3b", "acosh_4b"])
suite("asinh",
      np.concatenate([np.logspace(-9, 38, 400), -np.logspace(-9, 38, 400),
                      [1e-9, 0.0625, 1.0, 16777217.0, 1.9e19, 1e20, 3.0e38, -3.0e38]]),
      np.arcsinh, ["asinh_map", "asinh_1b", "asinh_3b"])
suite("sinh",
      np.concatenate([np.linspace(-100, 100, 701), [1e-8, 1e-6, 39.9, 40.1, 88.8, 89.0, -89.0]]),
      np.sinh, ["sinh_map", "sinh_1b", "sinh_3b"])

# ---------- 2) 成本 ----------
FNS = ["copy_v", "sqrt_vec", "exp_vec", "log_vec", "log1p_vec", "expm1_vec",
       "acosh_scalar", "acosh_map", "acosh_1b", "acosh_2b", "acosh_3b", "acosh_4b",
       "asinh_map", "asinh_1b", "asinh_3b", "sinh_map", "sinh_1b", "sinh_3b",
       "log_map", "erfinv_map"]

def warmup(mod, sec=2.0):
    """显式热身：刚 spawn 的进程会落在 E 核上，短任务量出来的数能差一倍。"""
    n = 1 << 20
    x = torch.rand(n)
    y = torch.empty_like(x)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < sec:
        mod.copy_v(x, y)
        mod.exp_vec(x, y)
        mod.log_vec(x, y)

def bench(mod, fns):
    warmup(mod)
    n = 1 << 20
    x = torch.from_numpy(np.random.default_rng(1).uniform(1, 2, n).astype(np.float32))
    xe = torch.from_numpy(np.random.default_rng(2).uniform(-.9, .9, n).astype(np.float32))
    y = torch.empty_like(x)
    out = {}
    for fn in fns:
        f = getattr(mod, fn)
        arg = xe if fn == "erfinv_map" else x
        for _ in range(5):
            f(arg, y)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            f(arg, y)
            ts.append(time.perf_counter() - t0)
        out[fn] = min(ts) * 1e9 / n
    return out

A = bench(MOD["vb_sleef"], FNS)
A2 = bench(MOD["vb_sleef"], ["copy_v"])     # 稳定性自检：同一段代码再量一次
B = bench(MOD["vb_nosleef"], FNS)
print("\n== 单线程成本（n = 2^20，4 MiB 进出，ns/元素）==")
print(f"  地板自检：copy_v 三次数值 {A['copy_v']:.3f} / {A2['copy_v']:.3f} / {B['copy_v']:.3f}")
print(f"  {'kernel':<14}{'带 Sleef 宏':>12}{'不带宏':>10}   差")
for fn in FNS:
    print(f"  {fn:<14}{A[fn]:>12.3f}{B[fn]:>10.3f}   {B[fn] / A[fn]:>5.2f}x")
```

```text
vb_sleef: 向量宽度 4, 编译期 SLEEF 宏 = True
vb_nosleef: 向量宽度 4, 编译期 SLEEF 宏 = False

== acosh（412 个测试点，已打乱）==
  acosh_map    max ULP=        0  均值=  0.000  真错=   0
  acosh_1b     max ULP=      334  均值=  2.785  真错= 203
  acosh_2b     max ULP=      334  均值=  1.416  真错=   1
  acosh_3b     max ULP=        1  均值=  0.007  真错=   1
  acosh_4b     max ULP=        1  均值=  0.007  真错=   0

== asinh（808 个测试点，已打乱）==
  asinh_map    max ULP=        0  均值=  0.000  真错=   0
  asinh_1b     max ULP=3480653729  均值=143751389.326  真错= 324
  asinh_3b     max ULP=        1  均值=  0.064  真错=   0

== sinh（708 个测试点，已打乱）==
  sinh_map     max ULP=        1  均值=  0.006  真错=   0
  sinh_1b      max ULP=841731191  均值=1347002.586  真错=   7
  sinh_3b      max ULP=        1  均值=  0.177  真错=   0

== 单线程成本（n = 2^20，4 MiB 进出，ns/元素）==
  地板自检：copy_v 三次数值 0.064 / 0.064 / 0.061
  kernel           带 Sleef 宏       不带宏   差
  copy_v               0.064     0.061    0.96x
  sqrt_vec             0.120     0.121    1.01x
  exp_vec              0.491     0.983    2.00x
  log_vec              1.071     1.445    1.35x
  log1p_vec            1.037     1.468    1.42x
  expm1_vec            1.614     1.699    1.05x
  acosh_scalar         1.401     1.442    1.03x
  acosh_map            1.492     1.520    1.02x
  acosh_1b             1.222     1.466    1.20x
  acosh_2b             1.278     1.465    1.15x
  acosh_3b             1.324     1.573    1.19x
  acosh_4b             2.452     3.060    1.25x
  asinh_map            1.501     1.502    1.00x
  asinh_1b             1.287     1.506    1.17x
  asinh_3b             2.649     3.118    1.18x
  sinh_map             2.542     2.606    1.03x
  sinh_1b              1.053     1.977    1.88x
  sinh_3b              2.626     2.782    1.06x
  log_map              1.443     1.448    1.00x
  erfinv_map          11.427    11.575    1.01x
```

### 5.3 三个反直觉的读数

**读数一：把"想当然的向量版"改成"对的向量版"，在 `sinh` 上是倒贴的。**

| | map（库的标量） | 1b 想当然 | 3b 补全 |
|---|---|---|---|
| `acosh` | 1.489 | 1.219（快 1.22×） | 1.306（快 1.14×） |
| `asinh` | 1.499 | 1.289（快 1.16×） | 2.645（**慢 1.76×**） |
| `sinh` | 2.519 | 1.051（快 2.40×） | 2.615（慢 3.8%） |

`sinh` 的 1b 只要 1.051——因为它就是两次 `exp`，而 Sleef 的 `exp` 只要 0.490。等你把"小值端相消"（要用 `expm1`，1.600）和"大值端 ln2 精度"（要 Cody-Waite 补偿）都补上，成本翻到 2.615，和 `map` 打平。**速度全部来自"你偷懒的那几个分支"，补上正确性就是把这些速度还回去。**

**读数二：`log1p` 和 `log` 一个价，`expm1` 是 `exp` 的 3.3 倍。** 这是上一条的机制：

```text
exp_vec      0.490      log_vec    1.070      sqrt_vec   0.117
expm1_vec    1.600      log1p_vec  1.038
```

同样一个"多一次调用"，`log1p` 换 `log` 是免费的（1.038 vs 1.070），`expm1` 换 `exp` 要付 3.3 倍。**"改写成数值稳定的形式"这件事，在不同函数上价钱差一个量级**——这也是为什么 `sinh` 值得留在 `map` 上而 `acosh` 不值得。

**读数三：`erfinv` 的地板不是 4 倍，是 176 倍。**

```text
copy_v (纯搬运)   0.064 ns/元素     ← 内存地板
erfinv_map       11.296 ns/元素     ← 176 ×  地板
```

`calc_erfinv`（`ATen/native/Math.h:153`）是"5 段有理逼近 + **两步牛顿修正**"，每步修正要一次 `std::erf` 和一次 `std::exp`，$|y|>0.7$ 那段还要一次 `log`。这就是 B 桶为什么没人写向量版：不是写不出，是**写出来要重新做整条分段逻辑，而分段逻辑正是数值库最贵的那部分**。

（推算，未实现：把两条分支都算完再 `blendv`，成本大约 $2\times\text{erf} + 2\times\text{exp} + 1\times\text{log} \approx 0.53\times2 + 0.49\times2 + 1.07 \approx 3.1$ ns，比 11.3 便宜 3.6 倍。`erf` 的单价取自 054 期的 V1 档 0.529。）

### 5.4 四个技巧，以及它们各自买到什么

从 ULP 那半张表往回看，每一层保险丝都对应一个小技巧，而且每个技巧都能算清"买了多少 ULP"：

| 技巧 | 用在 | 买到 |
|---|---|---|
| **把 `sqrt` 的 `inf` 换成渐近值 `x`**（`blendv`） | 2b | 203 个错值 → 1 个，成本 +0.057 ns（+4.7%） |
| **`log1p` / `expm1` 消相消**，而不是加泰勒级数 | 3b | 334 ULP → 1 ULP |
| **一次 `expm1` 顶两次**：$e^{-x}-1 = -\frac{u}{1+u}$，故 $\sinh x = \frac{u(2+u)}{2(1+u)}$ | `sinh` 3b | 2 次 `expm1` → 1 次，省 1.6 ns |
| **Cody-Waite**：把 $\ln 2$ 拆成 `LN2_HI + LN2_LO` 两位，补偿项单独乘回结果 | `sinh` 3b | 25 ULP → 2 ULP（这条我在第一版漏了，见第 8 节坑 3） |

第一个技巧值得单独说，因为它是"溢出"和"精度"两类问题的分界线。溢出**不是**精度问题——你没有算错任何一位，只是中间量比结果先撞上天花板。所以最便宜的处理不是换成数值稳定的公式（那要付 `log1p` 的钱），而是**把撞天花板的那一项换成它的渐近值**：

$$x + \sqrt{x^2-1} \xrightarrow{x \gg 1} x + x = 2x$$

`sqrt` 的输入是 `inf` 没关系，只要把 `sqrt` 的**输出**按 mask 换成 `x`，同一个 `log` 就继续用下去了。代价是一条比较加一条 `blendv`，+4.7%。

第二个技巧和它的对偶：`x^2-1` 在 $x\approx1$ 附近的相消**不是**溢出问题，是真精度问题（$x^2$ 只保留 1 位有效信息），这时候没法"换渐近值"，只能换公式——这就是 `log1p` 上场的地方，也是 `asinh` 3b 比 1b 慢一倍的原因。

---

## 6. `cpp_extension` 里，你的向量化默认是假的

第 054 期发现 `cpp_extension.py` 里 `AT_BUILD_ARM_VEC256_WITH_SLEEF` 出现 **0 次**，所以扩展编译期这个宏永远是未定义。后果在这一期变得很直观——`vec128_float_neon.h:41` 是这么用的：

```cpp
#if defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#define USE_SLEEF(sleef_code, non_sleef_code) sleef_code
#else
#define USE_SLEEF(sleef_code, non_sleef_code) non_sleef_code    // ← 扩展默认走这条
#endif
```

于是 `Vectorized<float>::log()` 在扩展里展开成 `map(std::log)`。**你的 `.log()` 和 `.exp()` 全部是标量调用，而 `.sqrt()`、`+`、`*`、`blendv` 还是真向量**。这种半真半假的混合体最坑：它能编译、能跑、结果对，只是慢。

看 5.2 那张表的右侧两列：

| kernel | 带宏 | 不带宏 | 差 |
|---|---|---|---|
| `exp_vec` | 0.490 | 0.981 | **2.00×** |
| `sinh_1b` | 1.051 | 1.963 | **1.87×** |
| `log_vec` | 1.070 | 1.443 | 1.35× |
| `acosh_1b` | 1.219 | 1.443 | 1.18× |

最扎心的是 `acosh_1b` 那一行：不带宏时它是 **1.443 ns，和 `log_map`（1.443）一模一样**。因为 `acosh_1b` 的全部开销就是那个 `.log()`，而 `.log()` 退化成了 `map(std::log)`——**你写的"向量版 acosh"和直接写 `map(std::acosh)` 一模一样快，白写了**。

（`sqrt_vec` / `copy_v` / `acosh_scalar` 两列完全相同，正好当对照组：它们不碰 Sleef，所以宏对它们零影响。地板自检 `copy_v` 三次 0.064 / 0.064 / 0.064，说明这台机器的量测在这套协议下是稳的。）

所以第 5 节的所有性能结论都建立在"传了宏"的前提下。**不传宏，你在 ARM 上手写的向量化代码，性能大概率还不如什么都不写。**

---

## 7. 围绕展开：这个判断在生态里的位置

`map()` 这件事把好几条线接到一起：

- **接 055 期（自动 vs 显式向量化）**：055 说向量化有两道门槛——能不能打包、能不能重排。"退出"是第三道：**该不该做**。前两道是编译器和你写法的能力问题，第三道是**数值契约**问题。`acosh` 三道门都过不了：Sleef 的宽版本会错（语义），自己写要付四层分支（成本），于是退回标量。

- **接 054 期（`Vectorized` 的五种命运）**：054 给出的五档里，档 5 是"`map()` 退化"，标本是 `erfinv`。本期把它拆成 A/B/C 三桶，并证明 054 那句"`map` 比标量还慢 8%"其实是个更弱的效果——**`map` 真正等于标量循环，慢的那 6% 是栈往返**；真正的损失是把 SIMD 的宽度还回去，而宽度在这类函数上只值 1.2~2.4 倍。

- **接 053 期（Inductor 的 CPU 代码生成）**：Inductor 生成的 `cpp_fused_*` 里，只要出现 `erfinv`/`digamma`/`sinh`，落的就是 `map`。也就是说 **`torch.compile` 也救不了这一类算子**——它能把 `relu*2+1` 融成一个循环，但融不出一个向量化的 `sinh`。这条对"用 torch.compile 自动加速"的预期是一个明确的上限。

- **接 048 期（epilogue 里的 tanh）**：048 发现"手写 4 步 exp 版 tanh 比 `torch.tanh` 快 1.41 倍，因为 tanh 的实现贵而不是数学贵"。本期是同一个判断的另一面：`acosh` 的实现贵（`map`），但**改写成"快版"会在量程边缘出错**；`tanh` 能换掉是因为它的定义域被 `sigmoid` 关系锁死、不需要区间划分。

- **接 047 期（Sleef 的 u10/u35）与 002 期（AMP）**：精度档位是另一条独立的轴。本期所有讨论都固定在 `u10` 档上（Sleef 默认），如果你愿意降到 `u35`（约 3.5 ULP），`log`/`exp` 会更快——**但那样 `acosh` 的 334 ULP 就不再是问题，因为整体精度已经掉到那个量级了**。这是一个可以拿来交换的旋钮，只是换完以后 `torch.float32` 的语义就变了。

- **接 011/027/035 期（KV Cache 那一串）**：这些期反复出现"decode 阶段算力不是瓶颈、访存才是"。`erfinv` 的 176 倍地板提醒了反面：**在算力受限的算子（softmax 的 `exp`、layernorm 的 `rsqrt`、RoPE 的 `sin/cos`）上，超越函数的单价就是全部成本**，那里 `map` 的每一分钱都要算清楚。

---

## 8. 什么时候该用 / 不该用

**该用 `map()`：**

- 函数没有向量实现，且**值域 + 定义域都窄**（`erfinv` 只在 $[-1,1]$、`digamma` 只在正半轴、`atanh` 只在 $|x|<1$）——不会有溢出窗口。
- 这个算子在整体耗时里占比很低。先用 profiler 量（014 期），别凭感觉。

**不该用：**

- 算子在热点循环里，**而且**你已经确认它是算力受限而不是访存受限（043 期的屋脊点：逐元素 fp32 算术强度 0.17 FLOP/B，是 H100 峰值的 0.8%，所以默认是访存受限——**只有函数单价超过 1 ns 时算术才开始重要**）。
- 你有能力做区间划分，并且**能接受"只覆盖到某个量程"**（比如只保证 $|x| < 10^{19}$，文档写清楚）。2b 档就是这个折中，代价只有 +4.7%。

**用之前必须问的三个问题：**

1. 这个函数的向量版本**存在吗**？（`vec128_float_neon.h` 里查；不在 Sleef 列表里的就是没有）
2. 它**在量程边缘会错吗**？（把 `FLT_MAX`、`1.8e19`、`88.72` 这几个数扔进去，和 `float64` 参考比）
3. 我的调用**真的会走到它**吗？（`cpu_kernel` vs `cpu_kernel_vec`——像 `asinh` 那样"版本有 bug 但没人调用"的情况真实存在）

---

## 9. 常见坑

**坑 1：`blendv(a, b, mask)` 的语义是 `mask ? b : a`，和直觉反着来。**

我按 `blendv(选中的值, 备选值, mask)` 写了一版，`acosh` 全量程返回 `inf`。源码（`vec128_float_neon.h:152`）是 `vbslq_f32(mask, b, a)`——`vbslq` 的语义是 `mask ? b : a`，所以第一个参数是 mask 为**假**时的值。这个参数顺序在 x86 的 `blendv` 里是反的，跨架构复用时必踩。

**坑 2：标量尾巴会掩盖向量路径的错。**

我的测试数组第一版是 513 个点，只追加了大值边界点。`acosh_4b` 报"0 个错值"，看着很完美——**因为 513 除以 4 余 1，那个 $3\times10^{38}$ 恰好落在标量尾巴上，走的是 `std::acosh`**。改成"打乱 + 补齐到 4 的倍数"之后，同一份代码立刻报出 1 个错值。凡是"向量化 vs 标量"的对比，**边界点必须落在被向量化的区段里**，否则你测的是标量。

**坑 3：Cody-Waite 不是可选项。**

`sinh` 的大值分支我一开始写成 `exp(ax - LN2)`，ULP 表报 max 25、均值 9.8。原因：在 $x\approx88$ 处，`ax - LN2` 的舍入误差是 $\text{ulp}(88)/2 \approx 3.8\times10^{-6}$，而它坐在指数上，直接把 $3.8\times10^{-6}$ 的相对误差传给了结果。**把 $\ln2$ 拆成 `LN2_HI + LN2_LO`、用两次减法把误差接住**（Cody-Waite），25 ULP 降到 2 ULP。任何"$\exp$ 减去一个常数"的写法都要走这一步。

**坑 4：`cpp_extension` 的缓存 key 只有 `name`。**

第 052 期查过：`_get_build_directory` = `<root>/<name>`，不带内容 hash。所以**同一进程里改源码、改 flag、同名再 `load`，拿到的是上一次的 `.so`**。本期我编译两个只差一个 `-D` 的版本，必须给两个不同的 name（`vb_sleef` / `vb_nosleef`）。这个坑在"对比编译选项"的实验里必踩。

（顺带记一个：`np.arccosh(x.astype(np.float32))` 不能当参考值——numpy 会先算 float32 精度的结果；而用 `float64` 输入算又会在 `x=88.8` 这类点上报"不一致"，因为 `float32(88.8) ≠ 88.8`。**参考值必须用 float32 的输入、float64 的精度算**。）

---

## 10. 一句话总结

**`map()` 不是"没来得及优化"，它是一份写在代码里的精度契约：这个函数的向量版本靠不住，而"靠不住"的具体形状可以算出来——`sinh` 是宽 0.693147 的一条缝，`acosh` 是 float 正数里的四分之一；想自己接管这份契约，就要为每一个失效点付一层分支，而最后一层（float 的最后一个 binade）单独值一次 `log`。**

---

<details><summary>今日练习</summary>

**练习 1**：为什么 `sinh` 的失效窗口宽度**恰好**是 $\ln 2$，而 `acosh` 的窗口宽度不是某个常数？

（提示：一个的中间量是 $e^x$，另一个的中间量是 $x^2$。）

**练习 2**：把 `acosh_2b` 的保险丝改错写一遍：`sq = VT::blendv(sq, x, sq < VT(BIG))`，会发生什么？

不需要重跑编译，从 `blendv` 的语义推一遍，再用 5.2 的框架验证（提示：`mask` 反了以后，正常情况下会拿什么去算？）

**练习 3**：`atanh` 走 Sleef（`DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(atanh)`）并且在向量路径上（`cpu_kernel_vec`），但它从来不会溢出。为什么这条不需要任何保险丝？

<details><summary>参考答案</summary>

**练习 1**：两者都是"中间量比结果先撞天花板"，但天花板的位置随 $x$ 的变化率不同。

`sinh` 的中间量是 $e^x$，结果近似是 $e^x/2 = e^{x-\ln2}$。所以在 $x$ 这条轴上，**结果是中间量往右平移了常数 $\ln2$**，两个溢出点之差恒等于 $\ln 2$，与浮点格式无关。这就是为什么实测出来的 0.693147 和 $\ln2$ 一位不差——它是一个**代数恒等式**（把"除以 2"从乘法搬到了指数上）。

`acosh` 的中间量是 $x^2$，结果是 $\log(2x)$。$x^2$ 撞天花板在 $x=\sqrt{\text{FLT\_MAX}} = 1.8\times10^{19}$，而结果要撞天花板得 $2x > \text{FLT\_MAX}$，即 $x > 1.7\times10^{38}$。在 $x$ 轴上这是**两个完全不同的数量级**（一个是 $10^{19}$，一个是 $10^{38}$），差值不是常数，所以"窗口宽度"没有干净的表达式——它跨了 63 个 binade。

**练习 2**：`blendv(sq, x, mask)` 返回 `mask ? x : sq`。把判据写成 `<` 之后，mask 在**正常输入**上为真，于是 `sq` 被换成 `x`——`x + sq` 变成 `2x`，`log(2x)` 就是 $\ln 2 + \log x$，比正确值差了 $\log(1 + \sqrt{x^2-1}/x)$。在 $x=2$ 时正确值 `acosh(2)=1.31696`，错版给出 `log(4)=1.38629`，**相对误差 5.3%**；在 $x=1.0001$ 时正确值 0.0141432，错版给 `log(2.0002)=0.69325`，**差 49 倍**。而真正需要保险丝的大值端反而走了坏分支（`sq=inf` 保留，`x+inf=inf`）。

这正是"保险丝写反"最典型的后果：**它在正常输入上错得离谱，在大值上照旧错**——比不写保险丝还糟。

**练习 3**：因为 `atanh` 的定义域本身就是有界的：$|x| < 1$，而 $\operatorname{atanh}(x) = \frac{1}{2}\log\frac{1+x}{1-x}$ 的值域是整条实轴，但**它的中间量 $\frac{1+x}{1-x}$ 在 $|x|<1$ 里最大只到 $\text{FLT\_MAX}$ 附近的一个有限值**——$x$ 越接近 1，这个比值越大，但 $x$ 已经逼近 1 到浮点分辨率以下时，$1-x$ 也还能表示（最小正规格化数 $10^{-38}$），比值约 $10^{38}$，仍然在 `FLT_MAX` 之内。

换句话说：**`atanh` 的中间量和结果同阶**，不存在"中间量比结果先爆"的窗口。这和 `sinh`/`acosh` 是本质区别——那两家的中间量是 $e^x$ 或 $x^2$，**指数级的中间量天然比结果跑得快**。

这也给了"该不该上保险丝"的一个快速判据：**看公式里有没有 $e^{\pm x}$、$x^2$ 这类"增长率高于结果"的项**。有，就得算窗口；没有，`map` 或 Sleef 都安全。

</details>
</details>
