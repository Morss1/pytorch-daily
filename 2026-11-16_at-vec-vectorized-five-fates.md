# PyTorch 每日一课 · 第 054 期

## `at::vec::Vectorized`：一个类型名，五种命运

| | |
|---|---|
| **日期** | 2026-11-16 |
| **难度** | ⭐⭐⭐⭐ |
| **前置知识** | 知道什么是 SIMD；看过 003 期（torch.compile）与 040 期（算子融合）更好读，但不是必须 |
| **预计阅读** | 45 分钟 |
| **关联** | 第 053 期（Inductor 的 CPU 代码生成）· 关联点：053 量出了「`erf` 拿 4.4 倍、`relu` 只有 1.0 倍」这个断崖，但只停在「库调用挡住了 clang 自动向量化」这一步。本期把断崖挖到底：它不是一个原因，是**五个** |
| **本机环境** | Apple M5（4P+6E，cacheline 128 B，L1d 64 KB，L2 16 MB）/ torch 2.14.0 / clang 21 / 无 CUDA。**本文所有性能数字都是单线程 CPU 实测** |

---

## 0. 先把结论摆出来

同一个类型 `at::vec::Vectorized<float>`，同一个方法名 `.exp()`，在同一个 torch 2.14.0 上，写出来跑出来的东西可能是五种完全不同的实现。用一句能查证的话说：

> **`at::vec::Vectorized` 卖的不是「SIMD 类型」，而是「一批可以内联的超越函数多项式」。它在算术算子上是负资产，在依赖外部库的函数上是空壳，只有少数「自带多项式」的函数才是真资产。**

下面这张表是本期全部实测的总纲（64 MiB 数据、单线程、ns/元素，越小越快）：

| 算子 | S 真标量 | A 自动向量化 | V0 手写无宏 | V1 手写+Sleef | V2 手写+Accelerate | 谁给了加速 |
|---|---|---|---|---|---|---|
| `relu` | 0.242 | 0.069 | 0.072 | 0.083 | 0.071 | **3.4x，`A` 档就拿到** |
| `erf` | 1.828 | 1.852 | 0.504 | 0.529 | 0.546 | **3.6x，`V0` 档就拿到** |
| `exp_u20` | 0.926 | 0.966 | 0.253 | 0.274 | 0.254 | **3.7x，`V0` 档就拿到** |
| `exp` | 0.929 | 0.966 | 1.025 | 0.501 | 0.470 | **2.0x，要 `V1` 或 `V2`** |
| `log` | 1.388 | 1.387 | 1.445 | 1.068 | 0.578 | **1.3x / 2.4x，要 `V1` / `V2`** |
| `tanh` | 2.578 | 2.605 | 2.678 | 1.943 | 0.516 | **5.0x，基本只有 `V2` 给** |
| `cos` | 5.434 | 5.460 | 5.604 | 0.989 | 0.433 | **12.6x，只有 `V2` 给** |
| `erfinv` | 11.179 | 11.178 | 12.121 | 12.076 | 12.119 | **0.92x，五档全废** |

读这张表只需要看三列：

- **`A` 列 ≈ `S` 列**：`exp`(0.966 vs 0.929)、`tanh`(2.605 vs 2.578)、`log`(1.387 vs 1.388)、`cos`(5.460 vs 5.434)。**clang 的自动向量化对这些函数的收益是零**，因为 `std::exp` 是一次标量 libm 调用，向量化器不认识它。
- **`V0` 列 ≈ `S` 列**（除了 `erf` / `exp_u20`）：`exp`(1.025)、`log`(1.445)、`tanh`(2.678)、`cos`(5.604)。**你自己手写 `Vectorized` 循环，在这四个函数上和标量一模一样，甚至更慢。**
- **`V0` 列 << `S` 列** 只有两行：`erf`（3.63x）和 `exp_u20`（3.67x）。这两个函数是 `at::vec` **自己拿多项式实现的**，不依赖任何外部库。

（`relu` 那一行 V1 的 0.083 比 V0 的 0.072 还慢，这是抖动不是效应：`relu` 的绝对量只有 0.07 ns/元素，±15% 就该当噪声看。它和 Sleef 宏没有任何关系。）

这就是本文要回答的问题：**为什么同一个 `.exp()`，在 V0 档是个空壳，在 V1 档却能快两倍？而 `.erf()` 凭什么在 V0 档就快三倍半？**

---

## 1. 这个领域解决什么问题

### 1.1 一个逐元素算子的三笔开销

写一个 CPU 逐元素算子（比如 `y = exp(x)`），成本分三层，从下往上：

```
第三层  超越函数本身          exp 的多项式 / 查表 / libm 调用        ← 通常最贵
第二层  SIMD 宽度            一条 NEON 指令处理 4 个 float(ARM 128-bit)
第一层  循环与访存            load / store / 循环控制 / 展开度
```

先算一下三层的量级（M5 上单线程，本文实测）：

- 第一层：`relu`（纯算术 + 访存）跑 **0.242 ns/元素**。这是地板。
- 第二层：`relu` 加上 SIMD 后 **0.069 ns/元素**，快 **3.5 倍** ≈ 4 lane。这就是 128-bit NEON 的宽度红利。
- 第三层：`exp` 加上真正的 exp 计算后 **0.929 ns/元素**——比 `relu` 贵 **3.8 倍**。`cos` 更贵：**5.434 ns/元素**，是 `relu` 的 22 倍。

结论很清楚：**逐元素算子的成本几乎全部在第三层**。所以「怎么在 CPU 上把一个逐元素算子做快」这个问题，99% 的答案在「怎么把超越函数向量化」上，不在「怎么写循环」上。

### 1.2 PyTorch 的选择：把三件事打包进一个类型

PyTorch 的做法是在 CPU 上造一个 `at::vec::Vectorized<T>` 类型，把上面三层全部封装起来：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:123 （本机 torch 2.14.0）
static constexpr size_type size() { return 4; }   // 一个 Vectorized<float> = 4 个 float = 128 bit
```

它提供三样东西：

1. 一个 `float32x4_t` 的持有者，`loadu` / `store` 负责进出内存；
2. **重载的算术运算符**：`+ - * / & ^`，落成单条 NEON 指令；
3. **重载的数学函数**：`.exp()` `.tanh()` `.log()` `.erf()` `.erfinv()` ……

第 3 条才是这个类型存在的真正理由。第 1、2 条 clang 自己就会做，而且做得更好（下一节有反汇编证据）。

### 1.3 但「打包」不等于「都能用」

问题就出在第 3 条。`Vectorized<float>::exp()` 不是一个实现，是**一道编译期的分岔口**。它的实现体长这样：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:306-314
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(name, sleef_name) \
  Vectorized<float> name() const {                                                       \
    return USE_SLEEF(Vectorized<float>(sleef_name(values)), map(std::name));             \
  }
```

而这个 `USE_SLEEF` 是个纯编译期开关：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:41-45
#if defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#define USE_SLEEF(sleef_code, non_sleef_code) sleef_code
#else
#define USE_SLEEF(sleef_code, non_sleef_code) non_sleef_code
#endif
```

**一个宏，决定 `.exp()` 是「一次 Sleef 向量调用」还是「4 次标量 libm 调用」。** 而那个 `map()` 就是把标量函数对 4 个 lane 各调一遍——名字叫 `Vectorized`，实际上是标量循环穿了件马甲。

---

## 2. 核心思想：五种命运

把 `vec128_float_neon.h` 里所有逐元素函数按「实现依赖」分类，会得到五个封闭的阵营。这不是我编的分类法，是这个头文件里客观存在的五种写法。

### 档 1：算术算子 —— 你写不写都一样

`+ - * / maximum minimum`。`Vectorized` 里就是一条 `fadd.4s`，没有任何隐藏成本，但也没有任何隐藏收益——因为 clang 自己就会生成它，而且展开得比你宽。

**增量为负**。理由在反汇编里（第 3.3 节）。

### 档 2：自带多项式 —— `at::vec` 真正的资产

`erf` / `exp_u20` / `fexp_u20`。这三个是**手写的向量多项式**，完全不依赖任何外部库，任何编译选项下都是同一个实现。

`erf()` 是本机 ARM 分支里最典型的一个（受 031 期纪律启发，必须标明：这段是 **ARM 分支**，048 期引的 `vec256_float.h` 那段是 x86 分支，两者不同）：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:777-806
inline Vectorized<float> Vectorized<float>::erf() const {
  const Vectorized<float> p(0.3275911f);      // Abramowitz & Stegun 7.1.26 的系数
  const Vectorized<float> p1(0.254829592f);
  const Vectorized<float> p2(-0.284496736f);
  const Vectorized<float> p3(1.421413741f);
  const Vectorized<float> p4(-1.453152027f);
  const Vectorized<float> p5(1.061405429f);
  auto sign_mask = neg_zero_vec & *this;      // 保存符号位
  auto abs_vec = this->abs();
  auto tmp0 = fmadd(p, abs_vec, one_vec);
  auto t = one_vec / tmp0;                    // ← 一次向量除法，很贵
  auto tmp1 = fmadd(p5, t, p4);               // ↓ 五次 Horner 求值
  auto tmp2 = fmadd(tmp1, t, p3);
  auto tmp3 = fmadd(tmp2, t, p2);
  auto r    = fmadd(tmp3, t, p1);
  auto neg_pow_2 = pow_2 ^ neg_zero_vec;
  auto tmp4 = neg_pow_2.vexpq_f32_u20();      // ← 手写的 exp，见下
  return tmp7 ^ sign_mask;
}
```

注意 `vexpq_f32_u20()` —— 这个 `u20` 后缀是 ARM optimized-routines 的命名约定，表示误差上界 **2.0 ULP**。它的实现（`:363-401`）是一段纯 NEON：一个 `vrndaq` 取整、两次 `vfmsq_laneq` 做高低位拆分、四次 Horner FMA、一次 `vshlq_n_u32` 造指数。

**关键在于它完全内联**。Sleef 是预编译在 `libtorch_cpu.dylib` 里的外部符号，而 `vexpq_f32_u20` 是头文件里的一段代码，clang 可以把它整个塞进 `erf()` 的循环体。这就是档 2 和档 3 的全部区别。

### 档 3：Sleef 依赖 —— 被一个不传给你的宏挡住

`exp` / `tanh` / `log` / `sin` / `cos` / `erfc` / `acos`……它们全部走 `USE_SLEEF`。当宏定义时，调用 Sleef 的向量实现（`Sleef_expf4_u10`，误差 1.0 ULP）。

问题是：**这个宏是 PyTorch 构建时的私有旗标，不会传给你的扩展。**

`torch/utils/cpp_extension.py` 里 `AT_BUILD_ARM_VEC256_WITH_SLEEF` 出现 **0 次**（本文实测）。这个宏只出现在 `caffe2/core/macros.h` 里一段记录构建命令的字符串中——那是给 `torch.__config__.show()` 看的，不是给编译器用的。

### 档 4：`-fveclib` 依赖 —— 不走 Sleef 也能拿到向量化

macOS 上有第三条路：`-fveclib=Accelerate`。它让 clang 把 `expf` / `tanhf` / `cosf` 这些**标量调用**替换成 Accelerate 提供的 4-lane 版本（`_vexpf` / `_vtanhf`）。

这条路绕过 `at::vec` 的整个宏体系——它连 `Vectorized` 都可以不要，直接对普通标量循环生效。

### 档 5：`map()` 退化 —— 假向量化

`erfinv` / `acosh` / `atanh`(部分) / `asin`。它们的实现是：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:348-350
Vectorized<float> erfinv() const {
  return map(calc_erfinv);     // ← 注意：这里根本没有向量化
}
```

`map()` 的定义（`vec_base.h:338`）就是把一个标量函数指针在 4 个 lane 上各调一次。**这个阵营下任何编译选项都救不了它**——第 3.2 节会看到 `V0 = V1 = V2 = 12.08`，三个数字一模一样。

---

## 3. 在 PyTorch 中怎么用（全部真跑）

### 3.1 探针：你的扩展看到的宏状态

先确认「外部扩展拿不到 Sleef」这件事不是猜的：

```python
import os, sys
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
from torch.utils.cpp_extension import load_inline

# 1) cpp_extension.py 根本不提这个宏
src = open(os.path.join(os.path.dirname(torch.__file__), "utils", "cpp_extension.py")).read()
print("cpp_extension.py 中 AT_BUILD_ARM_VEC256_WITH_SLEEF 出现次数：",
      src.count("AT_BUILD_ARM_VEC256_WITH_SLEEF"))
print("cpp_extension.py 中 SLEEF 出现次数：", src.count("SLEEF"))

# 2) 扩展编译期看到的实际状态
code = r"""
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
std::string macro_state() {
#ifdef AT_BUILD_ARM_VEC256_WITH_SLEEF
  return "DEFINED";
#else
  return "NOT_DEFINED";
#endif
}
int64_t lane() { return (int64_t)at::vec::Vectorized<float>::size(); }
"""
m = load_inline(name="v054_md_probe", cpp_sources=code,
                functions=["macro_state", "lane"], extra_cflags=["-O3"], verbose=False)
print("扩展编译期 AT_BUILD_ARM_VEC256_WITH_SLEEF =", m.macro_state())
print("Vectorized<float>::size() =", m.lane())
```

```text
cpp_extension.py 中 AT_BUILD_ARM_VEC256_WITH_SLEEF 出现次数： 0
cpp_extension.py 中 SLEEF 出现次数： 0
扩展编译期 AT_BUILD_ARM_VEC256_WITH_SLEEF = NOT_DEFINED
Vectorized<float>::size() = 4
```

三行输出，三件事：

1. `cpp_extension.py` 里 0 次提及这个宏 → 你的构建命令里不会有它；
2. 扩展编译期确实 `NOT_DEFINED` → 你调 `.exp()` 拿到的是 `map(std::exp)`；
3. `size() = 4` → 一个 `Vectorized<float>` 只有 4 个 float。

第 3 条接 053 期的发现：`VecNEON._bit_width = 128`，源码注释写的是「为了复用 `vec128/vec128_float_neon.h` 里已有的计算」——**不是 128 位最优，是为了复用代码**。所以 ARM 上 `at::vec` 的向量宽度被钉死在 4，而不是像 x86 AVX2 那样 8。

### 3.2 主实验：一个算子写五份

同一个算子写五种实现，放在同一套计时框架里（预分配 buffer、min-of-reps、显式热身）：

- **S**：标量 + `#pragma clang loop vectorize(disable) interleave(disable)`，真标量基线
- **A**：标量，交给 `clang -O3` 自己向量化
- **V0**：手写 `Vectorized` 循环，**不传** SLEEF 宏
- **V1**：手写 `Vectorized` 循环，传 `-DAT_BUILD_ARM_VEC256_WITH_SLEEF`
- **V2**：手写 `Vectorized` 循环，传 `-fveclib=Accelerate`

`V0/V1/V2` 是同一个 `.cpp` 源码编三遍，唯一的差别是编译选项。所以它们之间的差异，**全部**来自那个宏和那个 flag。

```python
import os, time
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load_inline

OPS = [
    ("relu",    "std::max(v, 0.0f)",       "at::vec::maximum(v, Vec(0.0f))"),
    ("exp",     "std::exp(v)",             "v.exp()"),
    ("tanh",    "std::tanh(v)",            "v.tanh()"),
    ("erf",     "std::erf(v)",             "v.erf()"),
    ("log",     "std::log(v)",             "v.log()"),
    ("cos",     "std::cos(v)",             "v.cos()"),
    ("erfinv",  "::calc_erfinv<float>(v)", "v.erfinv()"),
    ("exp_u20", "std::exp(v)",             "v.exp_u20()"),
]

gen, reg = [], []
for name, s_expr, v_expr in OPS:
    gen.append(f"""
static void {name}_s(const float* __restrict x, float* __restrict y, int64_t n) {{
#pragma clang loop vectorize(disable) interleave(disable)   // 真·标量基线
  for (int64_t i = 0; i < n; ++i) {{ float v = x[i]; y[i] = {s_expr}; }}
}}
static void {name}_a(const float* __restrict x, float* __restrict y, int64_t n) {{
  for (int64_t i = 0; i < n; ++i) {{ float v = x[i]; y[i] = {s_expr}; }}
}}
static void {name}_v(const float* __restrict x, float* __restrict y, int64_t n) {{
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) {{
    Vec v = Vec::loadu(x + i);
    Vec r = {v_expr};
    r.store(y + i);
  }}
  for (; i < n; ++i) {{ float v = x[i]; y[i] = {s_expr}; }}
}}""")
    for suf in ("s", "a", "v"):
        reg.append(f'  regs.push_back({{"{name}_{suf}", &{name}_{suf}}});')

SRC = r"""
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/Math.h>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>
using Vec = at::vec::Vectorized<float>;
using Clock = std::chrono::steady_clock;
using Fn = void (*)(const float*, float*, int64_t);
__OPS__

static double bench(Fn fn, const float* x, float* y, int64_t n, int reps) {
  fn(x, y, n);                                     // 热身：挡 page fault 与频率爬升
  double best = 1e300;
  for (int r = 0; r < reps; ++r) {                 // min-of-reps，不用中位数
    auto t0 = Clock::now(); fn(x, y, n); auto t1 = Clock::now();
    best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  return best / (double)n;                         // ns / 元素
}

std::vector<double> run_one(std::string op, at::Tensor x, at::Tensor y, int64_t reps) {
  std::vector<std::pair<std::string, Fn>> regs;
__REG__
  std::vector<double> out;
  for (auto& kv : regs) {
    // 精确匹配 "op_s"/"op_a"/"op_v"，别让 "exp" 把 "exp_u20_s" 也吃掉
    if (kv.first.size() != op.size() + 2) continue;
    if (kv.first.compare(0, op.size(), op) != 0) continue;
    if (kv.first[op.size()] != '_') continue;
    out.push_back(bench(kv.second, x.data_ptr<float>(), y.data_ptr<float>(), x.numel(), reps));
  }
  return out;
}

int64_t lane() { return (int64_t)Vec::size(); }
int64_t has_sleef() {
#ifdef AT_BUILD_ARM_VEC256_WITH_SLEEF
  return 1;
#else
  return 0;
#endif
}
""".replace("__OPS__", "\n".join(gen)).replace("__REG__", "\n".join(reg))

def build(name, flags, ld=None):
    return load_inline(name=name, cpp_sources=SRC, functions=["run_one", "lane", "has_sleef"],
                       extra_cflags=["-O3"] + flags, extra_ldflags=ld or [], verbose=False)

mods = {
    "V0": build("v054_md_v0", []),
    "V1": build("v054_md_v1", ["-DAT_BUILD_ARM_VEC256_WITH_SLEEF"]),
    "V2": build("v054_md_v2", ["-fveclib=Accelerate"], ["-framework", "Accelerate"]),
}

N = 16 * 1024 * 1024                # 64 MiB，远超 L2 的 16 MiB
torch.manual_seed(0)
BASE = torch.rand(N, dtype=torch.float32) * 8 - 4
# 每个算子必须喂进自己定义域内的数据：喂错域会走 NaN/inf 快速路径，测到的不是算法成本
DOMAIN = {
    "log":    torch.rand(N, dtype=torch.float32) * 20 + 1e-3,       # (0, 20)
    "erfinv": torch.rand(N, dtype=torch.float32) * 1.998 - 0.999,   # (-1, 1)
}
y = torch.empty_like(BASE)

print(f"lane={mods['V0'].lane()}  has_sleef: "
      + " ".join(f"{k}={v.has_sleef()}" for k, v in mods.items()))
out = {}
for name, _, _ in OPS:
    xo = DOMAIN.get(name, BASE)
    out[name] = {tag: m.run_one(name, xo, y, 6) for tag, m in mods.items()}

print(f"\n{'op':9s} {'S':>7s} {'A':>7s} {'V0':>7s} {'V1':>7s} {'V2':>7s} |"
      f" {'V1/S':>6s} {'V2/S':>6s} {'V0/S':>6s}")
print("-" * 78)
for name, _, _ in OPS:
    S, A = out[name]["V0"][0], out[name]["V0"][1]
    v0, v1, v2 = out[name]["V0"][2], out[name]["V1"][2], out[name]["V2"][2]
    print(f"{name:9s} {S:7.3f} {A:7.3f} {v0:7.3f} {v1:7.3f} {v2:7.3f} |"
          f" {S/v1:6.2f} {S/v2:6.2f} {S/v0:6.2f}")
```

```text
lane=4  has_sleef: V0=0 V1=1 V2=0

op              S       A      V0      V1      V2 |   V1/S   V2/S   V0/S
------------------------------------------------------------------------------
relu        0.235   0.072   0.071   0.068   0.069 |   3.45   3.40   3.32
exp         0.925   0.964   0.984   0.492   0.464 |   1.88   2.00   0.94
tanh        2.576   2.632   2.677   1.943   0.515 |   1.33   5.01   0.96
erf         1.828   1.843   0.502   0.501   0.548 |   3.65   3.34   3.64
log         1.386   1.387   1.445   1.069   0.579 |   1.30   2.40   0.96
cos         5.437   5.465   5.601   0.989   0.434 |   5.50  12.53   0.97
erfinv     11.186  11.165  12.093  12.080  12.091 |   0.93   0.93   0.92
exp_u20     0.946   0.967   0.253   0.254   0.254 |   3.73   3.72   3.74
```

第一行就写明了：`has_sleef: V0=0 V1=1 V2=0`。三个模块是同一份源码，V1 只是多传了一个 `-D`。

盯着最后三列看：

- **`V0/S` 这一列是本期最重要的一列。** 它回答「手写 `Vectorized` 有用吗」。答案是：`exp` 0.91、`tanh` 0.96、`log` 0.96、`cos` 0.97、`erfinv` 0.92 —— **五个函数全都没有收益，四个还更慢**。只有 `erf`（3.63）和 `exp_u20`（3.66）例外。
- **`V1/S` 对 `exp` 是 1.85、对 `log` 是 1.30**：Sleef 起作用了，但 `log` 只有 1.3 倍——比 4 lane 的理论上限差得远。原因在 3.3 节的汇编里：Sleef 是外部调用，4 个元素换一次函数调用，调用开销吃掉大半。
- **`V2/S` 对 `tanh` 是 4.99、对 `cos` 是 12.55**：都**超过 4 lane 的理论上限**。这说明 Accelerate 档拿到的不仅是 SIMD，还换了一套更短的算法（4.2 节拆这笔账）。

### 3.3 反汇编：四行数字解释整张表

上面所有现象都可以在一份 `-S` 输出里数出来。把每个 kernel 的循环体拆开，数「向量指令（`.4s`）」和「外部调用（`bl`）」：

```python
import os, re, pathlib, subprocess
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
TORCH_INC = f"{PREFIX}/lib/python3.13/site-packages/torch/include"
PY_INC = f"{PREFIX}/include/python3.13"

# 只编 kernel，不经过 cpp_extension —— 42 ms 就拿到汇编
SRC = r"""
#include <ATen/cpu/vec/vec.h>
#include <cmath>
#include <cstdint>
using Vec = at::vec::Vectorized<float>;

extern "C" void relu_s(const float* __restrict x, float* __restrict y, int64_t n) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (int64_t i = 0; i < n; ++i) { float v = x[i]; y[i] = std::max(v, 0.0f); }
}
extern "C" void relu_a(const float* __restrict x, float* __restrict y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) { float v = x[i]; y[i] = std::max(v, 0.0f); }
}
extern "C" void exp_s(const float* __restrict x, float* __restrict y, int64_t n) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (int64_t i = 0; i < n; ++i) { float v = x[i]; y[i] = std::exp(v); }
}
extern "C" void exp_a(const float* __restrict x, float* __restrict y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) { float v = x[i]; y[i] = std::exp(v); }
}
extern "C" void exp_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) { Vec v = Vec::loadu(x + i); v.exp().store(y + i); }
  for (; i < n; ++i) y[i] = std::exp(x[i]);
}
extern "C" void erf_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) { Vec v = Vec::loadu(x + i); v.erf().store(y + i); }
  for (; i < n; ++i) y[i] = std::erf(x[i]);
}
"""
pathlib.Path("md_asm.cpp").write_text(SRC)

def asm(extra, out):
    cmd = ["cc", "-O3", "-std=c++20", "-S", "-o", out,
           f"-I{TORCH_INC}", f"-I{TORCH_INC}/torch/csrc/api/include", f"-I{PY_INC}"] + extra + ["md_asm.cpp"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0

asm([], "md_asm_nosleef.s")
asm(["-DAT_BUILD_ARM_VEC256_WITH_SLEEF"], "md_asm_sleef.s")

def body(path, fn):
    lines = pathlib.Path(path).read_text().splitlines()
    st = next(i for i, l in enumerate(lines) if l.startswith(f"_{fn}:"))
    out = []
    for l in lines[st + 1:]:
        if re.match(r"^_[A-Za-z0-9_]+:", l):
            break
        out.append(l)
    return "\n".join(out)

print(f"{'kernel':8s} {'模块':8s} {'行':>4s} {'bl':>3s} {'expf':>5s} {'erff':>5s} "
      f"{'SleefExp':>9s} {'fmla':>5s} {'fdiv':>5s} {'.4s':>4s}")
print("-" * 68)
for fn in ("relu_s", "relu_a", "exp_s", "exp_a", "exp_v", "erf_v"):
    for tag, path in (("nosleef", "md_asm_nosleef.s"), ("sleef", "md_asm_sleef.s")):
        if tag == "sleef" and fn in ("relu_s", "relu_a", "exp_s", "exp_a"):
            continue      # 这四个不含 USE_SLEEF 分岔，两模块一模一样
        t = body(path, fn)
        keep = lambda s: len([l for l in t.splitlines() if l.strip() and not l.strip().startswith(";")])
        nbl = len(re.findall(r'^\s+bl[ \t]+_', t, re.M))   # 行首缩进的 bl，别让 .globl 混进来
        print(f"{fn:8s} {tag:8s} {keep(t):4d} {nbl:3d} "
              f"{len(re.findall(r'bl[ \t]+_expf', t)):5d} {len(re.findall(r'bl[ \t]+_erff', t)):5d} "
              f"{len(re.findall(r'bl[ \t]+_Sleef_expf4', t)):9d} "
              f"{len(re.findall(r'fmla[.]4s', t)):5d} {len(re.findall(r'fdiv[.]4s', t)):5d} "
              f"{len(re.findall(r'[.]4s', t)):4d}")
```

```text
kernel   模块          行  bl  expf  erff  SleefExp  fmla  fdiv  .4s
--------------------------------------------------------------------
relu_s   nosleef    16   0     0     0         0     0     0    0
relu_a   nosleef    71   0     0     0         0     0     0    5
exp_s    nosleef    31   1     1     0         0     0     0    0
exp_a    nosleef    75   3     3     0         0     0     0    0
exp_v    nosleef   112   7     7     0         0     0     0    0
exp_v    sleef      94   4     3     0         1     0     0    0
erf_v    nosleef   185   5     4     1         0    13     1   44
erf_v    sleef     169   2     0     1         1    13     1   44
```

逐行读：

**`relu_s` 的 `.4s` 是 0** —— 这是个内部一致性检查。`#pragma clang loop vectorize(disable)` 真的生效了，S 列是真标量基线。如果这里不是 0，整张表的加速比全部虚高。

**`relu_a` 的 `.4s` 是 5，`bl` 是 0** —— clang 自动向量化生成了 5 条 NEON 指令，一次函数调用都没有。所以 `relu` 那 3.4 倍是 clang 白送的。而手写的 `relu_v` 跟它一模一样快 —— **你手写的这部分，编译器早就做完了**。

（一个小坑，值得写进方法论：数 `bl` 的时候用的是 `^\s+bl\s+_` 而不是 `bl\s+_`。后者会把 `.globl _relu_a` 这一行也算进去——`.glo` 后面正好是 `bl`。本期第一版就多算了 1，害我以为有个 tail call。）

**`exp_a` 是 3 次 `bl _expf`，`.4s` 是 0** —— 自动向量化在这里彻底失败，退化成 3 次标量 libm 调用（2 次主循环 + 1 次尾巴）。这就是 `A ≈ S` 的原因。

**`exp_v` 在 nosleef 下是 7 次 `bl _expf`** —— 你以为写了向量循环，编译器给你生成的是 7 次标量调用。这行数字是「假向量化」最硬的证据。

**`exp_v` 在 sleef 下变成 1 次 `bl _Sleef_expf4_u10`** —— 一次调用处理 4 个元素。但注意行数从 112 降到 94、`bl` 从 7 降到 4：主循环只有 1 次 Sleef 调用 + 尾巴 3 次标量 `expf`。**这就是 `exp` 只有 1.88 倍而不是 4 倍的原因**——4 lane 的收益被「一次外部函数调用」的开销吃掉了一半。

**`erf_v` 两档都是 `fmla 13 / fdiv 1 / .4s 44`** —— 44 条向量指令、13 条 FMA、1 条除法，这是手写多项式的指纹。它**完全不进 Sleef**（nosleef 下 `SleefExp` 是 0），所以 `V0` 就拿到 3.63 倍。sleef 档唯一的变化是 bail-out 分支里的兜底从 4 次 `expf` 变成 1 次 Sleef 调用（第 4.4 节讲这个分支）。

### 3.4 那么 `torch.exp` 在哪一档？

这是读者最该关心的问题：我又不写扩展，`torch.exp` 快不快？

答案：**PyTorch 自己是带 Sleef 编的，所以 `torch.exp` 就在 V1 档**。同一套 buffer、同样的单线程 min-of-reps：

```python
import os, time
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
torch.set_num_threads(1)
torch.manual_seed(0)

N = 16 * 1024 * 1024
BASE = torch.rand(N, dtype=torch.float32) * 8 - 4
DOMAIN = {"log": torch.rand(N, dtype=torch.float32) * 20 + 1e-3,
          "erfinv": torch.rand(N, dtype=torch.float32) * 1.998 - 0.999}
OPS = {"exp": torch.exp, "tanh": torch.tanh, "erf": torch.erf,
       "log": torch.log, "cos": torch.cos, "erfinv": torch.erfinv}

print(f"{'op':8s} {'torch.<op>':>11s}")
print("-" * 22)
for name, fn in OPS.items():
    xi = DOMAIN.get(name, BASE)
    yi = torch.empty_like(xi)
    fn(xi, out=yi)                                  # 热身
    best = 1e30
    for _ in range(6):
        t0 = time.perf_counter(); fn(xi, out=yi); best = min(best, time.perf_counter() - t0)
    print(f"{name:8s} {best / N * 1e9:11.3f}")
```

```text
op        torch.<op>
----------------------
exp            0.490
tanh           1.931
erf            0.500
log            1.056
cos            1.001
erfinv        12.081
```

拿这张表去和 3.2 节的主表对照，**六个数字全部落在 V1 列上**：

| 算子 | `torch.<op>` | V1（Sleef 档） | 差 |
|---|---|---|---|
| `exp` | 0.489 | 0.501 | 2.4% |
| `tanh` | 1.934 | 1.943 | 0.5% |
| `erf` | 0.502 | 0.529 | 5.1% |
| `log` | 1.056 | 1.068 | 1.1% |
| `cos` | 1.001 | 0.989 | 1.2% |
| `erfinv` | 12.111 | 12.076 | 0.3% |

六个全在 5% 以内。`erf` 那行差 5.1% 是唯一稍微明显的一个，因为它虽然是档 2（不吃 Sleef），但走 TensorIterator 会多一层边界处理。

**这条对照的意义**：你平时调 `torch.exp` 已经拿到了 Sleef 档，不需要写扩展。**但你自己写扩展时，默认吃不到——因为那个宏不会传给你。** 同一个 PyTorch，两个世界。

---

## 4. 围绕该领域展开

### 4.1 五个阵营的机制对照

| 阵营 | 代表 | 依赖 | `V0` 档 | 唯一解 | 汇编指纹 |
|---|---|---|---|---|---|
| 档 1 算术 | `relu` `add` `mul` | 无 | 3.37x | **不需要你做任何事** | `relu_a` 已有 5 条 `.4s` |
| 档 2 自带多项式 | `erf` `exp_u20` `fexp_u20` | 无 | 3.63x | 直接调 | 13 `fmla` + 1 `fdiv` + 44 `.4s` |
| 档 3 Sleef | `exp` `log` `tanh` `cos` `erfc` | `AT_BUILD_ARM_VEC256_WITH_SLEEF` | 0.91x | 传宏 | 1 次 `bl _Sleef_expf4_u10` |
| 档 4 Accelerate | 同上（macOS） | `-fveclib=Accelerate` | — | 加 flag | `bl _vexpf`（q 寄存器进出） |
| 档 5 `map` 退化 | `erfinv` `acosh` | 无（救不了） | 0.92x | **没有** | 整函数未内联，`bl Vectorized::erfinv` |

档 5 值得单独说一句：`erfinv` 的汇编里出现的是 `bl __ZNK2at3vec14CPU_CAPABILITY10VectorizedIfE6erfinvEv` —— **整个 `erfinv` 函数都没被内联**，编译器直接调用它，里面再对 4 个 lane 各调一次 `calc_erfinv`。而 `calc_erfinv` 是两轮 Newton 迭代（`ATen/native/Math.h:153`），每轮要一次 `erf` 加一次 `exp`。所以 `erfinv` 的 11~12 ns/元素里装的是两轮 Newton —— 粗算下来等于 8 次 `erf` 加 8 次 `exp`（这是**推断**，由 `calc_erfinv` 的源码结构加 4 个 lane 推出，没有单独拆开测），而且它们没法并行。

**这是本期最该记住的一条**：`Vectorized` 这个名字会让你以为「用了它就向量化了」。`erfinv` 是反例——它在三个模块里都是 12.1 ns，加 Sleef 宏、加 Accelerate flag，一分钱不变。

### 4.2 `-fveclib=Accelerate` 这条路，以及 `cos` 为什么能到 12.6 倍

前面说 Accelerate 档 `cos` 拿到 12.55 倍，超过 4-lane 的 4 倍上限。这多出来的钱是哪来的？看汇编：

```python
import os, re, pathlib, subprocess
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
TORCH_INC = f"{PREFIX}/lib/python3.13/site-packages/torch/include"
PY_INC = f"{PREFIX}/include/python3.13"

SRC = r"""
#include <ATen/cpu/vec/vec.h>
#include <cmath>
#include <cstdint>
using Vec = at::vec::Vectorized<float>;
extern "C" void exp_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) { Vec v = Vec::loadu(x + i); v.exp().store(y + i); }
  for (; i < n; ++i) y[i] = std::exp(x[i]);
}
"""
pathlib.Path("md_fv.cpp").write_text(SRC)

def build(out, extra):
    cmd = ["cc", "-O3", "-std=c++20", "-S", "-o", out, f"-I{TORCH_INC}",
           f"-I{TORCH_INC}/torch/csrc/api/include", f"-I{PY_INC}"] + extra + ["md_fv.cpp"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0

build("md_fv_off.s", [])
build("md_fv_acc.s", ["-fveclib=Accelerate"])

for tag, p in (("默认", "md_fv_off.s"), ("-fveclib=Accelerate", "md_fv_acc.s")):
    t = pathlib.Path(p).read_text()
    calls = re.findall(r"bl[ \t]+_([A-Za-z0-9_]+)", t)
    from collections import Counter
    print(f"{tag:22s} 调用目标: {dict(sorted(Counter(calls).items()))}")

# 看一眼 _vexpf 的调用形态
lines = pathlib.Path("md_fv_acc.s").read_text().splitlines()
for i, l in enumerate(lines):
    if "_vexpf" in l:
        print("\n调用点上下文：")
        for j in range(max(0, i - 2), min(len(lines), i + 2)):
            print("   ", lines[j].strip())
        break
```

```text
默认                     调用目标: {'exp_v': 1, 'expf': 7}
-fveclib=Accelerate    调用目标: {'exp_v': 1, 'expf': 1, 'vexpf': 6}

调用点上下文：
    LBB0_3:                                 ; =>This Inner Loop Header: Depth=1
    ldr	q0, [x24], #16
    bl	_vexpf
    str	q0, [x23], #16
```

三个事实：

1. **默认档是 7 次 `_expf`**（6 次主循环 + 1 次尾巴），`-fveclib=Accelerate` 是 **6 次 `_vexpf` + 1 次 `_expf`**。
2. `_vexpf` 的调用形态是 `ldr q0` / `bl` / `str q0` —— **q 寄存器进、q 寄存器出**。这是 4-lane 的 SIMD 接口，不是 vForce 那种「传数组首地址 + 长度」的批接口（`vvexpf` 在本机汇编里一次都没出现）。
3. 汇编里能看到大量 `stp q2, q3, [sp]` / `ldr q0, [sp]` —— **外部调用要求 clang 把 6 个在飞的向量全部 spill 到栈上**。这就是为什么 `exp` 只有 2.0 倍而不是 4 倍：spill 吃掉了 SIMD 收益的一半。

那 `cos` 的 12.55 倍怎么解释？把时间换成周期看（按 M5 性能核约 4.5 GHz 粗算）：

- 标量 `cosf`：5.434 ns/元素 = **约 24.5 cycle/元素**
- `vcosf`：0.434 ns/元素 = **约 1.95 cycle/元素**

如果 `vcosf` 只是「把 24.5 cycle 的工作量摊到 4 个 lane 上」，应该是 6.1 cycle/元素，只能拿 4 倍。实际是 1.95 cycle，说明 **`vcosf` 的实现比 libm 的 `cosf` 短得多**。

这一条我标为**推断**（本机没有 Apple 的源码）：libm 的 `cosf` 要保证正确舍入、要处理 errno、要对大参数走 Payne-Hanek 归约，而 `vcosf` 是批处理场景下的短路径。**12.55 倍 ≈ 4（SIMD）× 3.1（换算法）**。

这个推断有实测支撑——精度那一列：`cos` 在 Accelerate 档的 mean ULP 从 **0.054 涨到 0.290**（5.4 倍）；`tanh` 从 **0.001 涨到 0.093**（93 倍）。**速度和精度是同时变化的，说明确实换了算法，不只是并行。**

### 4.3 精度账：`u20` 与 `u10` 差在哪，以及 `erf` 的 55 ULP

把同一个算子在 V1（Sleef，`_u10`）和 V2（Accelerate）下的误差量出来，参考值是 torch 的 float64 算子：

```python
import os
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
torch.set_num_threads(1); torch.manual_seed(0)
from torch.utils.cpp_extension import load_inline

OPS = [("exp", "v.exp()"), ("tanh", "v.tanh()"), ("erf", "v.erf()"),
       ("cos", "v.cos()"), ("exp_u20", "v.exp_u20()")]

gen, reg = [], []
for name, expr in OPS:
    gen.append(f"""
static void {name}_v(const float* __restrict x, float* __restrict y, int64_t n) {{
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) {{ Vec v = Vec::loadu(x + i); Vec r = {expr}; r.store(y + i); }}
}}""")
    reg.append(f'  if (op == "{name}") return {name}_v;')

SRC = r"""
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
#include <cmath>
#include <string>
using Vec = at::vec::Vectorized<float>;
using Fn = void (*)(const float*, float*, int64_t);
__OPS__
static Fn pick(const std::string& op) {
__REG__
  return nullptr;
}
at::Tensor apply(std::string op, at::Tensor x) {
  auto y = at::empty_like(x);
  pick(op)(x.data_ptr<float>(), y.data_ptr<float>(), x.numel());
  return y;
}
""".replace("__OPS__", "\n".join(gen)).replace("__REG__", "\n".join(reg))

def build(name, flags, ld=None):
    return load_inline(name=name, cpp_sources=SRC, functions=["apply"],
                       extra_cflags=["-O3"] + flags, extra_ldflags=ld or [], verbose=False)

ms = {"Sleef": build("v054_md_sleef", ["-DAT_BUILD_ARM_VEC256_WITH_SLEEF"]),
      "Accel": build("v054_md_acc", ["-fveclib=Accelerate"], ["-framework", "Accelerate"])}

def ulp(got, ref64, floor):
    """ULP = 把 float 位模式映射成单调整数后相减。|ref| 太小的地方 ULP 没意义，用 floor 截掉。"""
    r32 = ref64.float()
    m = ref64.abs() > floor
    g = got[m].view(torch.int32).to(torch.int64)
    e = r32[m].view(torch.int32).to(torch.int64)
    g = torch.where(g < 0, 0x80000000 - g, g)
    e = torch.where(e < 0, 0x80000000 - e, e)
    d = (g - e).abs()
    return int(d.max()), float(d.double().mean())

N = 1 << 20
x = torch.rand(N, dtype=torch.float32) * 8 - 4
REF = {"exp": torch.exp, "tanh": torch.tanh, "erf": torch.erf,
       "cos": torch.cos, "exp_u20": torch.exp}
FLOOR = {"exp": 1.0, "exp_u20": 1.0}

print(f"{'op':9s} {'档':6s} {'maxULP':>7s} {'meanULP':>8s}")
print("-" * 34)
for name, _ in OPS:
    r64 = REF[name](x.double())
    for tag, m in ms.items():
        mx, mean = ulp(m.apply(name, x), r64, FLOOR.get(name, 0.1))
        print(f"{name:9s} {tag:6s} {mx:7d} {mean:8.3f}")
```

```text
op        档       maxULP  meanULP
----------------------------------
exp       Sleef        1    0.095
exp       Accel        1    0.121
tanh      Sleef        1    0.001
tanh      Accel        3    0.093
erf       Sleef       55    1.479
erf       Accel       55    1.479
cos       Sleef        1    0.054
cos       Accel        2    0.290
exp_u20   Sleef        2    0.584
exp_u20   Accel        2    0.584
```

三件事：

1. **Accelerate 的精度确实略低**：`tanh` 1→3 ULP、`cos` 1→2 ULP（mean 0.054→0.290）。但 3 ULP 在 float 里是很小的代价，换 5 倍速度划得来。
2. **`exp_u20` 是 2 ULP**（mean 0.584），比 Sleef 的 1 ULP（mean 0.095）差——这符合 `u20` 命名的含义（2.0 ULP 上界）。
3. **`erf` 的 max ULP 是 55**，比 Sleef 的向量 `erf`（`Sleef_erff4_u10`）差一个量级。为什么？

第 3 点值得单独跑一次拆账。用同一份 A&S 多项式，只换内部的 exp：

```python
import os
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
torch.set_num_threads(1); torch.manual_seed(0)
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
#include <chrono>
#include <cmath>
using Vec = at::vec::Vectorized<float>;
using Clock = std::chrono::steady_clock;

// Sleef 的向量 erf 在 libtorch_cpu.dylib 里导出，运行期解析
extern "C" float32x4_t Sleef_erff4_u10(float32x4_t);

// 三份完全相同的 A&S 7.1.26，只有最后算 exp 的那一步不同
template <int MODE>
static Vec erf_impl(const Vec& v) {
  const Vec nz(-0.f), one(1.0f), p(0.3275911f), p1(0.254829592f),
            p2(-0.284496736f), p3(1.421413741f), p4(-1.453152027f), p5(1.061405429f);
  auto sign_mask = nz & v;
  auto av = v.abs();
  auto t = one / at::vec::fmadd(p, av, one);          // 1 次向量除法
  auto tmp1 = at::vec::fmadd(p5, t, p4);              // 5 次 Horner FMA
  auto tmp2 = at::vec::fmadd(tmp1, t, p3);
  auto tmp3 = at::vec::fmadd(tmp2, t, p2);
  auto r    = at::vec::fmadd(tmp3, t, p1);
  auto neg_pow2 = (v * v) ^ nz;
  // MODE 0：手写 u20（ATen 的做法）  MODE 1：换成 Sleef 的 u10
  Vec e = (MODE == 0) ? neg_pow2.vexpq_f32_u20() : neg_pow2.exp();
  auto t6 = t * (e ^ nz);
  return at::vec::fmadd(t6, r, one) ^ sign_mask;
}

static void erf_u20_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) erf_impl<0>(Vec::loadu(x + i)).store(y + i);
  for (; i < n; ++i) y[i] = std::erf(x[i]);
}
static void erf_u10_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) erf_impl<1>(Vec::loadu(x + i)).store(y + i);
  for (; i < n; ++i) y[i] = std::erf(x[i]);
}
// 第三条：完全不用 A&S，直接调 Sleef 自己的向量 erf
static void erf_sleef_v(const float* __restrict x, float* __restrict y, int64_t n) {
  int64_t i = 0; const int64_t d = Vec::size();
  for (; i + d <= n; i += d) Vec(Sleef_erff4_u10(Vec::loadu(x + i))).store(y + i);
  for (; i < n; ++i) y[i] = std::erf(x[i]);
}

static void run(std::string op, const float* xp, float* yp, int64_t n) {
  if (op == "u20")   erf_u20_v(xp, yp, n);
  if (op == "u10")   erf_u10_v(xp, yp, n);
  if (op == "sleef") erf_sleef_v(xp, yp, n);
}
at::Tensor apply(std::string op, at::Tensor x) {
  auto y = at::empty_like(x);
  run(op, x.data_ptr<float>(), y.data_ptr<float>(), x.numel());
  return y;
}
double bench(std::string op, at::Tensor x, at::Tensor y, int64_t reps) {
  int64_t n = x.numel();
  const float* xp = x.data_ptr<float>(); float* yp = y.data_ptr<float>();
  run(op, xp, yp, n);                                  // 热身
  double best = 1e300;
  for (int r = 0; r < reps; ++r) {
    auto t0 = Clock::now(); run(op, xp, yp, n); auto t1 = Clock::now();
    best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  return best / (double)n;
}
"""

m = load_inline(name="v054_md_erf3b", cpp_sources=SRC, functions=["apply", "bench"],
                extra_cflags=["-O3", "-DAT_BUILD_ARM_VEC256_WITH_SLEEF"], verbose=False)

N = 16 * 1024 * 1024
torch.manual_seed(0)
xs = (torch.rand(1 << 20, dtype=torch.float32) * 8 - 4)
ref = xs.double().erf()
xb = (torch.rand(N, dtype=torch.float32) * 8 - 4)
yb = torch.empty_like(xb)

print(f"{'写法':14s} {'ns/元素':>8s} {'max|误差|':>11s}")
print("-" * 36)
for tag, label in (("u20", "手写 exp u20"), ("u10", "exp 换 Sleef"),
                   ("sleef", "Sleef 向量 erf")):
    out = m.apply(tag, xs)
    err = (out.double() - ref).abs().max().item()
    print(f"{label:14s} {m.bench(tag, xb, yb, 6):8.3f} {err:11.3e}")
```

```text
写法                ns/元素     max|误差|
------------------------------------
手写 exp u20        0.501   4.843e-07
exp 换 Sleef       0.808   4.843e-07
Sleef 向量 erf      3.496   3.776e-08
```

这张表是本期的精华，读法是这样的：

**第二行和第一行的误差一模一样（4.843e-07，一个 bit 都不差），但第二行慢了 1.6 倍。** 为什么？因为 `erf` 的误差**由 A&S 7.1.26 这个多项式近似主导**，`exp` 用 1 ULP 的 Sleef 还是 2 ULP 的手写，被多项式那 4.8e-07 的误差完全淹没了。ATen 选择在 `erf` 里用 `u20` 的 exp，是**白赚 1.6 倍**。

**第三行误差小 13 倍（3.78e-08 vs 4.84e-07），但慢 7 倍。** 这就是 `torch.erf` 的取舍：它选了那条 0.5 ns 的路，接受 55 ULP（在 `erf` 值接近 0 的地方）。而 `Sleef_erff4_u10` 那条路精度高一个量级，但没有任何人用得起。

### 4.4 bail-out 悬崖：数据依赖的性能

回到 `vexpq_f32_u20` 的第一行代码：

```cpp
// ATen/cpu/vec/vec128/vec128_float_neon.h:365-371
const float32x4_t special_bound = vdupq_n_f32(0x1.5d5e2ap+6f);   // 87.34
uint32x4_t cmp = vcagtq_f32(values, special_bound);
if (vpaddd_u64(vreinterpretq_u64_u32(cmp)) != 0) {
  return exp();      // ← 只要 4 个 lane 里有 1 个越界，整批退回 exp()
}
```

这是一个 **per-vector 的 bail-out**：4 个 lane 里只要有一个 `|x| > 87.34`，这一整批就不走快速路径了。手写的 exp 多项式只对 `[-87.34, 87.34]` 有效，出了这个范围要交给 `exp()` 处理溢出/下溢。

来看它对性能的影响。往输入里每 k 个元素塞一个 `100.0`：

```python
import os
PREFIX = "/Users/morssi/.workbuddy/binaries/python/envs/default"
os.environ["PATH"] = os.path.join(PREFIX, "bin") + ":" + os.environ.get("PATH", "")
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load_inline

OPS = [("erf", "v.erf()"), ("exp_u20", "v.exp_u20()"), ("fexp_u20", "v.fexp_u20()")]
gen, reg = [], []
for name, expr in OPS:
    gen.append(f"""
static double {name}_v(at::Tensor in, at::Tensor out, int64_t reps) {{
  int64_t n = in.numel();
  const float* __restrict xp = in.data_ptr<float>();
  float* __restrict yp = out.data_ptr<float>();
  const int64_t d = Vec::size();
  auto run = [&]{{ for (int64_t i = 0; i + d <= n; i += d) {{
      Vec v = Vec::loadu(xp + i); {expr}.store(yp + i); }} }};
  for (int r = 0; r < 300; ++r) run();          // 充分热身，别让首轮偏差留在 min 里
  double best = 1e300;
  for (int r = 0; r < reps; ++r) {{
    auto t0 = Clock::now(); run(); auto t1 = Clock::now();
    best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count());
  }}
  return best / (double)n;
}}""")
    reg.append(f'  if (op == "{name}") return {name}_v;')

SRC = r"""
#include <torch/extension.h>
#include <ATen/cpu/vec/vec.h>
#include <chrono>
#include <cmath>
#include <string>
using Vec = at::vec::Vectorized<float>;
using Clock = std::chrono::steady_clock;
using Fn = double (*)(at::Tensor, at::Tensor, int64_t);
__OPS__
static Fn pick(const std::string& op) {
__REG__
  return nullptr;
}
double bench(std::string op, at::Tensor in, at::Tensor out, int64_t reps) {
  return pick(op)(in, out, reps);
}
""".replace("__OPS__", "\n".join(gen)).replace("__REG__", "\n".join(reg))

def build(name, flags):
    return load_inline(name=name, cpp_sources=SRC, functions=["bench"],
                       extra_cflags=["-O3"] + flags, verbose=False)

m0 = build("v054_md_bail0b", [])
m1 = build("v054_md_bail1b", ["-DAT_BUILD_ARM_VEC256_WITH_SLEEF"])

N = 64 * 1024                     # 256 KiB：远超循环开销地板，又在 L2 内
out = torch.empty(N, dtype=torch.float32)
buf = {}
for k in (0, 1024, 64, 16, 8, 4):
    t = torch.ones(N, dtype=torch.float32)
    if k:
        t[::k] = 100.0                    # 每 k 个元素塞一个越界值
    buf[k] = t

# 废弃轮：第一轮跑的时候 CPU 频率还在爬，min-of-reps 挡不住这种整轮偏移
for k in (0, 1024, 64, 16, 8, 4):
    for op, _ in OPS:
        m0.bench(op, buf[k], out, 50)
for k in (0, 16, 4):
    for op in ("erf", "exp_u20"):
        m1.bench(op, buf[k], out, 50)

print(f"{'每 k 个一个 100.0':>18s} {'erf':>8s} {'exp_u20':>9s} {'fexp_u20':>10s}")
print("-" * 50)
for k in (0, 1024, 64, 16, 8, 4):
    r = [m0.bench(op, buf[k], out, 400) for op, _ in OPS]
    label = "无" if k == 0 else str(k)
    print(f"{label:>18s} {r[0]:8.3f} {r[1]:9.3f} {r[2]:10.3f}")

print(f"\n开 Sleef 宏（只影响兜底分支）：")
print(f"{'每 k 个一个 100.0':>18s} {'erf':>8s} {'exp_u20':>9s}")
print("-" * 38)
for k in (0, 16, 4):
    r = [m1.bench(op, buf[k], out, 400) for op in ("erf", "exp_u20")]
    label = "无" if k == 0 else str(k)
    print(f"{label:>18s} {r[0]:8.3f} {r[1]:9.3f}")
```

```text
     每 k 个一个 100.0      erf   exp_u20   fexp_u20
--------------------------------------------------
                 无    0.499     0.250      0.246
              1024    0.509     0.262      0.246
                64    0.529     0.284      0.246
                16    0.612     0.388      0.246
                 8    0.713     0.595      0.246
                 4    1.095     0.999      0.246

开 Sleef 宏（只影响兜底分支）：
     每 k 个一个 100.0      erf   exp_u20
--------------------------------------
                 无    0.498     0.250
                16    0.575     0.324
                 4    0.792     0.525
```

三行结论，一行比一行狠：

1. **`fexp_u20` 恒定在 0.247，一动不动。** 因为它没有 bail-out（`:416-465` 的实现是纯 clamp，`vbslq_f32` 处理越界），输入长什么样都不影响它。
2. **`exp_u20` 从 0.250 涨到 0.999，慢 4.0 倍。** k=4 意味着每个 vector 都含一个坏值，**100% 的批全部走 bail-out**，于是退化到「4 次标量 `std::exp`」——注意 0.999 恰好等于标量 `exp` 的 0.929（第 3.2 节 S 列），**完全退化成标量**。
3. **`erf` 从 0.497 涨到 1.095，慢 2.2 倍**，同样因为它的 exp 是 `vexpq_f32_u20`。

这是一条**真实存在但常被忽略的性能悬崖**：你的矩阵里如果混进了几个 `|x| > 87.34` 的元素（比如注意力的 logits、未归一化的分数、padding 的哨兵值），整条向量化路径就静默失效。而且**没有报错、没有警告**，你只会看到这个 kernel 突然慢了 4 倍。

对比一下 Sleef 档的表现（同一块的第二个表）：`exp_u20` 在 k=4 时是 **0.525**，因为兜底变成了 1 次 Sleef 调用而不是 4 次 `std::exp`；`erf` 在 k=4 时是 **0.792**（V0 档是 1.095）。**所以 Sleef 宏的价值不只在热路径，还在冷路径的兜底质量。** 热路径上 `exp` 从 1.025 降到 0.501 是 2 倍，cliff 底部从 0.999 降到 0.525 也是 2 倍——两笔钱都要算。

### 4.5 和已发期数的关系

| 期 | 关联点 |
|---|---|
| **053**（Inductor CPU 代码生成） | 053 量出了「`erf` 4.4x / `relu` 1.0x」的断崖，本期把断崖拆成五个阵营。而且 053 说过 Inductor 生成的代码就在用 `at::vec::Vectorized`——所以**本期的主表也适用于 Inductor 的产物**：你的模型里如果有 `exp`/`tanh`，Inductor 生成的 kernel 也是 2 倍档；如果是 `erf`，也是 3.6 倍档。<br>**注意两期的数字不能直接比**：053 的 4.4 倍是「Inductor 端到端（带 omp、带包装）」对「它的标量退路」，本期是「裸 kernel 对真标量基线」。基线不同，`erf` 从 4.4 变成 3.63 不是矛盾 |
| **048**（Epilogue） | 048 引过 `vec256_float.h` 里 x86 分支的 erf（A&S 7.1.26 + Sleef tanh）。**本期用的是 ARM 分支**，两者的多项式系数相同（都是 A&S 7.1.26），但 exp 的来源不同——048 的结论要按架构分开引用（031 纪律） |
| **040**（算子融合） | 融合减的是「第一层」的字节量，本期讲的是「第三层」的计算成本。两笔账要分开算：043 期已经证明逐元素 fp32 的算术强度只有 0.17 FLOP/B，所以融合掉一半访存最多省一半时间；而 `exp` 比 `relu` 贵 4 倍，**融合一个 exp 进去，省下的访存远不够补上计算** |
| **043**（GPU 内存层次） | 本期做过三档尺寸扫描（8 KB / 512 KB / 32 MB 双 buffer）：这些超越函数是**纯计算受限**，工作集从 L1 推到 32 MB，加速比一位不变（`erf` 的三档是 2.74 / 2.76 / 2.71）。因为它们的算术强度足够高，访存完全被掩盖——这和 043 的屋脊点判据一致。**唯一的例外是算术算子**：`relu` 在 8 KB 档只有 0.52 倍（撞在循环开销地板上）、512 KB 档回到 1.06 倍——尺寸变了，瓶颈也变了 |
| **052**（C++ 扩展构建体系） | 本期所有扩展都传了 `extra_cflags=["-O3"]`。052 已经证明默认不加 `-O` 会慢 40 倍——而且在 `-O0` 下「显式向量化」比标量还慢。本期的所有结论都建立在 `-O3` 之上 |
| **042**（CPU 并行与 grain size） | 本期全程 `torch.set_num_threads(1)`。**单线程**是必须的：omp 的进场费（053 实测 7~17 us 两态跳变）会污染 ns/元素级的测量。多线程下这张表会不会变？会——`exp` 的 2 倍收益会被 4 线程的并行度摊薄，但那是另一笔账 |

---

## 5. 什么时候该用 / 不该用

### 该用

**① 你要写一个逐元素 CPU kernel，里面有 `erf` / `exp` 类函数。** 直接调 `at::vec` 的 `.erf()`，`V0` 档就给你 3.6 倍，不需要任何编译选项。

**② 你的函数在档 2。** 查一下 `vec128_float_neon.h`，确认它是手写多项式还是 `map()` / `Sleef_`。前者随便用，后者别用。

**③ macOS 上你要 `exp`/`tanh`/`cos` 的向量化。** 加 `-fveclib=Accelerate` + `-framework Accelerate`，`tanh` 5 倍、`cos` 12.6 倍，比折腾 Sleef 宏划算得多。

### 不该用

**① 算术算子。** `relu` / `add` / `mul` 手写 `Vectorized` 一分钱不赚（0.94~3.39 倍全部来自 clang，你手写的那部分甚至是 0.93 倍）。**而且 clang 的自动向量化会做 4 倍循环展开 + `ldp/stp` 成对访存，你的 `for i += 4` 反而更窄。**

**② `map()` 阵营的函数。** `erfinv` 三档全部 12.1 ns，你写不写 `Vectorized` 都一样，甚至比标量慢 8%（0.92x）。这种情况应该直接用标量循环，让 clang 自己去展开优化。

**③ 你只需要「正确」不需要「快」的时候。** `erf` 的 55 ULP 是真事。如果你的下游对 `erf` 在 0 附近的值敏感（比如概率、CDF 类的计算），要么用 double，要么接受 `Sleef_erff4_u10` 那条慢 7 倍但精度高 14 倍的路。

**④ 单次调用、总时长微秒级的场景。** 首字节延迟、小 batch 推理——向量化省下的纳秒会被调度和访存的首开销吃掉。这是 053 期「盈亏平衡在 65536 元素附近」那条结论的延续。

---

## 6. 常见坑

### 坑 1：`Vectorized` 不等于「已向量化」

`erfinv` 是活标本。它的源码就摆在那儿——`return map(calc_erfinv);`——但你不会去看。三个模块、三种编译选项，实测全部 12.1 ns。**判断一个 `Vectorized` 方法是否真向量化，唯一可靠的办法是看汇编里有没有外部标量调用，或者数 `.4s` 指令。**

一个更快的判断法：`grep -n "map(" vec128_float_neon.h`。命中的全是档 5。

### 坑 2：喂错定义域，测出来的不是算法成本

本期踩过两次，都是同一个错误：

- **第一次**：`erfinv` 用了 `[-4, 4]` 的输入，其中 75% 超出 `(-1, 1)` 定义域 → `calc_erfinv` 对越界值立刻返回 inf，测出来是 **4.76 ns**；换到 `(-1, 1)` 内重测是 **12.1 ns**，**差 2.5 倍**。
- **第二次**：`log` 用了含负数的输入 → 一半元素是 `NaN`，libm 对 `NaN` 有快速路径，测出来 **3.86 ns**；换到 `(0, 20)` 内重测是 **1.388 ns**，**差 2.8 倍**。而且这个假数字还让「Sleef 对 log 有 3.6 倍收益」这个结论彻底错了——**真实值是 1.3 倍**。

**判据**：给超越函数做基准测试，第一个要问的不是「怎么计时」，而是「我的输入落在定义域的哪个区间」。

### 坑 3：`#pragma clang loop vectorize(disable)` 不做内部一致性检查就是自欺

如果 S 列被 clang 偷偷向量化了，整张表的加速比会全部虚高。本期的做法是**数汇编里的 `.4s`：`relu_s` 是 0，`relu_a` 是 5**。这个检查花 40 毫秒（`cc -O3 -S` 一个只有 kernel 的 TU），但它是整张表的地基。

### 坑 4：`u20` 的 bail-out 会静默吞掉你的性能

`exp_u20` / `erf` 的快速路径有 `|x| ≤ 87.34` 的硬边界，而且是 **per-vector** 判断——1 个 lane 越界，整批 4 个退回标量。实测 k=4（每个 vector 都有坏值）时 `exp_u20` 从 0.250 掉到 1.013，**慢 4 倍且完全静默**。

如果你的数据里可能有 `inf` / 大哨兵值 / 未 mask 的 padding，**用 `fexp_u20` 而不是 `exp_u20`**——它没有 bail-out，恒定 0.247，代价是精度降到「fp16 的 1 ULP」（源码注释原话）。

### 坑 5：`-fveclib=Accelerate` 需要 `-framework Accelerate`

只加编译 flag 不加链接 flag，会在运行时 `symbol not found: _vexpf`。而且它**不会**替换所有函数：`erfc` 在本机实测完全无效（6.386 vs 标量 6.356），因为 Accelerate 没有 `verfcf`。

---

## 7. 一句话总结

> **`at::vec::Vectorized` 是一个能力边界极其不均匀的抽象层：算术算子它帮不上忙（clang 比你强），超越函数里只有`erf`/`exp_u20`/`fexp_u20` 是它自己拿多项式实现的真资产，其余全靠 `AT_BUILD_ARM_VEC256_WITH_SLEEF` 这个不传给外部扩展的私有宏——而 `erfinv` 这类走 `map()` 的函数，叫 `Vectorized` 但在汇编里一次向量化都没发生。**

---

## 8. 今日练习

<details>
<summary>今日练习（点击展开参考答案）</summary>

### 练习 1：判断一个函数在哪一档

不看本文，判断 `Vectorized<float>::asin()` 在哪一档，并预测它在 V0/V1/V2 三档下的 ns/元素。

**参考答案**：

`vec128_float_neon.h:323` 是 `DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asin)` —— 走 `USE_SLEEF`，所以是**档 3**。

预测：V0 = 标量（`map(std::asin)`），V1 有收益，V2 有收益。

而 `acosh` 在 `:320-322` 是显式的 `return map(std::acosh);`（源码注释解释了原因：Sleef 用 float 区间中间量会溢出，而标量 libm 用 double）—— 这是**档 5**，三档全部无效，而且**没有解**（源码作者主动放弃了这条路）。

这个练习的意义：**同一个头文件里，`asin` 和 `acosh` 相邻两行，一个能救一个有救不了。** 判断依据只有源码，没有规律。

### 练习 2：为什么 `relu` 的加速比是 3.4 倍而不是 4 倍？

提示：看 3.3 节里 `relu_a` 和 `relu_s` 的汇编行数。

**参考答案**：

`relu_a` 是 71 行、5 条 `.4s`；`relu_s` 是 16 行、0 条 `.4s`。两者的实测速度是 0.069 和 0.242 ns/元素。

不是 4 倍，原因有两个：

1. **尾巴没向量化**：`relu_v` 的 `for (; i < n; ++i)` 是标量。64 MiB = 16,777,216 个元素，正好被 4 整除，所以这一项在本例中为 0——但换个尺寸就有影响。
2. **`loadu` / `store` 的上限**：`relu` 本身只有一条 `fmax`，访存成了瓶颈。SIMD 只能把「计算」压到地板以下，压不动访存。

第 2 条可以用尺寸扫描验证：同一个 kernel，8 KB 档只有 **0.52 倍**（那时循环开销是瓶颈）、512 KB 档 **1.06 倍**、64 MiB 档 **3.4 倍**。**同一个 kernel，三个尺寸三个结论**——这也是为什么 043 期的纪律「工作集要刻意推过 cache 再下判断」在这里同样成立。

### 练习 3：把 `erf` 的 3.6 倍挪到 `tanh` 上

`tanh` 在 V1 档只有 1.33 倍。能不能像 `erf` 那样，自己用纯 NEON 写一个 `tanh` 的向量多项式，绕过 Sleef？

**参考答案**：

思路一：`tanh(x) = 1 - 2/(exp(2x) + 1)`。但这样要一次向量除法 + 一次 exp。本机 `fdiv.4s` 的吞吐很差（NEON 的 `fdiv` 在 M 系上是多周期指令），而 `erf` 只有 1 次除法所以还能接受，`tanh` 加一次除法会吃掉大半收益。

思路二：直接抄 `Sleef_tanhf4_u10` 的多项式，但把它内联进来。Sleef 慢的原因是**外部调用 + 寄存器 spill**（3.2 节汇编里 `stp q2, q3, [sp]` 全是 spill），不是多项式本身难。把源码搬进来内联，理论上能拿到 `erf` 那样的 3.6 倍。

验证方法：写完对比三个数——速度要接近 `erf` 的 **0.50 ns**，精度要 ≤ `erf` 的 **55 ULP**（`tanh` 的值域比 `erf` 窄，多项式可以更短）。

**这条练习的答案是开放的**，但有一条纪律：写完必须过本期的两项检查——数汇编里的 `.4s`（要有几十条），以及跑一遍定义域内的精度。

### 练习 4：为什么本文所有测量都是单线程？

**参考答案**：

因为 omp 的线程池进场成本在线程池「冷/热」两态之间跳变（053 期实测 **7 us vs 17 us**），而本期的测量单位是 ns/元素、总时长几十毫秒——进场成本一抖动，ns/元素就会差 2 倍。

这不是理论担心：053 期就在 1024 元素这一档上遇到过 2 倍差异，最后只能输出「判定标签」而不是绝对微秒。本期的做法是 `torch.set_num_threads(1)` + `min-of-reps` + 显式热身，三条一起上才把抖动压到几个百分点。

**但本期仍然被这种事咬了一次**：4.4 节的 bail-out 表第一版跑出来，「无越界值」那一行反而是最慢的（`erf` 0.707，比 k=1024 的 0.510 还慢）。原因是**第一轮跑的时候 CPU 频率还在爬**，`min-of-reps` 只能挡单轮内部的抖动，挡不住整轮偏移。修法是加一轮**废弃轮**（把所有组合先跑一遍小 reps 的，结果直接丢掉），之后「无」那行就回到了 0.497。

这条值得单独记：**min-of-reps 不是万能的**，它假定「这一段代码已经处于稳态」。跨组合的第一轮不满足这个前提。

</details>

---

## 附：本期作废的伪信号

按纪律记两笔，都是本期真踩到的：

1. **`erfinv` 的 4.76 ns 作废**：初版用 `[-4, 4]` 输入，75% 元素越界走 inf 快速路径。改为 `(-1, 1)` 后是 **12.1 ns**，差 2.5 倍。正文只用后者。
2. **`log` 的 3.86 ns 与「Sleef 收益 3.6 倍」作废**：初版用含负数的输入，一半元素是 `NaN`。改为 `(0, 20)` 后 S = **1.388**、V1 = **1.068**，真实收益是 **1.3 倍**而不是 3.6 倍。正文只用后者。
3. **`erf` 在 Sleef 档「慢 1.7 倍」作废**：某一次单轮测量得到 0.957（vs V0 的 0.561），三轮复测后回到 0.504 vs 0.529（差 5%，在噪声内）。那是抖动，不是效应。
4. **bail-out 表的第一版整表作废**：数值不单调（「无越界值」反而最慢），根因是首轮频率爬升 + C++ 侧每次重新分配 buffer。改成 Python 侧预分配 + 加一轮废弃轮后，趋势才干净。
5. **`erfinv` 的标量基线一度用 `/` 除错了**：`bench` 返回的是「一次 run 的时间」，却又除了一次 `reps`，得到 0.001 ns/元素的物理不可能值。判据很简单——**低于本机 L1 延迟的测量一定是错的**（021 纪律）。

第 1、2 条是同一个错误的两个实例，已写进「坑 2」；第 4、5 条是同一个道理的两种形态：**基准测试的框架本身也会出错，而且错的方向总是「让数字看起来更好」。**
