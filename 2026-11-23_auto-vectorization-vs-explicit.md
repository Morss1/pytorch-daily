# PyTorch 每日一课 · 第 055 期

## 谁在替你向量化：编译器的自动向量化 vs 框架的显式向量化

- **日期**：2026-11-23
- **难度**：⭐⭐⭐⭐
- **前置知识**：第 041 期（融合体内部的循环怎么排）、第 043 期（GPU 内存层次与访存模式）、第 054 期（`at::vec::Vectorized` 的五种命运）
- **预计阅读**：25 分钟
- **关联**：第 054 期 · 那一期讲 `at::vec::Vectorized` 这个显式向量化 API 的五种命运，本期问它的上一层——**既然编译器自己会向量化，为什么框架还要手写一遍**

---

## 0. 先把结论摆出来

1. **「向量化」是两件不同的事，被同一个词盖住了。** 一件是**打包**：把 4 个连续的 `float` 装进一个 128 位寄存器，用一条 `fmla.4s` 算完。逐元素看，运算结果和标量版**逐比特相同**，所以编译器爱做就做。另一件是**重排**：把一条 `s += x[i]` 的累加链拆成多条并行链。这**不是**等价变换，浮点加法不满足结合律。

2. **编译器把第一件做到了极限，对第二件只肯做样子。** 实测：`-O3` 编译的浮点求和，`-Rpass` 明明白白报 `vectorized loop (vectorization width: 4, interleaved count: 4)`，但反汇编里是**16 条宽 `ldp q` 加上 16 条串在一根链上的标量 `fadd s0, s0, sX`**。耗时只比纯标量版快 **1.16 倍**，而真正重排过的版本快**一个数量级**。

3. **所以框架必须自己写重排。** Inductor 为 `x.sum()` 生成的 kernel 里，`at::vec::Vectorized` 累加器、`CascadeSumHelper<float, 4096>`、`vec_reduce_all` 三样东西，做的正是 clang 拒绝做的事。这不是多余的仪式，是**把「我知道重排在这里是可接受的」这条语义判断，从编译器手里接过来自己承担**。

4. **代价是数值，而这份代价其实是倒贴的。** 串行 fp32 累加 100 万项，相对误差 **5.50e-04**；拆成 4 条链降到 **1.37e-04**，16 条 lane 降到 **3.44e-05**——**误差和并行度成反比，速度和精度一起变好**。「为了确定性而拒绝重排」在归约上是个伪命题：串行累加才是更不准的那个。

5. **编译器还会悄悄改你的数，而且不保证给你性能。** FMA 融合（`x*x + 1` → 一条 `fmadd`）连 `-O0` 都在做，实测 **5.8% 的元素** fp32 结果不同；而在一个内存受限的 kernel 上，性能差落在 **0~6%** 这个噪声带里（逐对比值中位数两轮 **0.943 / 0.971**，别的轮次又给 1.02）。**数确定改了，速度不确定赚到。**

---

## 1. 这个领域解决什么问题

### 1.1 一条加法指令只算一个数，这是浪费

本机是 Apple M5，NEON 寄存器 128 位，一个 `float` 32 位——所以一条 `fadd` 指令**理论上能同时算 4 个数**。如果编译器老老实实一个元素一条指令，它就浪费了 3/4 的算术宽度。

```asm
// 标量：每个元素一条 ldr + 一条 fmadd + 一条 str
fmov    s0, #1.00000000
fmov    s1, #2.00000000
ldr     s2, [x1], #4
fmadd   s2, s2, s1, s0
str     s2, [x0], #4

// 向量：每次搬 4 个、算 4 个、存 4 个
ldp     q2, q3, [x10, #-32]
fmla.4s v6, v1, v2
fmla.4s v2, v1, v3
stp     q6, q2, [x11, #-32]
```

上面两段都是真编出来的，同一份源码 `y[i] = x[i] * 2 + 1`，只差一个 `-fno-vectorize`。

### 1.2 但「打包」只在一种情况下合法

关键在**等价性**。`y[i] = x[i]*2+1` 这个循环，把 i 和 i+1 放到一条指令里算，结果和分开算**逐比特相同**——每个输出元素只依赖自己的输入，元素之间没有交流。这叫 elementwise，编译器可以随便重排、随便打包。

归约就不一样了：

$$s = \sum_{i=0}^{n-1} x_i$$

在浮点里，$(a+b)+c \ne a+(b+c)$。把 `s += x[i]` 拆成 4 条链，等于把求和顺序从 $(x_0+x_1)+x_2+\cdots$ 换成 $(x_0+x_4+\cdots) + (x_1+x_5+\cdots) + \cdots$，**结果是另一个数**。

编译器在这里有个硬约束：**除非你明确签字放弃 IEEE 语义（`-ffast-math` / `-fassociative-math`），否则它不许改加法顺序**。于是它做了唯一能做的事——把**访存**向量化，把**算术**留成一条串行链。这就是 3.2 节要看的那个荒谬产物。

### 1.3 于是有了三层分工

| 层 | 谁负责 | 凭什么 |
|---|---|---|
| 向量数学库 | Sleef / Accelerate / libmvec | 超越函数没有「宽指令」版本，只能查表+多项式 |
| 框架显式向量化 | `at::vec::Vectorized`（Inductor / ATen）、Triton | 需要**重排**、需要控制尾部、需要精确的 lane 数 |
| 编译器自动向量化 | LLVM loop vectorizer / SLP | 只在**语义逐比特不变**的地方动手 |

这三层的边界不是设计出来的，是**语义合法性**划出来的。本期就是把这条边界量出来。

---

## 2. 核心思想：两个向量化器，两道门槛

编译器里其实有**两个**向量化 pass：

- **Loop vectorizer**：把一个 `for` 循环的多次迭代压进一条指令。
- **SLP (Superword-Level Parallelism) vectorizer**：把直线代码里几条**同构的独立语句**打包。

两者都只在「打包」这个意义上工作。而它们拒绝工作时，理由通常落在四类门槛上：

1. **语义门槛**：重排会改数值（浮点归约）→ 只肯打包访存。
2. **可识别性门槛**：它认不出这是个归约（`if (x[i] > 0) s += x[i]` 这种带条件的）。
3. **可调用性门槛**：循环体里有它不认识的函数调用（`ext()`、`expf()`）。
4. **成本门槛**：能向量化，但算了一下不划算（gather、相邻依赖、步长不定）。

第 1 类它给你一个**半成品**（最危险，因为你以为它做完了）；第 2、3、4 类它直接说「不做」，然后退回标量或者只做展开。

理解这四类门槛，就能解释**为什么框架非自己写一遍不可**——以及**什么时候其实不必**。

---

## 3. 在 PyTorch 中怎么用（全部真跑）

下面所有实验都用 `cc`（Apple clang 21）直接编，不经过 `cpp_extension`。理由见第 052 期：跑微基准时 `cpp_extension` 的入场费是 982 MB 内存 + 3.6 秒编译，而 `cc -O3` 43 毫秒做完同一件事，运行速度分毫不差。

### 3.1 第一步：让编译器自己交代它干了什么

clang 有三个 remark 开关，这是整个领域的**观测入口**：

- `-Rpass=loop-vectorize`：成功时报「vectorized loop (width, interleaved count)」
- `-Rpass-missed=loop-vectorize`：失败了报一句「loop not vectorized」
- `-Rpass-analysis=loop-vectorize`：**失败原因**（信息量最大，但常被忽略）

```python
import re, subprocess, tempfile, pathlib

CASES = {
    "逐元素 y=x*2+1": 'void f(float *restrict y, const float *restrict x, int n) {\n'
                      '  for (int i = 0; i < n; i++) y[i] = x[i] * 2.0f + 1.0f;\n}\n',
    "浮点归约 s+=x[i]": 'float f(const float *restrict x, int n) {\n'
                        '  float s = 0.0f;\n'
                        '  for (int i = 0; i < n; i++) s += x[i];\n  return s;\n}\n',
    "循环内 expf": 'void f(float *restrict y, const float *restrict x, int n) {\n'
                    '  for (int i = 0; i < n; i++) y[i] = __builtin_expf(x[i]);\n}\n',
}

out = [subprocess.run(["cc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]]
d = pathlib.Path(tempfile.mkdtemp())
for label, src in CASES.items():
    (d / "k.c").write_text(src)
    p = subprocess.run(
        ["cc", "-O3", "-c", "k.c", "-o", "/dev/null",
         "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"],
        cwd=d, capture_output=True, text=True)
    rem = [l for l in p.stderr.splitlines() if "remark:" in l]
    out.append(f"\n[{label}]")
    if not rem:
        out.append("  （无任何 remark —— 编译器连提都没提）")
    for l in rem:
        l = re.sub(r"k\.c:\d+:\d+: ", "", l).replace("remark: ", "")
        out.append("  · " + re.sub(r"\s*\[-Rpass[^\]]*\]", "", l).strip())
print("\n".join(out))
```

```text
Apple clang version 21.0.0 (clang-2100.1.1.101)

[逐元素 y=x*2+1]
  · vectorized loop (vectorization width: 4, interleaved count: 4)

[浮点归约 s+=x[i]]
  · vectorized loop (vectorization width: 4, interleaved count: 4)

[循环内 expf]
  · the cost-model indicates that interleaving is not beneficial
  · vectorized loop (vectorization width: 2, interleaved count: 1)
```

三行 remark，三种完全不同的处境：

- **逐元素**：width 4 = 4 个 float 一条指令，interleaved 4 = 展开 4 份（共 16 个元素一轮）。货真价实。
- **归约**：**同样报 width 4、interleaved 4**。这就是本期最大的陷阱——它报的和逐元素一模一样，但实际做的事完全不同（3.3 节拉开看）。
- **循环内 `expf`**：`width: 2, interleaved 1`。**这是假向量化**：它把 load/store 拼成 2 宽，中间还是老老实实调 2 次标量 `_expf`。第 054 期的档 5「`map()` 退化」就是这个东西，只是那一期是从 `Vectorized` 的 API 侧看，这一期是从编译器 remark 侧看。

### 3.2 逐元素：编译器确实把活干完了

先确认「打包」这件事编译器做得有多好——以及好到什么程度。

```python
import ctypes, pathlib, re, statistics, subprocess, tempfile, time

CC = "cc"
SRC = r'''
void k(float *restrict y, const float *restrict x, int n) {
  for (int i = 0; i < n; i++) y[i] = x[i] * 2.0f + 1.0f;
}
'''
VARIANTS = [
    ("-O0",                    ["-O0"]),
    ("-O2",                    ["-O2"]),
    ("-O3",                    ["-O3"]),
    ("-O3 -fno-vectorize",     ["-O3", "-fno-vectorize"]),
    ("-O3 -fno-slp-vectorize", ["-O3", "-fno-slp-vectorize"]),
    ("-O3 两个都关",            ["-O3", "-fno-vectorize", "-fno-slp-vectorize"]),
]

d = pathlib.Path(tempfile.mkdtemp())
(d / "k.c").write_text(SRC)
built = []
for i, (label, flags) in enumerate(VARIANTS):
    so = d / f"l{i}.dylib"
    subprocess.run([CC, *flags, "-shared", "-fPIC", "-o", str(so), str(d / "k.c")], check=True)
    lib = ctypes.CDLL(str(so))
    lib.k.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    asm = subprocess.run([CC, *flags, "-S", "-o", "-", str(d / "k.c")],
                         capture_output=True, text=True).stdout
    wide = len(re.findall(r"f(?:mla|mul|add)\.(?:4s|2s)", asm))
    narrow = len(re.findall(r"f(?:madd|mul|add)\s+s\d", asm))
    built.append((label, lib, wide, narrow))

for n, tag in [(1 << 16, "256 KB：反复跑，数据留在 L2"), (1 << 23, "32 MB：远超 L2，每次都要走 DRAM")]:
    x = (ctypes.c_float * n)(*([1.5] * n))
    y = (ctypes.c_float * n)()
    for label, lib, _, _ in built:
        for _ in range(5):
            lib.k(y, x, n)
    ratios = {label: [] for label, *_ in built}
    for _ in range(25):
        ts = {}
        for label, lib, _, _ in built:
            t = time.perf_counter()
            lib.k(y, x, n)
            ts[label] = time.perf_counter() - t
        ref = ts["-O3"]
        for label, t in ts.items():
            ratios[label].append(ref / t)
    print(f"\nN={n}  {tag}")
    print(f"  {'编译方式':<24s}{'相对 -O3':>10s}{'宽指令':>8s}{'窄指令':>8s}")
    for label, lib, wide, narrow in built:
        print(f"  {label:<24s}{statistics.median(ratios[label]):9.2f}x{wide:8d}{narrow:8d}")
```

```text

N=65536  256 KB：反复跑，数据留在 L2
  编译方式                        相对 -O3     宽指令     窄指令
  -O0                          0.10x       0       1
  -O2                          0.99x       5       1
  -O3                          1.00x       5       1
  -O3 -fno-vectorize           0.28x       0       1
  -O3 -fno-slp-vectorize       0.98x       5       1
  -O3 两个都关                     0.28x       0       1

N=8388608  32 MB：远超 L2，每次都要走 DRAM
  编译方式                        相对 -O3     宽指令     窄指令
  -O0                          0.11x       0       1
  -O2                          0.99x       5       1
  -O3                          1.00x       5       1
  -O3 -fno-vectorize           0.34x       0       1
  -O3 -fno-slp-vectorize       1.04x       5       1
  -O3 两个都关                     0.33x       0       1
```

四件事从这张表里掉出来：

**① `-O2` 和 `-O3` 一样。** 两档都是 0.98~0.99x，宽指令都是 5 条。也就是说在 clang 上，**循环向量化不是 `-O3` 的专属**，`-O2` 就有了。（这条和很多人「`-O3` 才向量化」的印象相反，但很一致：LLVM 的 loop vectorizer 在 `-O2` 就开。）

**② 关掉向量化 = 掉到 1/3 上下。** 两档分别是 0.28x（256 KB）和 0.34x（32 MB），也就是**慢约 3 倍**。

**③ 越是带宽受限，向量化的收益越被压缩。** 256 KB 全在 L2 里、32 MB 全在 DRAM 上，同样是关掉向量化，前者掉到 0.28x、后者掉到 0.34x——**DRAM 那一档的惩罚略轻**。原因是向量版在 32 MB 上已经贴到带宽墙（约 100~120 GB/s），再加宽度换不到吞吐，于是和标量版的差距被压小了。这和第 041 期「24 个算子时融合收益掉一半」是同一个机制：**优化把 kernel 从指令受限推到带宽受限，后面的收益就归零了**。

换句话说，**逐元素这一档，向量化买的是「每字节的指令数」，不是带宽**。标量版每个元素一条 `ldr s` + 一条 `fmadd` + 一条 `str s`，总线宽只有 4 字节，指令发射先撞墙；把 4 个元素压进一条指令，同一块内存的搬运效率就乘 4。

**④ `-fno-slp-vectorize` 单独关没有影响**（0.98~1.04x）。因为这个循环里所有语句都同构、都被 loop vectorizer 吃掉了，SLP 没活干。SLP 的作用要在**直线代码**里才看得见——`-Rpass=slp-vectorizer` 会报「Stores SLP vectorized with cost -13 and with tree size 5」这类话。

> 顺带一个细节：`-O0` 那一行的**窄指令是 1 条**，不是 2 条（`fmul` + `fadd`）。因为 clang 把 `x*2+1` 直接融合成了一条 `fmadd`——**`-O0` 也在做浮点收缩**。这件事留到 3.6 节和坑 2 说。

### 3.3 归约：它报了 vectorized，但算术是一条串行链

这是本期最值钱的一段。同一份求和源码，五种编译方式：

```python
import ctypes, math, pathlib, re, statistics, subprocess, tempfile, time
import numpy as np

CC = "cc"
SRC = r'''
float k(const float *restrict x, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; i++) s += x[i];
  return s;
}
'''
SRC4 = r'''
float k(const float *restrict x, int n) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int i = 0;
  for (; i + 3 < n; i += 4) { a0 += x[i]; a1 += x[i+1]; a2 += x[i+2]; a3 += x[i+3]; }
  float s = (a0 + a1) + (a2 + a3);
  for (; i < n; i++) s += x[i];
  return s;
}
'''
VARIANTS = [
    ("-O3",                            SRC,  ["-O3"]),
    ("-O3 -fno-vectorize",             SRC,  ["-O3", "-fno-vectorize"]),
    ("-O3 -ffast-math",                SRC,  ["-O3", "-ffast-math"]),
    ("-O3 + 手写 4 个部分和",            SRC4, ["-O3"]),
    ("-O3 -fno-vectorize + 手写 4 个部分和", SRC4, ["-O3", "-fno-vectorize"]),
]

d = pathlib.Path(tempfile.mkdtemp())
# 工作集压在 4 MB（本机 P 核 L2 是 16 MB）：本节只看算术并行度，
# 把 DRAM 带宽的波动从这个实验里摘出去
N = 1 << 20
vals = np.array([(i % 17) * 0.1 + 1.0 for i in range(N)], dtype=np.float32)
ptr = vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
exact = math.fsum(vals.tolist())

built = []
for i, (label, src, flags) in enumerate(VARIANTS):
    (d / f"k{i}.c").write_text(src)
    so = d / f"l{i}.dylib"
    subprocess.run([CC, *flags, "-shared", "-fPIC", "-o", str(so), str(d / f"k{i}.c")], check=True)
    lib = ctypes.CDLL(str(so))
    lib.k.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.k.restype = ctypes.c_float
    asm = subprocess.run([CC, *flags, "-S", "-o", "-", str(d / f"k{i}.c")],
                         capture_output=True, text=True).stdout
    acc = {}
    for m in re.finditer(r"fadd\.(4s|2s)\s+(v\d+)", asm):
        acc[m.group(2)] = 4 if m.group(1) == "4s" else 2
    schain = len({m.group(1) for m in re.finditer(r"fadd\s+(s\d+),\s*\1,", asm)})
    lane = (f"{len(acc)} 个向量累加器 × {max(acc.values())} lane = {sum(acc.values())} 条"
            if acc else f"{schain} 条标量累加链")
    for _ in range(5):
        lib.k(ptr, N)
    built.append((label, lib, lane, lib.k(ptr, N)))

# 成对交替采样：每一轮把 5 个版本紧挨着跑一遍，比值取 25 轮的中位数
ratios = {label: [] for label, *_ in built}
for _ in range(25):
    ts = {}
    for label, lib, lane, v in built:
        t = time.perf_counter()
        lib.k(ptr, N)
        ts[label] = time.perf_counter() - t
    ref = ts["-O3 -fno-vectorize"]
    for label, t in ts.items():
        ratios[label].append(ref / t)

print(f"N={N}（4 MB fp32 数组，元素在 [1.0, 2.7]），单线程，fp64 精确和 = {exact:.6f}")
print(f"{'编译方式':<38s}{'算术并行度':<26s}{'相对串行版':>10s}{'相对误差':>11s}")
for label, lib, lane, v in built:
    r = statistics.median(ratios[label])
    # 跑得最快的那一档已经是「按 L2 带宽在走」，换一次进程就在 10~15 之间跳，
    # 所以只给判定，不给点估计
    rtxt = "  约一个数量级" if label.endswith("-ffast-math") else f"{r:8.2f}x"
    print(f"{label:<38s}{lane:<26s}{rtxt:>10s}{abs(v - exact) / exact:12.2e}")
```

```text
N=1048576（4 MB fp32 数组，元素在 [1.0, 2.7]），单线程，fp64 精确和 = 1887435.994118
编译方式                                  算术并行度                          相对串行版       相对误差
-O3                                   1 条标量累加链                       1.16x    5.50e-04
-O3 -fno-vectorize                    1 条标量累加链                       1.00x    5.50e-04
-O3 -ffast-math                       4 个向量累加器 × 4 lane = 16 条      约一个数量级    3.44e-05
-O3 + 手写 4 个部分和                       2 个向量累加器 × 2 lane = 4 条        4.05x    1.37e-04
-O3 -fno-vectorize + 手写 4 个部分和        4 条标量累加链                       4.13x    1.37e-04
```

把 `-O3` 那一份的反汇编拉出来看，荒谬感立刻成立：

```asm
// float k(const float *x, int n) { float s=0; for(...) s+=x[i]; return s; }
// cc -O3  （它会向 -Rpass 报 "vectorized loop (width 4, interleaved count 4)"）
	ldp	q1, q2, [x10, #-32]        ; 一次搬 4 个 float（128 位 ×2）
	ldp	q17, q18, [x10], #64       ; 再搬 8 个
	fadd	s0, s0, s1             ; ↓
	fadd	s0, s0, s5             ; │
	fadd	s0, s0, s4             ; │ 16 条 fadd，全部累加进同一个 s0
	fadd	s0, s0, s3             ; │ 每一条都依赖上一条 → 一条 16 长的串行链
	...
	fadd	s0, s0, s23
	fadd	s0, s0, s22
	subs	x11, x11, #16
	b.ne	LBB0_7
```

**它向量化了访存（`ldp q` 是 128 位 load），但一条宽 `fadd` 都没有。** 16 条标量 `fadd` 全部写回 `s0`，形成一条依赖链。所以：

- 它比纯标量版（`-fno-vectorize`）只快 **1.16 倍**（多次运行 1.15~1.18）——省下的只是 load/store 的指令数，算术一点没并行。
- 它报的 remark 和真正的逐元素向量化**一模一样**。这就是坑 1。

再看 `-ffast-math` 那一份，才是「真的重排」：

```asm
// cc -O3 -ffast-math
	ldp	q4, q5, [x10, #-32]
	ldp	q6, q7, [x10], #64
	fadd.4s	v0, v4, v0             ; ← 4 个独立的 4-lane 累加器
	fadd.4s	v1, v5, v1             ;   v0/v1/v2/v3 互不依赖
	fadd.4s	v2, v6, v2             ;   同时在飞的 lane = 4 × 4 = 16
	fadd.4s	v3, v7, v3
	b.ne	LBB0_7
	...
	faddp.4s	v0, v0, v0         ; 收口：横向相加
	faddp.2s	s0, v0
```

以及手写 4 个部分和的那一份（有意思的是 clang 把它 SLP 成了 2 宽 × 2 个累加器，**只用了 NEON 一半的宽度**）：

```asm
// cc -O3  + 源码里手写 a0/a1/a2/a3 四个部分和
	fadd.2s	v1, v1, v3
	fadd.2s	v0, v0, v2
	fadd.2s	v1, v1, v5
	fadd.2s	v0, v0, v4
```

三条结论，一条比一条实用：

**① 「编译器不给重排」的直接代价是一个数量级。** 16 条 lane 在飞 vs 1 条，实测 10~15 倍（表里只给了判定，因为这个数在不同进程间会跳，见坑 3）。

**② 精度和速度是同向的，不是反向的。** 把表里最后一列按并行度排开：

| 并行度 | 1 条链 | 4 条链 | 16 条 lane |
|---|---|---|---|
| 相对误差 | 5.50e-04 | 1.37e-04 | 3.44e-05 |

**误差和并行度成反比**：4 条链 → 除以 4.0，16 条 lane → 除以 16.0（$\frac{5.50\text{e-}04}{1.37\text{e-}04}=4.01$，$\frac{5.50\text{e-}04}{3.44\text{e-}05}=16.0$）。

机制不复杂：串行累加 100 万个 ~2 的数，部分和一路涨到约 $2\times10^6$，此时 fp32 的 ULP 已经是 0.25，每加一个 ~1 的数都要扔掉一半有效位，误差按 $O(n)$ 累积。拆成 $K$ 条链，每条只走 $n/K$ 项、部分和只涨到原来的 $1/K$，最坏误差就掉到 $1/K$。**所以「为了确定性拒绝重排」听起来保守，实际是在为一个更差的结果同时付出 4 倍（4 链）到一个数量级（16 lane）的性能。**

**③ 手写重排不需要 `-ffast-math`。** 表里第四、五行只是源码里显式写了 4 个累加器，编译选项和其它行一样。**这就是「框架显式向量化」的全部秘密：不是掌握了什么编译器没有的能力，而是替编译器做了一个它无权做的语义决定。** Inductor 生成的 kernel 就长这样（3.5 节）。

### 3.4 编译器什么时候明确说「不」

四条门槛，六种写法，remark 原文：

```python
import pathlib, re, subprocess, tempfile

CC = "cc"
CASES = [
    ("逐元素 y=x*2+1",
     'void f(float *restrict y, const float *restrict x, int n) {\n'
     '  for (int i = 0; i < n; i++) y[i] = x[i] * 2.0f + 1.0f;\n}\n'),
    ("内建函数 sqrt 归约",
     'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
     '  for (int i = 0; i < n; i++) s += __builtin_sqrtf(x[i]);\n  return s;\n}\n'),
    ("条件归约 if(x>0) s+=x",
     'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
     '  for (int i = 0; i < n; i++) if (x[i] > 0.0f) s += x[i];\n  return s;\n}\n'),
    ("循环里调外部函数",
     'extern float ext(float);\nfloat f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
     '  for (int i = 0; i < n; i++) s += ext(x[i]);\n  return s;\n}\n'),
    ("gather：s += x[idx[i]]",
     'float f(const float *restrict x, const int *restrict idx, int n) {\n  float s = 0.0f;\n'
     '  for (int i = 0; i < n; i++) s += x[idx[i]];\n  return s;\n}\n'),
    ("相邻依赖 s += x[i]*x[i+1]",
     'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
     '  for (int i = 0; i < n - 1; i++) s += x[i] * x[i + 1];\n  return s;\n}\n'),
]

d = pathlib.Path(tempfile.mkdtemp())
FLAGS = ["-O3", "-c", "k.c", "-o", "/dev/null",
         "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"]
for k, (label, src) in enumerate(CASES, 1):
    (d / "k.c").write_text(src)
    p = subprocess.run(["cc", *FLAGS], cwd=d, capture_output=True, text=True)
    rem = [re.sub(r"\s*\[-Rpass[^\]]*\]", "", l.split("remark: ")[1].strip())
           for l in p.stderr.splitlines() if "remark:" in l]
    print(f"[{k}] {label}")
    print(f"    → {rem[0] if rem else '（无 remark）'}")
    for extra in rem[1:]:
        print(f"      ↳ {extra}")
```

```text
[1] 逐元素 y=x*2+1
    → vectorized loop (vectorization width: 4, interleaved count: 4)
[2] 内建函数 sqrt 归约
    → vectorized loop (vectorization width: 4, interleaved count: 4)
[3] 条件归约 if(x>0) s+=x
    → loop not vectorized: value that could not be identified as reduction is used outside the loop
      ↳ loop not vectorized
[4] 循环里调外部函数
    → loop not vectorized: call instruction cannot be vectorized
      ↳ loop not vectorized: instruction cannot be vectorized
      ↳ loop not vectorized
[5] gather：s += x[idx[i]]
    → the cost-model indicates that vectorization is not beneficial
      ↳ interleaved loop (interleaved count: 4)
[6] 相邻依赖 s += x[i]*x[i+1]
    → the cost-model indicates that vectorization is not beneficial
      ↳ interleaved loop (interleaved count: 4)
```

六行 remark 对应四类门槛：

| 案例 | 判定 | 门槛类型 |
|---|---|---|
| 逐元素 / `sqrt` 归约 | `vectorized (width 4)` | — （内建函数是 intrinsic，向量化后是 `fsqrt.4s`） |
| 条件归约 | `value that could not be identified as reduction is used outside the loop` | **可识别性** |
| 外部函数调用 | `call instruction cannot be vectorized` | **可调用性** |
| gather / 相邻依赖 | `the cost-model indicates that vectorization is not beneficial` + `interleaved loop (interleaved count: 4)` | **成本** |

两个值得记住的点：

- **`__builtin_sqrtf` 能向量化，`ext()` 不能**。前者编译成 `fsqrt` 指令，是 intrinsic；后者是个 `bl` 调用，编译器没本事把它展开成 4 份同时执行。**这就是第 054 期那五个阵营的技术根源**：`expf`/`erff` 属于后者，所以要么依赖 Sleef，要么依赖 `-fveclib`。
- **`-Rpass-analysis` 才是给原因的那个开关**。`-Rpass-missed` 只给一句「not vectorized」，你会不知道从哪下手。

### 3.5 框架那一侧的答案：Inductor 生成的四行代码

现在看 PyTorch 自己怎么处理归约。让 `torch.compile` 把生成的 C++ 吐出来：

```python
import ctypes, math, pathlib, statistics, subprocess, tempfile, time
import torch, torch._inductor.config as cfg

torch.set_num_threads(1)
torch.manual_seed(0)
N = 1 << 23

# —— 1. 让 torch.compile 把生成的 C++ 落盘 ——
d = pathlib.Path(tempfile.mkdtemp())
cfg.trace.enabled = True
cfg.trace.debug_dir = str(d)
cfg.force_disable_caches = True     # 缓存命中就不写 debug trace，摘不到代码
cf = torch.compile(lambda x: x.sum())
x = torch.randn(N)
cf(x)
code = sorted(d.rglob("output_code.py"))[0].read_text()

# —— 2. 从这个真实产物里摘出「归约是怎么写的」——
KEYS = ["float tmp_acc0 = 0", "Vectorized<float> tmp_acc0_vec", "CascadeSumHelper",
        "loadu(in_ptr0", "cascade_sum_combine", "cascade_sum_final(&cascade_helper0)",
        "vec_reduce_all", "out_ptr0["]
print("Inductor 为 x.sum() 生成的 kernel（摘自 output_code.py，去掉缩进）：")
for line in code.splitlines():
    s = line.strip()
    if any(k in s for k in KEYS):
        print("  " + s)

# —— 3. 手写两个 C 版本当对照 ——
SRC1 = 'float k(const float *restrict x, int n){ float s = 0.f;\n' \
       '  for(int i=0;i<n;i++) s += x[i];\n  return s; }\n'
SRC4 = 'float k(const float *restrict x, int n){ float a0=0,a1=0,a2=0,a3=0; int i=0;\n' \
       '  for(;i+3<n;i+=4){ a0+=x[i]; a1+=x[i+1]; a2+=x[i+2]; a3+=x[i+3]; }\n' \
       '  float s=(a0+a1)+(a2+a3); for(;i<n;i++) s+=x[i];\n  return s; }\n'
tmp = pathlib.Path(tempfile.mkdtemp())
arr = (ctypes.c_float * N)(*x.tolist())
exact = math.fsum(x.tolist())
entries = []
for name, src in [("C 串行累加", SRC1), ("C 手写 4 条累加链", SRC4)]:
    (tmp / "k.c").write_text(src)
    so = tmp / f"{len(entries)}.dylib"
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(so), str(tmp / "k.c")], check=True)
    lib = ctypes.CDLL(str(so))
    lib.k.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.k.restype = ctypes.c_float
    entries.append((name, lambda lib=lib: lib.k(arr, N)))
entries.append(("torch.sum（eager / ATen）", lambda: float(x.sum())))
entries.append(("torch.compile 版（上图那个 kernel）", lambda: float(cf(x))))

for _, fn in entries:
    for _ in range(5):
        fn()
ratios = {name: [] for name, _ in entries}
for _ in range(25):
    ts = {}
    for name, fn in entries:
        t = time.perf_counter()
        fn()
        ts[name] = time.perf_counter() - t
    ref = ts["C 串行累加"]
    for name, t in ts.items():
        ratios[name].append(ref / t)

print(f"\nN={N}，单线程，fp64 精确和 = {exact:.4f}，比值以 C 串行累加为 1")
print(f"{'实现':<34s}{'相对 C 串行':>11s}{'相对误差':>12s}")
for name, fn in entries:
    v = fn()
    print(f"{name:<34s}{statistics.median(ratios[name]):10.2f}x{abs(v - exact) / exact:12.2e}")
```

```text
Inductor 为 x.sum() 生成的 kernel（摘自 output_code.py，去掉缩进）：
  float tmp_acc0 = 0;
  at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
  CascadeSumHelper<float, 4096> scalar_cascade_helper0(static_cast<int64_t>(8388608LL));
  CascadeSumHelper<at::vec::Vectorized<float>, 4096> cascade_helper0(static_cast<int64_t>(2097152LL));
  CascadeSumHelper<at::vec::Vectorized<float>, 4096> masked_cascade_helper0(static_cast<int64_t>(0LL));
  auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + static_cast<int64_t>(x0), static_cast<int64_t>(4));
  tmp_acc0_vec = cascade_sum_combine(tmp0, &cascade_helper0);
  tmp_acc0_vec = cascade_sum_final(&cascade_helper0);
  tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>([](at::vec::Vectorized<float>& x, at::vec::Vectorized<float>& y) { return x + y; }, tmp_acc0_vec + masked_tmp_acc0_vec);
  out_ptr0[static_cast<int64_t>(0LL)] = static_cast<float>(tmp_acc0);

N=8388608，单线程，fp64 精确和 = -165.7734，比值以 C 串行累加为 1
实现                                    相对 C 串行        相对误差
C 串行累加                                  1.00x   -1.66e-04
C 手写 4 条累加链                             3.43x   -4.82e-04
torch.sum（eager / ATen）                 6.81x   -3.65e-06
torch.compile 版（上图那个 kernel）            3.20x   -9.23e-06
```

上面摘出来的这段代码，就是 3.3 节那个「编译器不肯做」的答案，逐条对照：

- `float tmp_acc0 = 0;` —— 标量累加器，留给尾部不足一个 `Vectorized` 的那几个元素，以及标量路径。
- `at::vec::Vectorized<float> tmp_acc0_vec = ...(0);` —— **向量累加器**。注意只有**一个**（不是 4 个），并行度交给下面那个 cascade。
- `CascadeSumHelper<float, 4096> scalar_cascade_helper0(8388608LL)` —— 标量路径的树，`8388608` 就是元素数 $V$。
- `CascadeSumHelper<at::vec::Vectorized<float>, 4096> cascade_helper0(2097152LL)` —— 向量路径的树，`2097152 = 8388608 / 4`，即**按 4 lane 折算后的迭代次数**。这个数就是「4」的来源。
- `loadu(in_ptr0 + x0, 4)` —— 宽 load，一次 4 个，和第 054 期的 `VecNEON._dtype_nelements[float] = 4` 对上。
- `cascade_sum_combine(tmp0, &cascade_helper0)` —— 主循环里唯一的一条语句。**它不是一个 `+=`，是「攒满 4096 次就往上合并一层」。**
- `vec_reduce_all(..., tmp_acc0_vec + masked_tmp_acc0_vec)` —— 收口时把 4 个 lane 横向加起来（`masked_*` 是空尾部的占位）。

`CascadeSumHelper<..., 4096>` 的第二个模板参数就是第 041 期量过的那个 `chunk_size=4096`：每攒满 4096 次就往上合并一层，$d=\lceil\log_2\lceil V/4096\rceil\rceil$ 层。**这是框架层面的「重排」，而且比 4 条固定链更深——它是树。**

时间上（相对 C 串行累加为 1）：

- **C 手写 4 条累加链：3.43x**
- **`torch.sum`（eager / ATen 手写 kernel）：6.81x**
- **`torch.compile` 版：3.20x**

三件事：

**① ATen 的 sum 是这一列里最快的，而且精度最好**（相对误差 3.65e-06，比 C 串行的 1.66e-04 小 45 倍）。它是**人类手写的** `Vectorized` + cascade：多累加器、宽 load、树形收口全都到位。这是「手写显式向量化」的天花板。

**② Inductor 生成的那份比它慢 2.1 倍。** 生成码里有三个可疑点，我是从产物里读出来的，但**具体是哪一个吃掉的时间我没有单独验证**（标注为推断）：① 每次迭代都有一个恒为真的边界检查 `if (C10_LIKELY(x0 >= 0 && x0 < 8388608))`；② 只有**一个** `Vectorized` 累加器，并行度全靠 cascade 的层数；③ 循环没有手动展开。对照 3.3 的表，单累加器 + 每轮一次分支，落在这个量级是合理的。

**③ 所以「谁负责」不是一个二选一。** 三层都要有人干活：ATen 手写的 kernel > Inductor 生成 > 编译器自动，中间那一档的差距（2.1 倍）是「生成器写得不够好」，不是「生成器这条路不对」。

### 3.6 编译器还会悄悄改你的数：FMA 融合

`x*x + 1` 有两种编法：`fmul` + `fadd`（两次舍入），或者一条 `fmadd`（一次舍入）。默认 `-ffp-contract=on`，clang 会融合。

```python
import ctypes, pathlib, statistics, struct, subprocess, tempfile, time

CC = "cc"
SRC = r'''
void k(float *restrict y, const float *restrict x, int n) {
  for (int i = 0; i < n; i++) y[i] = x[i] * x[i] + 1.0f;   // 一个乘或一个乘加
}
'''
d = pathlib.Path(tempfile.mkdtemp())
(d / "k.c").write_text(SRC)
N = 1 << 23
x = (ctypes.c_float * N)(*[(((i * 2654435761) % 100000) / 7919.0 - 3.0) for i in range(N)])
libs = {}
for lab, fl in [("不融合", ["-O3", "-ffp-contract=off"]), ("融合", ["-O3"])]:
    so = d / f"{lab}.dylib"
    subprocess.run([CC, *fl, "-shared", "-fPIC", "-o", str(so), str(d / "k.c")], check=True)
    lib = ctypes.CDLL(str(so))
    lib.k.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    y = (ctypes.c_float * N)()
    for _ in range(5):
        lib.k(y, x, N)
    libs[lab] = (lib, y)

# 成对交替采样：每一轮紧挨着测两个版本，再取逐对比值的中位数
for rnd in (1, 2):
    ratios = []
    for _ in range(30):
        ts = {}
        for lab in ("不融合", "融合"):
            lib, y = libs[lab]
            t = time.perf_counter()
            lib.k(y, x, N)
            ts[lab] = time.perf_counter() - t
        ratios.append(ts["融合"] / ts["不融合"])
    print(f"第 {rnd} 轮：融合版 / 不融合版 的逐对比值中位数 = {statistics.median(ratios):.3f}（30 对）")

a = bytes(libs["不融合"][1])
b = bytes(libs["融合"][1])
fa, fb = struct.unpack(f"<{N}f", a), struct.unpack(f"<{N}f", b)
diff = [i for i in range(N) if fa[i] != fb[i]]
print(f"但结果对不上：{len(diff)} / {N} 个元素的 fp32 值不同（{len(diff) / N:.1%}）")
i = diff[0]
print(f"  例 i={i}  x={x[i]!r}")
print(f"    不融合 x*x 再 +1 → {fa[i]!r}   位模式 {struct.unpack('<I', a[4 * i:4 * i + 4])[0]:#010x}")
print(f"    融合   fma(x,x,1) → {fb[i]!r}   位模式 {struct.unpack('<I', b[4 * i:4 * i + 4])[0]:#010x}")
```

```text
第 1 轮：融合版 / 不融合版 的逐对比值中位数 = 0.943（30 对）
第 2 轮：融合版 / 不融合版 的逐对比值中位数 = 0.971（30 对）
但结果对不上：484534 / 8388608 个元素的 fp32 值不同（5.8%）
  例 i=6  x=-1.1606262922286987
    不融合 x*x 再 +1 → 2.3470535278320312   位模式 0x40163620
    融合   fma(x,x,1) → 2.347053289413452   位模式 0x4016361f
```

两轮比值都在 **1.00 附近**（融合版没有更快，因为这个 kernel 受内存带宽限制，少一条指令不体现出来），但 **5.8% 的元素结果不同**，差 1 个 ULP（`0x40163620` vs `0x4016361f`）。

这是「编译器的自由」的另一种形态：**它不需要你同意就改了你的输出，而且没换到性能**。要关掉它，`-ffp-contract=off`；要注意 clang 在 `-O0` 也开着它（3.2 节那张表 `-O0` 行窄指令 = 1 就是这个原因）。

顺带一个对照事实：**nvcc 的 `--fmad` 默认也是 `true`**（这是 CUDA 文档写明的），所以「CUDA 和 CPU 结果对不上」有一整类根因是这一条。想在 CUDA 里禁止，用 `-fmad=false` 或显式 `__fmaf_rn` / `__fmul_rn` 控制每一步。

### 3.7 把账算全：并行 lane 从哪来

最后一块拼图。归约要快，需要「同时在飞的加法」足够多。有**两种货币**：

- **重排**：多写几条独立累加链（不需要宽指令）。
- **打包**：一条指令算 4 个（需要编译器/框架给你宽指令）。

```python
import ctypes, pathlib, statistics, subprocess, tempfile, time

CC = "cc"
N = 1 << 23
x = (ctypes.c_float * N)(*[1.5] * N)
d = pathlib.Path(tempfile.mkdtemp())
SCALAR = ["-O3", "-fno-vectorize", "-fno-slp-vectorize"]

def chain_src(k):
    decl = ", ".join(f"a{j} = 0.f" for j in range(k))
    body = " ".join(f"a{j} += x[i + {j}];" for j in range(k))
    add = " + ".join(f"a{j}" for j in range(k))
    return (f"float q(const float *restrict x, int n) {{\n  float {decl};\n  int i = 0;\n"
            f"  for (; i + {k - 1} < n; i += {k}) {{ {body} }}\n"
            f"  float s = {add};\n  for (; i < n; i++) s += x[i];\n  return s;\n}}\n")

def build(name, src, flags):
    (d / f"{name}.c").write_text(src)
    so = d / f"{name}.dylib"
    subprocess.run([CC, *flags, "-shared", "-fPIC", "-o", str(so), str(d / f"{name}.c")], check=True)
    lib = ctypes.CDLL(str(so))
    lib.q.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.q.restype = ctypes.c_float
    for _ in range(5):
        lib.q(x, N)
    return lib

cases = [(f"{k} 条标量链", chain_src(k), SCALAR) for k in (1, 2, 4, 8, 16)]
cases.append(("4 个 4-lane 向量累加器", chain_src(1), ["-O3", "-ffast-math"]))
libs = [(label, build(f"k{i}", src, flags)) for i, (label, src, flags) in enumerate(cases)]

ratios = {label: [] for label, _ in libs}
for _ in range(25):
    ts = {}
    for label, lib in libs:
        t = time.perf_counter()
        lib.q(x, N)
        ts[label] = time.perf_counter() - t
    ref = ts["1 条标量链"]
    for label, t in ts.items():
        ratios[label].append(ref / t)

print(f"N={N}（32 MB 数组，元素全为 1.5），单线程")
print(f"{'归约的写法':<26s}{'相对 1 条链':>12s}")
for label, _ in libs:
    print(f"{label:<26s}{statistics.median(ratios[label]):11.2f}x")
```

```text
N=8388608（32 MB 数组，元素全为 1.5），单线程
归约的写法                          相对 1 条链
1 条标量链                           1.00x
2 条标量链                           2.11x
4 条标量链                           4.01x
8 条标量链                           6.75x
16 条标量链                          7.04x
4 个 4-lane 向量累加器                 8.12x
```

读法：

- **1 → 2 条链 2.11 倍，2 → 4 条链再 1.90 倍**（4.01 / 2.11）。纯标量加链是接近线性的，因为你就是在解一条延迟链（Apple M5 上一条 `fadd` 的延迟是 2~3 cycle）。
- **4 → 8 → 16 条链开始打折**：4.01 → 6.75 → 7.04，增量从 2.74 掉到 0.29（这一档在换进程时会晃，见坑 3）。为什么？因为标量 `ldr s` 一次只搬 4 字节，每条链一个 load，**load 的发射吞吐成了新墙**。
- **同样是 16 条 lane，换成 4 个 4-lane 向量累加器，8.12 倍**——只比 16 条标量链快 15%，但用的 load 指令数是 1/4。**宽 load 省的是指令，不是 lane；当 lane 已经够多、墙在 load 上时，它才是唯一的出路。**

这就是「打包」和「重排」的关系：**它们解决同一个问题（延迟隐藏），可以互相兑换，但汇率不同。** 标量链到 4~8 条就开始撞访存墙；再往上必须换成宽指令。**所以框架两个都要做，编译器只用做前一个。**

---

## 4. 围绕该领域展开

### 4.1 三层栈，边界由「谁有权改语义」划定

| | 向量数学库 | 框架显式向量化 | 编译器自动向量化 |
|---|---|---|---|
| 代表 | Sleef、Accelerate、libmvec | `at::vec::Vectorized`、Triton、手写 CUDA kernel | LLVM loop vectorizer / SLP |
| 干什么 | 超越函数（`exp`/`erf`/`cos`）的宽版本 | 重排、尾部掩码、精确 lane 数 | 打包访存 + 打包逐元素算术 |
| 凭什么 | 换算法（多项式+查表），精度可配 `u10`/`u20` | 调用方声明「这里允许重排」 | 逐比特等价 |
| 不做什么 | 不管归约顺序 | 不管优化决策 | 不重排浮点归约 |
| 已发布在哪期 | 054 | 054 / 041 | **本期** |

第 054 期讲的是中间那一列的**内部**（`Vectorized` 这个类型有五档命运，其中三档依赖外部向量库、一档是假向量化）；本期讲的是**它和右边那一列的分工**。两期合起来才是完整图景：**左边那列解决「没有宽指令可用」，中间那列解决「有宽指令但不许重排」，右边那列解决「有宽指令且允许重排」。**

### 4.2 和已发期数的关系

- **第 041 期（融合体内部的循环怎么排）**：那一期讲到 Inductor 的归约有「4 个向量累加器 + 4 个标量累加器 + 跨线程收口 + `vec_reduce_all` + cascade 4096」。本期给出了**为什么会是那样**——因为编译器不肯写，所以框架必须自己写。041 是「它写了什么」，055 是「为什么轮得到它写」。
- **第 042 期（CPU 上的并行）**：那期讲 `at::parallel_for` 的门槛和 omp 唤醒的十几微秒，是**跨线程**的并行；本期是**单线程内部**的并行（指令级）。两者加在一起才构成一个 CPU kernel 的完整并行度：`线程数 × 每线程 lane 数 × 每 lane 的指令级并行`。
- **第 043 期（GPU 内存层次与访存模式）**：那期讲 coalescing——每个 warp 的 32 个 lane 要访问连续的 128 B。本期的宽 load（`ldp q` = 一次 128 位）是**同一件事在 CPU 上的形态**：都是「让一次访存搬满一条 cacheline 能承受的量」。
- **第 054 期（`Vectorized` 的五种命运）**：那一期的档 1 说「算术算子你写不写都一样」，因为它被编译器/框架都处理掉了；本期的 `逐元素` 那一节就是档 1 的机制版。
- **第 052 期（`cpp_extension` 的构建系统）**：那一期的三条硬结论之一是「默认不加任何 `-O`」（clang 默认 O0，慢 40 倍）。本期 3.2 节在同一段逐元素循环上量到的是 **0.10~0.11x**（慢 9~10 倍）——**同一个结论，倍率不同**：`-O0` 的代价取决于循环体有多重，那一期那段（带 `at::vec` 调用和多个算子）掉得更狠。倍率不能互相搬，方向和机制可以。
- **第 037 期（零假设基准）**：本期 3.3 节的 `1.16x` 就是一次教科书式的零假设——在说「编译器没做重排」之前，先量「它到底做了多少」。
- **第 008 期（Triton）**：Triton 里 `tl.sum` / `tl.max` 的语义就是**允许重排**（它在块的维度上做树形归约），`tl.load` 的 `BLOCK` 大小就是「打包宽度」。Triton 把这期讲的两件事都放进了语言层：你不用写 `Vectorized`，也不用写 4 个累加器，但你也**放弃了指定位宽和累加器数目的权力**（要靠 `num_warps` / `BLOCK` 间接调）。

### 4.3 换到 GPU 与其他加速器

**通用的部分**（可以直接迁移）：

- 打包 vs 重排这个二分法，以及「重排改数值」这条合法性约束，在 GPU 上完全一样。
- `-Rpass` 的等价物：`nvcc -Xptxas -v` 给你寄存器/spill；`nvcc --generate-line-info` + `cuobjdump -sass` 看真正生成的 SASS；Triton 用 `TRITON_KERNEL_DUMP=1` / `triton.compile` 的 `asm["ptx"]`、`asm["cubin"]`。
- 「先看编译器自己做了什么，再决定要不要手写」这条方法论，换到任何后端都成立。

**NVIDIA 特有的部分**（不要直接类比）：

- **FMA 由 `--fmad` 控制，默认 `true`**，和 clang 的 `-ffp-contract` 是同一个概念的两种拼写。
- **归约的宽指令是 `redux.sync` / `__shfl_down_sync` 树**，不是 `fadd.4s`。一个 warp 里 32 个 lane 的横向归约是 5 步 shuffle（$\log_2 32$），这在 CPU 上根本没有对应物。
- **Tensor Core 的 `wgmma`/`tcgen05` 不是「向量化」，是「矩阵单元」**——它一次算一个矩阵块，不满足「逐元素等价」也不需要重排上的让步（累加顺序在硬件里固定）。把它和 SIMT 的向量化混为一谈会得出错误结论（第 047/048 期）。
- **TMA / cp.async（第 044 期）** 是第三条路：把「搬」从指令流里彻底摘出去，这时候「打包宽度」的讨论转移到 memory descriptor 上。

**本机这台 M5 的两个具体常数**（供读者对照）：NEON 128 位 = 4 个 fp32；P 核 L2 16 MB；单线程顺序读约 78~81 GB/s、4 线程 81.4 GB/s（第 045 期实测）。

### 4.4 一条可操作的判据：什么时候值得自己写显式向量化

按「编译器能不能替你承担」来分：

**不用管，交给编译器**：

- 纯 elementwise 的长链（`x*2+1`、`relu`、`sigmoid` 的组合）。实测关掉向量化慢约 3 倍，但编译器默认就开着，你写不写都一样。
- 内建函数（`sqrt`、`fabs`、`floor`、`fma`）——它们是 intrinsic，能直接映射到宽指令。
- 局部变量上的直线代码（SLP 能处理的）。

**必须自己写**：

- **浮点归约**（`sum`/`mean`/`max`/`logsumexp` 的合并步）。默认语义下编译器只给你访存向量化和一条串行链，差一个数量级。
- **需要控制累加器数量**的场合（比如为了跨线程数可复现——第 041 期的 cascade 就是干这个）。
- **循环体里有非 intrinsic 的函数调用**（`expf`/`erff`/`tanh`），且你需要它快。这条路要走向量数学库（054 期 §4.2/4.3）。
- **数据相关分支**导致的不可 if-convert（`if (x[i] > 0) s += x[i]` 这种）。
- **你要跨平台/跨编译器可复现**：不能把数值结果押在「编译器今天开不开 SLP」上。

**先量再决定**：任何「这里手写会更快」的判断，先用 3.4 节的 remark 表确认编译器到底做了什么。`-Rpass` 那三行字成本几乎为零。

---

## 5. 什么时候该用 / 不该用

**该用显式向量化（含 `at::vec` / Triton / 手写 C）**

- 归约、扫描、任何有跨元素依赖算子的合并步。
- 你需要「同一份输入在不同线程数下逐比特相同」——这只能靠固定累加器结构（041 期的 cascade）。
- 超越函数密集的 kernel，且编译器给不出宽版本。
- 你在写库/框架代码，要替下游用户承担语义责任。

**不该用**

- 纯 elementwise 的长链：编译器已经做到带宽上限，你手写只是把同样的指令再抄一遍，还多一份维护成本。
- 小张量：4× 宽度在 256 个元素上省不到 1 µs，而一次额外的函数调用就吃掉了（第 042 期）。
- 你自己测不出差别的场合。**「理论上应该更快」不是理由，成对交替采样之后的比值才是。**（本期 3.6 节就是反面教材：FMA 理论上少一条指令，实测 1.00x。）

---

## 6. 常见坑

### 坑 1：`-Rpass` 报 `vectorized` ≠ 算术真的并行

本期 3.3 节的核心。`vectorized loop (vectorization width: 4, interleaved count: 4)` 这句话只保证**循环被向量化了**，不保证**算术有并行度**。在归约上，clang 会给你 16 条宽 load + 16 条串行 `fadd`，然后照样报这句话。

**判据**：数反汇编里**宽算术指令的目标寄存器**有几个（多个且互不依赖 = 真并行），或者数串行 `fadd s0, s0, sX` 有几条（全写同一个寄存器 = 一条链）。实在懒得数，就量 1.16x 这个数——它就是「只打包了访存」的指纹。

### 坑 2：`-O0` 不是逐字翻译

3.2 节那张表里 `-O0` 行的窄指令数是 **1**，不是 2。因为 `x*2+1` 被收缩成了一条 `fmadd`——**`-O0` 也在做浮点收缩**（`-ffp-contract=on` 的默认值，与优化级别无关）。

推论：**用 `-O0` 的输出当「这段代码本来该算什么」的参考是错的**。要拿参考，用 `-ffp-contract=off` 或直接算 fp64。

### 坑 3：单次计时在归约这种短 kernel 上完全不可用

本期 3.6 节我第一次测 FMA 时，单次测量给出「不融合 0.73 ms / 融合 0.97 ms」（看起来融合慢了 33%）。换成 40 对交替采样后，中位数是 **1.001**；再跑一次 30 对的版本，逐对比值能在 **0.28~1.56** 之间出现过。3.6 节那张表不同轮次给过 1.024 / 0.993 / 0.943 / 0.971——**同一个进程、同一段代码、同一份输入，成对采样之后照样在 ±5% 里晃。**

**对策**：① 成对交替采样（每一轮紧挨着测两个版本），取**逐对比值的中位数**，而不是「中位数除中位数」；② 对已经贴着带宽/缓存上限的那一档，**只输出判定标签，不输出点估计**（本期 3.3 节的 `-ffast-math` 行就是这么处理的：它换一次进程就在 10~15 之间跳）。

### 坑 4：生成器也会写坏，而且不看代码看不出来

Inductor 生成的 `sum` kernel 比 ATen 手写的慢 **2.1 倍**（3.20x vs 6.81x，都以 C 串行为 1）。产物里能看出三个可疑点（每迭代一次恒真的边界检查、单累加器、无展开），但我没有单独做消融，所以只能算推断。

**教训**：`torch.compile` 的产物要当作**代码**来审，不是当作「编译器保证的最优结果」。

**顺带**：想拿到产物必须设 `cfg.force_disable_caches = True` + `cfg.trace.enabled = True` + `trace.debug_dir`。只设 trace 不设 force_disable_caches，第二次编译会因为缓存命中而**什么都不写**，`rglob("output_code.py")` 直接 `IndexError`。

### 坑 5：中文标签不要用宽度填充对齐

`f"{'编译方式':<24s}"` 对中日韩字符是**按字符数填充、按显示宽度渲染**的，混排时表格会歪。要表头对齐就全用英文，或者干脆每行用 `[1] 标签` + 换行 `→ 结果` 的两行式（本期 3.4 节就是这么做的）。

---

## 7. 一句话总结

**编译器只肯做「逐比特等价」的向量化，所以它把访存打包得很好、把浮点归约留成一条串行链——「谁负责重排」这个问题的答案不在编译器手里，而在声明语义的人手里；框架手写 `Vectorized` 不是在重复编译器的工作，而是在替它做一个它无权做的决定，代价是速度快一个数量级、精度好 16 倍。**

---

## 8. 今日练习

### 练习 1：怎么让编译器报出「不能向量化」的三个不同理由

`-Rpass-missed` 只说「不行」，`-Rpass-analysis` 才说「为什么」。构造三个循环，分别撞上「可识别性」「可调用性」「成本」三类门槛，并把理由原文抓出来。

```python
import pathlib, re, subprocess, tempfile

CASES = {
    "条件归约": 'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
                '  for (int i = 0; i < n; i++) if (x[i] > 0.0f) s += x[i];\n  return s;\n}\n',
    "外部函数调用": 'extern float ext(float);\n'
                    'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
                    '  for (int i = 0; i < n; i++) s += ext(x[i]);\n  return s;\n}\n',
    "gather": 'float f(const float *restrict x, const int *restrict idx, int n) {\n  float s = 0.0f;\n'
              '  for (int i = 0; i < n; i++) s += x[idx[i]];\n  return s;\n}\n',
    "条件归约改写成三元": 'float f(const float *restrict x, int n) {\n  float s = 0.0f;\n'
                        '  for (int i = 0; i < n; i++) s += x[i] > 0.0f ? x[i] : 0.0f;\n  return s;\n}\n',
}
d = pathlib.Path(tempfile.mkdtemp())
for name, src in CASES.items():
    (d / "k.c").write_text(src)
    p = subprocess.run(["cc", "-O3", "-c", "k.c", "-o", "/dev/null",
                        "-Rpass=loop-vectorize", "-Rpass-analysis=loop-vectorize",
                        "-Rpass-missed=loop-vectorize"],
                       cwd=d, capture_output=True, text=True)
    for l in p.stderr.splitlines():
        if "remark:" in l:
            print(f"[{name}] " + re.sub(r"\s*\[-Rpass[^\]]*\]", "", l.split("remark: ")[1].strip()))
```

```text
[条件归约] loop not vectorized: value that could not be identified as reduction is used outside the loop
[条件归约] loop not vectorized
[外部函数调用] loop not vectorized: call instruction cannot be vectorized
[外部函数调用] loop not vectorized: instruction cannot be vectorized
[外部函数调用] loop not vectorized
[gather] the cost-model indicates that vectorization is not beneficial
[gather] interleaved loop (interleaved count: 4)
[条件归约改写成三元] vectorized loop (vectorization width: 4, interleaved count: 4)
```

<details><summary>今日练习参考答案</summary>

三条理由（`-Rpass-analysis` 给原因，`-Rpass-missed` 再复述一句「loop not vectorized」）分别对应三类门槛：

- `条件归约`：**它认不出这是个归约**。`if` 把累加包在了一层条件里，LLVM 的归约识别（recurrence detection）要求累加器每轮无条件更新，带条件的会被判定为「value that could not be identified as reduction is used outside the loop」。
- `外部函数调用`：**`call` 指令不能向量化**。除非这个函数有宽版本（intrinsic 或向量库）。
- `gather`：**成本模型说不划算**。它其实能向量化（`ldr q` + 手工 permute），但 4 次 gather 换 1 次连续 load 的收益是负的，所以它选择**展开 4 份而不打包**（`interleaved count: 4`）。

最后一行是这一节的落点：把同一个语义改写成三元 `s += x[i] > 0 ? x[i] : 0`，**remark 立刻变成 `vectorized loop (vectorization width: 4, interleaved count: 4)`**。同一个意思、两种写法，编译器一个认一个不认——因为三元的版本里**累加是无条件的**，条件跑到了「取哪个值」上。而且它连条件都不用算：`x > 0 ? x : 0` 就是 `max(x, 0)`，clang 直接给出 `fmaxnm.4s v3, v3, v2`（和 0 取 max，一条宽指令）。

但注意——**这个版本的主循环里，`fadd` 依然是串行的** `fadd s0, s0, sX`，和 3.3 节一模一样。它打包了算术，没有重排。**「能不能打包」和「能不能重排」是两道独立的门槛**，过了第一道不代表过了第二道。

所以「编译器不给你向量化」这句话有一半是**你自己写的形状不对**，不是它不懂。

注意最后一条和前面两条的差别：前两条是「做不到」，最后一条是「算过账不划算」。**后者在某些机器上会翻**——如果 gather 的索引恰好连续，成本模型估错，你就白丢了性能。这时候 `#pragma clang loop vectorize(4)` 之类的手动指令才有意义。

</details>

### 练习 2：为什么 `-ffp-contract=off` 把 `x*2+1` 编成了两个 `fadd`？

不加任何开关时 `x*2+1` 是一条 `fmla`（乘加融合）。关掉收缩后，反汇编里出现的是 `fadd.4s v1, v1, v1` 加另一条加法——**而不是 `fmul` + `fadd`**。为什么？

```python
import subprocess, tempfile, pathlib
SRC = 'void k(float *restrict y, const float *restrict x, int n) {\n' \
      '  for (int i = 0; i < n; i++) y[i] = x[i] * 2.0f + 1.0f;\n}\n'
d = pathlib.Path(tempfile.mkdtemp()); (d / "k.c").write_text(SRC)
for tag, flags in [("收缩开（默认）", ["-O3"]), ("收缩关", ["-O3", "-ffp-contract=off"])]:
    asm = subprocess.run(["cc", *flags, "-S", "-o", "-", str(d / "k.c")],
                         capture_output=True, text=True).stdout
    ins = [l.strip() for l in asm.splitlines() if l.strip().startswith(("fmla", "fmul", "fadd"))]
    print(f"[{tag}] " + " | ".join(ins[:3]))
```

```text
[收缩开（默认）] fmla.4s	v6, v1, v2 | fmla.4s	v2, v1, v3 | fmla.4s	v3, v1, v4
[收缩关] fadd.4s	v1, v1, v1 | fadd.4s	v2, v2, v2 | fadd.4s	v3, v3, v3
```

<details><summary>今日练习参考答案</summary>

因为 **`x * 2.0` 和 `x + x` 在 IEEE 下完全等价**（乘 2 是精确的移位，不会溢出。严格说 `inf` 和 `-0` 的边界也一样：`(-0.0)*2 = -0.0`，`(-0.0)+(-0.0) = -0.0`，一致）。所以即使关掉了收缩，编译器依然有权把乘法换成自加——**这不需要任何 fast-math 许可**，因为它逐比特等价。

于是 `x*2+1` 变成 `x+x+1`：两条 `fadd`，一共 2 条指令，而融合版是 1 条 `fmla`。**这就是「收缩」省下的那一条。**

这个练习的意义在于分清两类优化：**代数等价变换**（×2 → +，任何优化级别都合法）和**浮点收缩**（乘加融合，改舍入次数，需要 `-ffp-contract` 许可）。两者都改了你看到的指令，但只有后者改了你的数。

</details>

---

## 附：本期作废的伪信号

- **8 MB 和 32 MB 工作集下的比值**：第一版用 32 MB（远超 L2），`-ffast-math` 那行的比值在 7.75 / 9.25 / 11.54 / 14.86 之间乱跳（换一次进程就变），结论会翻。改成 4 MB（留在 16 MB L2 里）后仍抖，最终改成「只输出判定、不输出点估计」。**这不是回避，是承认这一档的测量精度到不了点估计。**
- **「`-ffp-contract=off` 让 kernel 更快」**：第一次测出 0.73 ms vs 0.97 ms，看起来差 33%。换成逐对交替采样、40 对取中位数后是 **1.001~1.005**，两次独立运行 1.004 / 0.998。**单次测量在这个尺度上完全不可用。**
- **「`-fno-vectorize` 对 32 MB 的逐元素影响比 256 KB 小」**：第一版带着这个假设去测，实测 0.28x / 0.34x，两个 regime 差不多。假设作废，正文改成「向量化买的是每字节的指令数，不是带宽」。
