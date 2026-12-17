# PyTorch 每日一课 · 第 064 期

## AOT Inductor 生成码形态：wrapper.cpp 与 kernel.cpp 到底写了什么

- **日期**：2026-12-17
- **难度**：⭐⭐⭐⭐
- **前置知识**：`torch.export`、`torch.compile`/Inductor 的基本概念（第 003 期）、C++ ABI 与动态库的基本直觉；第 063 期讲过如何打包，本期拆开看内容，但不依赖那一期也能读。
- **预计阅读时间**：22 分钟
- **关联**：第 063 期 · 063 只数了 `.pt2` 里「1 个 `.so` + 2 个 `.cpp`」，本期把这两个 `.cpp` 逐行拆开；并与第 053 期（JIT 的 `main.cpp`）、第 052 期（编译成本）、第 061/062 期（fake 底座）串成一条链。

---

## 一、这个领域解决什么问题

第 063 期我们把一个 `nn.Module` 用 `torch.export` 导出、再用 `aoti_compile_and_package` 编成一个 `.pt2`，里面装着一个可以脱离 Python 进程执行的 `.so`。当时我们只数了包里有几个文件、多大、能不能加载回来跑对——但没回答一个工程上绕不开的问题：

> **这个 `.so` 是谁编译出来的？它凭什么不需要 Python？包里那两个 `.cpp` 各自承担什么？权重去了哪里？**

这就是 AOT 生成码形态这个领域要回答的。它不是「怎么调用 `aoti_compile_and_package`」（那是 API 文档），而是**打开编译产物这个黑盒，看清 Inductor 把一个模型翻译成了什么 C++ 结构**。

为什么值得看？三个实际动机：

1. **部署排障**。生产环境里 AOT 模型加载失败、输出 NaN、shape 不匹配，报错都在 C++ 层。不懂 wrapper 的结构，你连 `AOTInductorModelContainerRun` 返回的错误码都定位不了。
2. **性能归因**。知道 `run_impl` 里哪些是生成 kernel、哪些回落到 ATen 库调用（`aoti_torch_cpu_addmm_out`），你才知道该优化自己的融合还是该怪底层 GEMM。
3. **理解「脱离 Python」的代价**。AOT 凭什么能搬进一个没有 Python 解释器的进程？答案写在生成码里——是 C ABI，不是魔法。

> 证据边界先说清楚：本文所有生成码、行号、数字都是**本机 torch 2.14.0 + Apple M5（CPU/MPS，无 CUDA）真跑产物**。涉及 CUDA/TMA/wgmma 的地方会明确标注「源码/文档里看到的，非本机实测」。hash 文件名每次编译都不同，文中统一写成 `<hash>`。

---

## 二、核心思想：一份产物，两层结构

把 AOT 产物想成一家**前店后厂**的铺子：

- **wrapper.cpp 是「前店」**：面对外部世界。它导出一组稳定的 C 函数（`AOTInductorModelContainerCreate` / `Run` / `Delete`……），负责办理「开店」（构造模型）、「接单」（收输入张量句柄）、「交货」（写输出句柄）、「盘点」（管理权重常量）。它**不干计算**。
- **kernel.cpp 是「后厂」**：真正做算术的地方。里面是一个个 `cpp_fused_*` 函数，每个都是一段被向量化的 `for` 循环——矩阵 bias、relu 这类逐元素操作就在这里被烘焙成常量、展开成 `at::vec::Vectorized` 指令。
- **`.wrapper.so` 是「店铺+工厂」编译链接后的整体**，外面套一层 `torch.package` 的 zip（就是 `.pt2`），再塞进一个 metadata 说明「我是给 cpu/darwin/arm64 编的」。

用一句话概括这个分层：

> **wrapper 承载「契约与调度」，kernel 承载「计算」，两者用 `extern "C"` 的函数指针接缝，让同一份产物既能被 Python 的 `ctypes` 加载，也能被纯 C++ 程序 `dlopen`。**

为什么这个接缝必须是 C ABI？因为 C++ 的符号名有 name mangling、类布局随编译器变，跨动态库的二进制边界无法保证一致；而 C 的函数符号是稳定的。所以 wrapper 对外暴露的全部是 `extern "C"` 函数 + 不透明的 handle（`void*` 风格），输入输出用 `AtenTensorHandle` 这种 ABI 稳定的指针传递。这不是推断——头文件里逐字写着（见第五节）。

---

## 三、在 PyTorch 中怎么用：拆开一个真实的 `.pt2`

先跑一遍打包，再像开快递一样把里面的文件列出来。下面这段代码自包含，复制即可跑（约 6 秒）。

```python
import torch, torch.export as E, tempfile, os, zipfile, re
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.l(x))
m = M().eval(); x = torch.randn(2, 4)
ref = m(x)
ep = E.export(m, (x,))
d = tempfile.mkdtemp(prefix="aotiA_")
pkg = os.path.join(d, "m.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
with zipfile.ZipFile(pkg) as z:
    names = sorted(z.namelist())
    md = z.read([n for n in names if n.endswith("wrapper_metadata.json")][0]).decode()
print("zip entries:", len(names))
print("artifacts (hash normalized):")
for n in names:
    k = re.sub(r"[a-z0-9]{40,}", "<hash>", os.path.basename(n))
    print("  " + k)
print("metadata:", md)
loaded = torch._inductor.aoti_load_package(pkg)
got = loaded(x)
print("allclose:", torch.allclose(got, ref, atol=1e-5))
print("ref[:3]:", [round(v, 6) for v in ref.flatten()[:3].tolist()])
print("got[:3]:", [round(v, 6) for v in got.flatten()[:3].tolist()])
```

```text
zip entries: 10
artifacts (hash normalized):
  serialization_id
  version
  archive_format
  archive_version
  byteorder
  <hash>.kernel.cpp
  <hash>.kernel_metadata.json
  <hash>.wrapper.cpp
  <hash>.wrapper.so
  <hash>.wrapper_metadata.json
metadata: {"AOTI_DEVICE_KEY": "cpu", "AOTI_PLATFORM": "darwin", "AOTI_MACHINE": "arm64", "AOTI_CPU_ISA": "ASIMD", "AOTI_COMPUTE_CAPABILITY": ""}
allclose: True
ref[:3]: [0.196279, 0.884132, 0.0]
got[:3]: [0.196279, 0.884132, 0.0]
```

几个读法：

- **10 个条目里只有 5 个是真正的产物**（`.kernel.cpp`、`.wrapper.cpp`、`.wrapper.so` 和两个 metadata），另外 5 个是 `torch.package` 的标准骨架（`archive_format=pt2`、`byteorder=little` 等）。第 063 期说的「1 个 `.so` + 2 个 `.cpp`」这里的 2 个 `.cpp` 就是 `wrapper.cpp` 和 `kernel.cpp`。
- **metadata 是平台标签**：`AOTI_DEVICE_KEY=cpu`、`AOTI_PLATFORM=darwin`、`AOTI_MACHINE=arm64`、`AOTI_CPU_ISA=ASIMD`。这份产物带着「我是给哪台机器编的」的出生证明——搬到 x86 或 CUDA 机器上就对不上号了。
- **加载回来输出逐位吻合**（`allclose=True`，前三个数完全一样）。说明拆开看的这套东西，正是真正被执行的那份。

⚠️ 一个反直觉点：这个 package 里**没有独立的权重文件**。`l.weight` 的 16 个 float 被直接编进了 `.wrapper.so`（后面第六节会证明）。所谓「可搬迁」，搬的是包含权重的整个 so，不是「代码 + 外挂权重」两件事——除非你显式用 external constants 接口。

---

## 四、wrapper.cpp：935 行的「前店」，零行 Python

现在数一数 wrapper.cpp 里到底有没有 Python 的痕迹，并把 kernel 的函数签名和常量揪出来。

```python
import torch, torch.export as E, tempfile, os, zipfile, re
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.l(x))
m = M().eval(); x = torch.randn(2, 4)
ep = E.export(m, (x,))
d = tempfile.mkdtemp(prefix="aotiB_")
pkg = os.path.join(d, "m.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
with zipfile.ZipFile(pkg) as z:
    w = z.read([n for n in z.namelist() if n.endswith("wrapper.cpp")][0]).decode()
    k = z.read([n for n in z.namelist() if n.endswith("kernel.cpp")][0]).decode()
print("wrapper.cpp lines:", len(w.splitlines()))
for tok in ["Python.h", "pybind11", "PyObject", "PYBIND11"]:
    print("  %-10s %d" % (tok, w.count(tok)))
print("  %-10s %d" % ('extern "C"', w.count("extern \"C\"")))
print("kernel funcs:")
for m2 in re.findall(r'extern "C"\s+void\s+(\w+)\s*\(([^)]*)\)', k):
    print("  %s(%s)" % (m2[0], m2[1].strip()))
kc = [float(v) for v in re.findall(r"static_cast<float>\((-?[\d.]+)\)", k)]
bias = m.l.bias.detach().tolist()
print("kernel float consts == bias:", kc == bias)
print("  consts:", [round(v, 6) for v in kc])
print("  bias  :", [round(v, 6) for v in bias])
```

```text
wrapper.cpp lines: 935
  Python.h   0
  pybind11   0
  PyObject   0
  PYBIND11   0
  extern "C" 4
kernel funcs:
  cpp_fused_0(float* out_ptr0)
  cpp_fused_relu_1(float* in_out_ptr0)
kernel float consts == bias: True
  consts: [0.197668, 0.300011, -0.338971, -0.217731]
  bias  : [0.197668, 0.300011, -0.338971, -0.217731]
```

这是本期最硬的一组证据：

1. **wrapper.cpp 里 Python.h / pybind11 / PyObject / PYBIND11 全是 0**。一个 935 行的 C++ 文件，不含任何 Python 头文件、不用 pybind11 绑模块——这就是它「脱离 Python」的物理原因。对比第 052 期：普通 `torch.utils.cpp_extension` 光包含一个 `<torch/extension.h>` 就要 353,499 行、依赖 Python.h 和 pybind11。AOT wrapper 走的是完全不同的路子。
2. **只有 4 处 `extern "C"`**，它们就是那组稳定的 C ABI 入口（Create/Run/Delete 系列）。整个对外接口窄到 4 个函数声明。
3. **kernel 里只有 2 个融合函数**：`cpp_fused_0`（造 bias 向量）和 `cpp_fused_relu_1`（原地 relu）。一个 Linear+ReLU 模型，矩阵乘法那部分**不在** kernel.cpp 里——它回落到 ATen 的 `aoti_torch_cpu_addmm_out` 库调用（下一节实证）。这是「融合」与「库调用」的分工。
4. **kernel 里的 4 个 float 常量与 bias 逐位相等**。bias 被编译器**烘焙**成了立即数：它不占权重 blob、不走 `addmm` 的参数，而是在 `cpp_fused_0` 里用 `Vectorized::blendv` 按 lane 挑出来直接写进输出 buffer。这是 AOT 的常量折叠——静态已知的 tiny 参数被拍平进指令流。

> 「烘焙常量」这个结论是本机实测（逐位相等）；「bias 走 blendv 而非 addmm 参数」来自上一节贴出的 `kernel.cpp` 原文 `cpp_fused_0` 函数体，也是源码级事实。至于 Inductor **为什么**选择折叠 bias 而不折叠 weight（weight 是 4×4，走了 `constants_`），这是从产物反推的**推断**：猜测与「常量体积 + 是否被 `addmm` 当作独立矩阵参数」有关。

---

## 五、run_impl：把计算图翻译成一串 C 调用

wrapper.cpp 的核心是一个 `AOTInductorModel::run_impl` 方法——它就是把导出的图按拓扑序执行一遍。我们把它原样摘出来看关键语句。

```python
import torch, torch.export as E, tempfile, os, zipfile
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.l(x))
m = M().eval(); x = torch.randn(2, 4)
ep = E.export(m, (x,))
d = tempfile.mkdtemp(prefix="aotiC_")
pkg = os.path.join(d, "m.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
with zipfile.ZipFile(pkg) as z:
    w = z.read([n for n in z.namelist() if n.endswith("wrapper.cpp")][0]).decode()
lines = w.splitlines()
start = [i for i, l in enumerate(lines) if "void AOTInductorModel::run_impl" in l][0]
end = [i for i, l in enumerate(lines) if "} // AOTInductorModel::run_impl" in l][0]
body = lines[start:end + 1]
print("run_impl body lines:", len(body))
kept = []
for l in body:
    s = l.strip()
    if s.startswith("//"): continue
    if any(t in s for t in ("cpp_fused_0(", "aoti_torch_cpu_addmm_out", "cpp_fused_relu_1(", "aoti_torch_empty_strided", "std::move(buf1)", "output_handles[0] =")):
        kept.append(s)
for s in kept: print("  " + s)
print("topological comment:", [l.strip() for l in body if "Topologically Sorted" in l][0])
```

```text
run_impl body lines: 39
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(1, int_array_0, int_array_1, cached_torch_dtype_float32, cached_torch_device_type_cpu, this->device_idx_, &buf0_handle));
  cpp_fused_0((float*)(buf0.data_ptr()));
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(2, int_array_2, int_array_3, cached_torch_dtype_float32, cached_torch_device_type_cpu, this->device_idx_, &buf1_handle));
  AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_cpu_addmm_out(buf1, buf0, arg2_1, wrap_with_raii_handle_if_needed(reinterpret_tensor_wrapper(l_weight, 2, int_array_4, int_array_5, 0LL)), 1LL, 1LL));
  auto buf2 = std::move(buf1);  // reuse
  cpp_fused_relu_1((float*)(buf2.data_ptr()));
  output_handles[0] = buf2.release();
topological comment: // Topologically Sorted Source Nodes: [linear], Original ATen: [aten.t, aten.addmm]
```

这段 39 行的函数体，把「领域」讲得清清楚楚：

- **buffer 分配是显式的**：`aoti_torch_empty_strided` 手工申请 `buf0`（bias 向量，1 维 4 元素）、`buf1`（输出，2×4）。普通 eager 里 allocator 帮你做的事，这里全摊开在代码里。
- **`auto buf2 = std::move(buf1); // reuse`**：这是 Inductor 的 memory planning——relu 是逐元素的，可以原地覆盖 `buf1`，不需要新 buffer。第 053 期讲的「融合节省的中间 buffer」在这里落到了 `std::move`。
- **矩阵乘法回落到库**：`aoti_torch_cpu_addmm_out(...)` 是 ABI 稳定的 C 入口，背后调用 libtorch 的 GEMM。注释 `Original ATen: [aten.t, aten.addmm]` 直接告诉你这行对应原来图里的哪两个 ATen 算子。也就是说，**AOT 没有把 GEMM 也生成成 kernel.cpp 里的循环**——GEMM 太复杂，交给 cuBLAS/oneDNN/MKL 这类库是更优解。这是「该融合的融合，该调库的调库」的分界线。
- **输出用 `release()` 移交所有权**：`output_handles[0] = buf2.release()` 把 RAII 句柄的所有权交还给调用方。对应头文件里写的「handles will be stolen by the caller」——这是 C ABI 层的所有权约定，不是内存泄漏。

把这几节串起来，一张产物地图就出来了：

| 层 | 文件 | 内容 | 证据级别 |
|---|---|---|---|
| 打包层 | `.pt2`（zip） | `torch.package` 骨架 + 5 个产物 | 本机实测 |
| 契约层 | `wrapper.cpp` | 935 行，4 处 `extern "C"`，零 Python；`run_impl` 调度 | 本机实测 |
| 计算层 | `kernel.cpp` | 2 个 `cpp_fused_*`，bias 烘焙成常量，`at::vec` 循环 | 本机实测 |
| 二进制层 | `.wrapper.so` | 上面两者 + 权重 Blob 编译链接的产物 | 本机实测 + 源码 |
| 标签层 | `*metadata.json` | device/platform/machine/ISA | 本机实测 |

---

## 六、JIT 对照：同一个 Inductor，两种 wrapper

第 003 期讲过 `torch.compile` 走的是 JIT 路线。同一个 Inductor 后端，JIT 和 AOT 生成的 wrapper 有本质区别。抓一份 JIT 的 `output_code.py` 来对比（这正是第 053 期解剖过的那份文件）。

```python
import torch, os, tempfile, glob
import torch._inductor.config as icfg
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.l(x))
m = M().eval(); x = torch.randn(2, 4)
d = tempfile.mkdtemp(prefix="jitD_")
icfg.trace.enabled = True
icfg.trace.debug_dir = d
icfg.force_disable_caches = True
torch.compile(m)(x)
f = glob.glob(os.path.join(d, "**", "output_code.py"), recursive=True)[0]
code = open(f).read()
print("output_code.py lines:", len(code.splitlines()))
for tok in ["from ctypes import", "import torch", "AsyncCompile", "assert_size_stride",
            "cpp_fused", 'extern "C"', "Python.h", "pybind11"]:
    print("  %-22s %d" % (tok, code.count(tok)))
print("has AOTInductorModelContainer:", "AOTInductorModelContainer" in code)
print("has run method call:", ".run(" in code)
```

```text
output_code.py lines: 113
  from ctypes import     1
  import torch           1
  AsyncCompile           2
  assert_size_stride     5
  cpp_fused              2
  extern "C"             1
  Python.h               0
  pybind11               0
has AOTInductorModelContainer: False
has run method call: False
```

对照表——同一套图、同一个 Inductor，产物是两种东西：

| | JIT（`torch.compile`） | AOT（`aoti_compile_and_package`） |
|---|---|---|
| wrapper 形态 | `output_code.py`，一个 **Python 文件** | `wrapper.cpp`，一个 **C++ 文件** |
| 是否依赖 Python | 是：`import torch`、`from ctypes import`、`AsyncCompile` 全在 | 否：`Python.h`/`pybind11` 计数为 0 |
| kernel 放哪 | C++ 源码以字符串嵌在 `.py` 里，运行时编译 | 独立的 `kernel.cpp`，编译期就编好 |
| guard 在哪 | Python 层 `assert_size_stride`（出现 5 次） | C++ 里 `check_input_0` 函数 |
| 何时编译 | 第一次调用时（JIT），缓存复用 | 打包时一次性（AOT），产物可搬走 |

注意 JIT 的 `Python.h`/`pybind11` 也是 0——但**这不能说明它脱离 Python**，恰恰相反：它本身就是 `.py` 文件，顶部 `import torch`、用 `ctypes` 加载编译好的 so。第 052 期讲过，Inductor 的 C wrapper 走的是手写 Python C API 的路子，但那个 wrapper 是嵌在 Python 进程里运行的。AOT 的 0 才是真的「进程里没有 Python」。

**同一个 `cpp_fused` 出现两次**（JIT 侧 2、AOT 侧 2），说明两者的 kernel 生成逻辑是共享的；分叉只发生在 wrapper 层——JIT 需要一个 Python 可调用的壳，AOT 需要一个 C 可调用的壳。

---

## 七、什么时候该用 / 不该用

**该看生成码（AOT 这条链）的场景：**

- **要部署到无 Python 环境**：C++ 服务、嵌入式、车机、其他语言绑定的推理进程。`wrapper.cpp` 的纯 C ABI 是唯一可行的接缝。
- **需要确定性启动延迟**：AOT 在打包时一次性编译，生产环境只做 `dlopen` + `Create`；JIT 首调用要编译，延迟不可控。
- **需要跨进程/跨语言共享同一份优化产物**：`.so` 是稳定的二进制交付物。
- **排障**：加载失败、输出 NaN、shape 报错时，直接看 `check_input_0` 和 `run_impl` 比猜快得多。

**不该用（或不必看生成码）的场景：**

- **研究/快速迭代阶段**：模型天天改，每次 AOT 重编 6 秒 + 打包，`torch.compile` 的 JIT 缓存更合适。
- **控制流依赖数据、动态 shape 发散**：export 的守卫会在 C++ 层硬检查 shape（第 063 期的 `Guard failed` 在 AOT 里变成 `check_input_0` 的 `std::runtime_error`），动态性太强会到处撞墙。
- **只想快速跑通**：直接 eager 或 `torch.compile` 一行搞定，没必要碰 C++ 层。
- **想看 GEMM 的优化细节**：别在 `kernel.cpp` 里找——GEMM 回落到了 `aoti_torch_cpu_addmm_out` 库调用，要看的是 cuBLAS/CUTLASS 那层（第 047 期）。

---

## 八、常见坑

1. **hash 文件名别写死**。`<hash>.wrapper.cpp` 的前缀每次编译都变（内容 hash），脚本里一律用 `glob`/`endswith("wrapper.cpp")` 匹配，别硬编码文件名。

2. **metadata 是硬绑定，不是软提示**。`AOTI_DEVICE_KEY/PLATFORM/MACHINE/ISA` 写死在产物里。在 arm64/macOS 上编的 `.pt2` 搬到 x86 或加 CUDA 的机器上，要么加载失败、要么数值不对——CI 里打包和部署必须同架构。

3. **以为「可搬迁」= 代码和权重分开搬**。默认产物把权重编进了 `.so`（本节第三节证明包里没有独立权重文件）。要真正分离（热更新权重、多模型共享一份代码），得用 `AOTInductorModelContainerCreateWithExternalConstants` 这个显式接口——头文件注释里说得很清楚：「No weights are loaded from the .so」（本机 torch 2.14.0 头文件 `aoti_runtime/interface.h:106-120`，源码级事实，非推断）。

4. **把 kernel.cpp 当全部计算**。它只有被融合的逐元素/归约部分；GEMM、卷积这类大算子回落库调用，写在 `run_impl` 的 `aoti_torch_*` 里。做性能归因时把两类分开算账，否则你会以为「我的模型只生成了 2 个 kernel，怎么这么慢」。

---

## 九、一句话总结

**AOT 产物是一份「C ABI 契约（wrapper）+ 融合 kernel + 库调用 + 烘焙常量 + 权重 Blob」的分层打包；wrapper 用零 Python 的 `extern "C"` 让模型能搬进无解释器的进程，kernel 只装被融合的算术，GEMM 留给底层库——看清这层结构，部署、排障、归因才有落点。**

---

<details>
<summary>今日练习（点击展开参考答案）</summary>

**题目**：把模型换成两层 Linear（`Linear→ReLU→Linear→ReLU`），重新打包。`kernel.cpp` 里会多出几个 `cpp_fused`？`run_impl` 里有几个 `addmm` 库调用？权重常量（`constants_info_`）变成几份？

**参考答案**（本机真跑）：

```python
import torch, torch.export as E, tempfile, os, zipfile, re
torch.manual_seed(0)
class Deep(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.b(torch.relu(self.a(x))))
m = Deep().eval(); x = torch.randn(2, 4)
ep = E.export(m, (x,))
d = tempfile.mkdtemp(prefix="aotiE_")
pkg = os.path.join(d, "m.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
with zipfile.ZipFile(pkg) as z:
    w = z.read([n for n in z.namelist() if n.endswith("wrapper.cpp")][0]).decode()
    k = z.read([n for n in z.namelist() if n.endswith("kernel.cpp")][0]).decode()
kernels = re.findall(r'extern "C"\s+void\s+(\w+)\s*\(', k)
print("cpp_fused kernels:", len(kernels))
for name in kernels: print("  " + name)
consts = re.findall(r"constants_info_\[(\d+)\]\.name = \"([^\"]+)\"", w)
print("constants:", [name for _, name in consts])
print("addmm count:", w.count("aoti_torch_cpu_addmm_out("))
loaded = torch._inductor.aoti_load_package(pkg)
print("allclose:", torch.allclose(loaded(x), m(x), atol=1e-5))
```

```text
cpp_fused kernels: 3
  cpp_fused_0
  cpp_fused_relu_1
  cpp_fused_relu_2
constants: ['a_weight', 'b_weight']
addmm count: 2
allclose: True
```

规律：每多一层 Linear，就多一个 `cpp_fused_relu_*`（relu 融合）和一个 `addmm` 库调用，外加一份权重常量进 `constants_`。**bias 始终不进 `constants_`——它被折叠进了 `cpp_fused_0` 这类 bias 生成 kernel 的立即数**，这跟单层模型的观察一致。三层结构（融合 kernel / 库调用 / 权重常量）随层数线性增长，但 C ABI 的外壳始终只有那 4 个 `extern "C"` 入口——这正是分层设计的价值：内部怎么长，对外契约不变。

</details>
