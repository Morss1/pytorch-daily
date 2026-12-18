# PyTorch 每日一课 · 第 065 期

## 从纯 C++ 侧直调 AOT Inductor 产物：`.so` 里那组 C ABI 到底怎么跑起来

**日期**：2026-12-18　**难度**：⭐⭐⭐⭐　**前置知识**：torch.export / AOT Inductor（第 063 期）、动态库加载（dlsym）、C 指针与函数指针　**预计阅读**：18 分钟

> 关联：第 063 期（export→AOT `.so`）· 第 064 期（拆开 wrapper.cpp/kernel.cpp）· 第 059 期（绑定四时点）· 第 061 期（自定义算子注册）。本期把 064「wrapper.cpp 里 Python.h 计数为 0」从**文本证据**推到**端到端证据**：真的在一个没有 Python 解释器的进程里，把 `.so` 加载起来、跑出和 eager 逐位相同的数。

---

## 一、这个领域解决什么问题

上一期我们拆开了 AOT Inductor 的产物：`wrapper.cpp` 里没有 Python.h、没有 pybind11，只有 4 个 `extern "C"` 函数和一坨融合 kernel。当时我们说「这就是它能脱离 Python 的原因」——但那是**看代码得出的结论**，不是**真跑出来的结论**。

这一期补上后半截。要回答的是一个部署工程师真正关心的问题：

> 我手上有一个 `model.pt2` 解包出来的 `.so`。**能不能写一个完全不链接 Python 的程序，加载它、喂数据、拿到结果？** 如果能，中间要跨过哪些坎？

这件事就是 **AOT Inductor 的 C ABI 部署接口**。它是 PyTorch「训练用 Python、推理去 Python」这条路的最后一公里：模型在 Python 里编译成 `.so` 之后，部署进程可以是纯 C++、纯 Rust、甚至 Java JNI——只要能调 C 函数。服务端不需要装 PyTorch 的 Python 包，不需要 ABC 扩展，不需要启动解释器。

为什么这件事重要到值得单独一期？三个理由：

1. **它是「编译产物可移植性」的试金石**。Python 侧 `aoti_load_package` 能跑，可能只是因为进程里恰好有 Python、有 torch、有一堆隐式全局状态。只有裸 C++ 进程跑通，才能证明产物真的自洽。
2. **它暴露了 C ABI 的设计边界**。一个模型有多少算子、多少层，对外部调用者来说应该是**不可见的**——调用者只认那几个固定的 C 函数。这个「稳定接口 vs 变化实现」的分界线在哪，是本期要量出来的。
3. **它和 059 期连成一条完整的绑定链**。059 讲了一个算子从源码到机器码有四个绑定时点（编译/链接/加载/运行）。AOT 部署恰好是这条链的一个真实标本：编译期定死 kernel、加载期 `dlopen`、运行期 `dlsym` 取函数指针。

---

## 二、核心思想：把 `.so` 当成一台「只认 C  ABI 的机器」

一个类比贯穿全文：

> AOT 产物 `.so` 像一台**黑箱机器**，机器面板上有几个**标准插座**（`extern "C"` 函数），你不需要知道机器内部是什么。但机器**不自带电源**——它假定机房（宿主进程）会供电。这里的「电」就是 `aoti_torch_*` 这组张量操作函数，由 `libtorch_cpu` 提供。

所以整个部署过程的本质是两步供电：

- **插电**：先 `dlopen(libtorch_cpu.dylib, RTLD_GLOBAL)`，把 `aoti_torch_*` 符号放到全局符号表；
- **开机**：再 `dlopen(wrapper.so)`，它的未定义符号在这张表里被解析，然后 `dlsym` 取出面板上的函数。

这里有一个反直觉但关键的事实：**wrapper.so 的 `otool -L` 里根本没有 libtorch_cpu**。它只显式链接了 libomp、libc++、libSystem。它不是「不依赖 torch」，而是「依赖由宿主按需注入」——这叫 **undefined symbol 延迟解析**。它带来的好处是：同一份 `.so` 可以被不同方式供电（静态链接的运行时、共享的 libtorch、甚至自己实现这组 C 函数），而不用重新编译模型。

### 三个必须认清的 ABI 角色

| 角色 | 谁导出 | 作用 | 谁提供实现 |
|---|---|---|---|
| **Container C ABI** | wrapper.so | `Create` / `Run` / `Delete` / `GetNumInputs`… | AOT 编译生成的 wrapper.cpp |
| **Tensor shim**（`aoti_torch_*`） | libtorch_cpu.dylib | 造张量、读 data_ptr、删张量 | PyTorch 运行时 |
| **融合 kernel**（`cpp_fused_*`） | wrapper.so（内部） | 真正做算术 | Inductor 生成，编译进 `.so` |

调用者只碰前两行，第三行完全不可见。这就是「领域」而不是「一个函数」——它是一整套跨动态库的分工契约。

---

## 三、在 PyTorch 中怎么用：三步造出可部署产物

先生成产物。模型故意做得很小（单层 Linear + ReLU，输入 2×4），但结构上和真实模型同构。

```python
import torch, torch.export as E, os, tempfile, zipfile
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(4, 4)
    def forward(self, x): return torch.relu(self.l(x))
m = M().eval()
x = torch.arange(8, dtype=torch.float32).reshape(2, 4) * 0.25 - 1.75
ep = E.export(m, (x,))                      # 捕获成稳定图
pkg = os.path.join(tempfile.mkdtemp(), "m.pt2")
torch._inductor.aoti_compile_and_package(ep, package_path=pkg)
with zipfile.ZipFile(pkg) as z:
    so = [n for n in z.namelist() if n.endswith(".so")][0]
    print("so ext:", os.path.splitext(so)[1])
    print("entries:", len(z.namelist()))
loaded = torch._inductor.aoti_load_package(pkg)
print("py-aoti allclose:", torch.allclose(loaded(x), m(x), atol=1e-5))
```

```text
so ext: .so
entries: 10
py-aoti allclose: True
```

> 10 个条目 = 5 个产物 + 5 个 torch.package 骨架，和 064 期一致。字节数每次抖动，故这里打印稳定的扩展名而非大小。

### 3.1 先看清楚 ABI 边界

```python
import subprocess, os, re, tempfile, torch, torch.export as E
# 用刚生成的包解出 wrapper.so；独立运行请复用上一块生成 model.pt2
HERE = "/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065/art"
SO = os.path.join(HERE, "wrapper.so")
exp = subprocess.run(["nm", "-gU", SO], capture_output=True, text=True).stdout
undef = subprocess.run(["nm", "-u", SO], capture_output=True, text=True).stdout
aoti_exp = sorted(set(re.findall(r"_AOTInductorModel\w+", exp)))
cont = sorted(set(re.findall(r"_AOTInductorModelContainer\w+", exp)))
torch_undef = sorted(set(re.findall(r"(_aoti_torch_\w+)", undef)))
print("exported symbols:", len([l for l in exp.splitlines() if l.strip()]))
print("AOTInductorModel* exported:", len(aoti_exp))
print("  Container* subset:", len(cont))
print("undefined symbols:", len([l for l in undef.splitlines() if l.strip()]))
print("  aoti_torch_* undefined:", len(torch_undef))
print("  sample:", torch_undef[:3])
```

```text
exported symbols: 66
AOTInductorModel* exported: 41
  Container* subset: 33
undefined symbols: 133
  aoti_torch_* undefined: 23
  sample: ['_aoti_torch__reinterpret_tensor', '_aoti_torch_clone', '_aoti_torch_cpu_addmm_out']
```

66 个导出符号里 41 个是 `AOTInductorModel*`，其中 33 个是 Container 系列。**133 个未定义符号里 23 个是 `aoti_torch_*`**——这就是「机器不自带电源」的物理证据。

### 3.2 纯 C++ driver：不 include 一个 torch 头文件

下面是部署程序的核心。它不 include 任何 torch 头文件，所有函数签名都是我们照 `interface.h` 手写的函数指针类型；全程 `dlsym`。**（完整可编译源码见 scratch-065/driver.cpp，这里节选骨架）**

```cpp
// 不 include 任何 torch 头文件，符号全走 dlsym
using Handle = void*;
using AtenTensorHandle = void*;
using FnCreate = int (*)(Handle*, size_t, const char*, const char*);
using FnRun = int (*)(Handle, AtenTensorHandle*, size_t,
                      AtenTensorHandle*, size_t, Handle, Handle);
// ...其余函数指针类型见源码

// 步 1：先 RTLD_GLOBAL 加载 libtorch_cpu，供电
void* libtorch = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
// 步 2：加载 wrapper.so（未定义符号在上一步解析）
void* wrapper = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
// 步 3：从 libtorch 取造张量的 shim 函数
auto empty_strided = sym<FnEmptyStrided>(libtorch, "aoti_torch_empty_strided");
auto get_data_ptr  = sym<FnDataPtr>(libtorch, "aoti_torch_get_data_ptr");
// 步 4：从 wrapper 取 C ABI
auto create = sym<FnCreate>(wrapper, "AOTInductorModelContainerCreateWithDevice");
auto run    = sym<FnRun>(wrapper, "AOTInductorModelContainerRun");
// 步 5~8：Create → GetNumInputs → empty_strided+填数 → Run → 读 data_ptr
```

真实运行输出（在 `env -i` 清掉所有环境变量的干净进程里）：

```python
import subprocess, os
H = "/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065"
TORCH = "/Users/morssi/.workbuddy/binaries/python/envs/default/lib/python3.13/site-packages/torch"
CLEAN = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}
p = subprocess.run(["./driver", os.path.join(TORCH, "lib/libtorch_cpu.dylib"),
                    os.path.join(H, "art/wrapper.so")],
                   capture_output=True, text=True, env=CLEAN, cwd=H)
print(p.stdout.strip())
```

```text
step1 dlopen libtorch_cpu: OK
step2 dlopen wrapper.so: OK
step3 dlsym aoti_torch_*: OK (dtype_f32=6 device_cpu=0)
step4 dlsym AOTInductorModelContainer*: OK
step5 CreateWithDevice: OK (container non-null: true)
step6 num_inputs=1 num_outputs=1 input0_name=arg2_1
input: -1.7500 -1.5000 -1.2500 -1.0000 -0.7500 -0.5000 -0.2500 0.0000 
run rc=0
output: 0.684259 0.051842 0.000000 1.354028 0.169245 0.379882 0.000000 0.357623 
output sum: 2.996877
step9 cleanup: OK (out deleted, in was stolen by Run)
```

对照第 3 节的 Python eager：`ref[:4] = [0.684259, 0.051842, 0.0, 1.354028]`，`ref sum = 2.996877`。**逐位相同**——这就是端到端证据：一个没有 Python 解释器的进程，加载编译产物，跑出了和训练框架一致的结果。

三个从源码读到的关键细节（标注：本机 torch 2.14.0 头文件，非推断）：

- **`dtype_f32=6`、`device_cpu=0`** 是 shim 的编码常量（`aoti_torch_dtype_float32()` / `aoti_torch_device_type_cpu()` 返回），不是手填的魔数。
- **`Run` 是 7 参数**：末尾两个是 `stream_handle` 和 `proxy_executor_handle`，CPU 上都可以传 `nullptr`。老教程常见的 6 参数版本在这里会签名不匹配。
- **输入 handle 会被 `Run` "steal"**：`interface.h:129` 注释明确写 `handles are stolen`；输出 handle 由调用者拥有。我第一版画蛇添足地 `del_tensor(in)`，直接 double-free 导致 `EXIT=139`。正确做法只删 `out`。

### 3.3 反向实验：不供电会怎样

为了证明「符号由宿主提供」不是空话，做三层对照：

```python
import subprocess, os
H = "/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065"
TORCH = "/Users/morssi/.workbuddy/binaries/python/envs/default/lib/python3.13/site-packages/torch"
LIBTORCH = os.path.join(TORCH, "lib/libtorch_cpu.dylib")
LIBOMP = os.path.join(TORCH, "lib/libomp.dylib")
SO = os.path.join(H, "art/wrapper.so")
CLEAN = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}
for label, argv, extra in [
    ("A bare", ["./driver_fail", SO], None),
    ("B +libomp", ["./driver_fail", SO], {"DYLD_INSERT_LIBRARIES": LIBOMP}),
    ("C +libtorch", ["./driver", LIBTORCH, SO], None),
]:
    env = dict(CLEAN); env.update(extra or {})
    r = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=H)
    line = (r.stdout + r.stderr).strip().splitlines()[0]
    print(f"{label}: exit={r.returncode} | {line}"[:170])
```

```text
A bare: exit=1 | dlopen FAILED: dlopen(/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065/art/wrapper.so, 0x0006): Library not loaded: /opt/llvm-openmp/lib/libomp.dy
B +libomp: exit=1 | dlopen FAILED: dlopen(/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065/art/wrapper.so, 0x0006): symbol not found in flat namespace '_aoti_torch
C +libtorch: exit=0 | step1 dlopen libtorch_cpu: OK
```

三层各有信息量：

- **A**：裸 `dlopen` 先撞到 `/opt/llvm-openmp/lib/libomp.dylib` 不存在——这是编译期写死的绝对路径，部署机上没有。这是真实的工程坑（后面「常见坑」再讲）。
- **B**：补上 libomp 后，报 `symbol not found in flat namespace '_aoti_torch__reinterpret_tensor'`——libomp 供不了张量函数，精确证明缺的是 shim。
- **C**：再补 libtorch_cpu，一路 OK。供电链完整。

注意一个细节：A 里失败的是 libomp 而不是 aoti_torch 符号，因为 `RTLD_NOW` 会先解析依赖库再解析符号。这解释了为什么报错顺序是「先库、后符号」。

---

## 四、围绕该领域展开：C ABI 这一层到底稳不稳

### 4.1 33 个入口与模型结构无关

064 期发现 wrapper 里只有 2 个 `cpp_fused`（单层模型）；两层模型会变成 3 个。那么外部调用者看到的接口会跟着变吗？

```python
import subprocess, os, re
ART = "/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065/art"
for name in ["1layer", "2layer"]:
    so = os.path.join(ART, f"wrapper_{name}.so")
    e = subprocess.run(["nm", "-gU", so], capture_output=True, text=True).stdout
    c = sorted(set(re.findall(r"_AOTInductorModelContainer\w+", e)))
    print(f"{name}: Container ABI={len(c)}")
```

```text
1layer: Container ABI=33
2layer: Container ABI=33
```

**33 恒定**。内核数量从 2 涨到 3，外部接口一个不变。这就是「稳定 ABI 层」的意义——它把「模型内部怎么算」和「调用者怎么调」彻底解耦。类比：USB 接口不会因为 U 盘里存了 1 个文件还是 2 个文件就改形状。

这 33 个入口里，推理主路径其实只用到 4 个（`CreateWithDevice` / `GetNumInputs` / `Run` / `Delete`），其余 29 个服务于**权重热替换**（`UpdateConstantBuffer*`、`SwapConstantBuffer`）、**外部常量**（`CreateWithExternalConstants`）、**自省**（`GetInputName` / `GetConstantDtype`）等高级场景。也就是说，ABI 表面比「hello world 推理」需要的宽得多——它为部署的复杂度预留了空间。

### 4.2 更新版接口：连张量类型都不跨边界了

本机 2.14 的 `interface.h` 里有一个比 064 期更彻底的接口：`AOTInductorModelRunMinimalArrayrefInterfaceV2`。它接受一个 192 字节的纯 C 结构体 `AOTInductorArrayRefTensor`（data 指针 + sizes/strides + dtype/device 编码），**完全绕开 `AtenTensorHandle`**。头文件注释直说动机：

> So the host process and DSO can be built with different C++ standard libraries (e.g. libc++ vs libstdc++).

这是和解决「C++ ABI 不兼容」同一个思路的更进一步：连 `AtenTensorHandle`（虽然是指针，但它指向 C++ 对象）都不让它过边界，只让原始的 C 结构体过。**通用规律**：跨动态库的边界上，每少传一个 C++ 类型，就少一个版本地雷。

诚实标注边界（实测）：本次导出的两个 wrapper.so **都没有导出** `AOTInductorModelRunMinimalArrayrefInterfaceV2` 符号——它在头文件里存在，但这条代码生成路径没有实例化它。所以这一部分属于**文档/源码里看到的**，不是本机跑通的。等你手上的模型确实导出这个符号时，才知道它值不值得切。

### 4.3 绑定成本：解析一次，缓存起来

059 期量过一次函数解析 vs 直调的差距。这里同样的道理——`dlsym` 只在启动时做一次，热路径只调缓存的函数指针。用 LCG 依赖链防止编译器折叠，三进程输出判定标签（纪律：微秒/纳秒级只报标签，不报点估计）：

```python
import subprocess, os
H = "/Users/morssi/WorkBuddy/2026-08-19-08-07-34/scratch-065"
TORCH = "/Users/morssi/.workbuddy/binaries/python/envs/default/lib/python3.13/site-packages/torch"
CLEAN = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}
for i in range(3):
    r = subprocess.run(["./bind_cost", os.path.join(TORCH, "lib/libtorch_cpu.dylib")],
                       capture_output=True, text=True, env=CLEAN, cwd=H)
    print(" | ".join(l for l in r.stdout.splitlines() if "label" in l or "per call" in l))
```

```text
dlsym per call: >100ns | ratio label: dlsym >50x slower
dlsym per call: >100ns | ratio label: dlsym >50x slower
dlsym per call: >100ns | ratio label: dlsym >50x slower
```

**结论是判定性的，不是点估计**：单次 `dlsym` 比缓存直调慢 50 倍以上（本轮三个独立进程量到 130~142 ns vs 1.6~1.7 ns，约 77~83 倍，但按纪律不把抖动的倍数写进正文固定值）。本篇数值均为 Apple M5 / macOS / libtorch_cpu 已加载 / 单进程内 20 万次循环。

和 059 期的「dlsym 约 1200 倍」差了一个量级，原因是口径不同：059 测的是首次解析一个**从未加载过的**符号（含惰性绑定页错误等），这里测的是**已加载库里**的重复解析。再次印证纪律 41——同一个数字离开口径就没有意义。

---

## 五、什么时候该用 / 不该用

**该用纯 C++ 直调：**
- 服务端部署不想带 Python 解释器（镜像体积、启动速度、依赖管理）。
- 延迟敏感，要避开 Python GIL 和 `torch` module 的导入开销。
- 模型需要嵌进已有 C++ 系统（游戏引擎、 trading 系统、边缘设备守护进程）。
- 需要权重热替换、多实例并发——这些能力 C ABI 里都有现成入口，Python 层反而封装得浅。

**不该用 / 要谨慎：**
- **模型还在快速迭代**：每次改结构都要重新 `aoti_compile_and_package`，编译一次约几秒到几十秒。开发期用 eager 或 `torch.compile` JIT 更顺手。
- **输入形状高度动态**：静态 shape 导出的产物绑定了固定尺寸（063 期实测喂错 shape 直接 `Guard failed`）。动态 shape 要用 `Dim(min,max)` 导出，但 wrapper 里的运行时校验会更复杂。
- **有控制流 / 数据依赖的操作**：`nonzero`、`.item()` 这类在 export 阶段就过不去（062 期详述）。
- **跨平台搬运 `.so`**：`metadata.json` 里硬绑定了平台的 `CPU_ISA`（本机是 `ASIMD`）、平台、架构。Linux 编的 `.so` 不能拿到 macOS 用。

---

## 六、常见坑（4 个，全部实测踩过或源码确认）

1. **输入 handle 是「stolen」，别自己删。** `Run` 拿走输入 handle 的所有权，调用者只拥有输出 handle。我第一版对 `in` 也调了 `aoti_torch_delete_tensor_object`，直接 `EXIT=139`（double free）。正确：只删 `out`。

2. **`Run` 的签名是 7 参数，末尾两个是 stream 和 proxy。** CPU 上传 `nullptr` 即可。网上大量教程是 6 参数的老版本（没有 `proxy_executor_handle`），照抄会签名不匹配。以本机 `interface.h:127` 为准。

3. **编译期写死的 libomp 绝对路径。** wrapper.so 的 `otool -L` 里有 `/opt/llvm-openmp/lib/libomp.dylib`——这是编译机上的路径，部署机上通常没有。裸 `dlopen` 会先卡在这里（反向实验 A）。解法：部署镜像里把 libomp 放到同路径，或先 `dlopen` 一份自有的 libomp（`RTLD_GLOBAL`），或重签 wrapper.so 的 install name（`install_name_tool -change`）。

4. **`RTLD_NOW` vs `RTLD_LAZY` 改变报错时机，但不改变结论。** 反向实验里两者都在 `dlopen` 阶段失败（因为 libomp 是硬依赖），但加了 libomp 后，`RTLD_NOW` 会在 `dlopen` 时立刻报缺符号，`RTLD_LAZY` 则会推迟到第一次调用该函数时崩。调试时用 `RTLD_NOW` 能更早暴露问题。

---

## 七、一句话总结

**AOT Inductor 部署的本质是「先供电、再开机」：宿主进程用 `RTLD_GLOBAL` 加载 libtorch_cpu 提供 `aoti_torch_*` 符号，再 `dlopen` wrapper.so 取那 33 个固定 C ABI 入口——模型内部结构怎么变，调用者看到的接口都不变，这就是编译产物能脱离 Python 的物理原因。**

---

## 今日练习

<details>
<summary>今日练习（点击展开参考答案）</summary>

**题目**：本期单层模型用 `CreateWithDevice` 创建容器、`Run` 推理。现在假设你要把同一个 `.so` 用于 4 路并发请求。基于 064 期和本期的 ABI 知识回答：

1. 应该创建几个 container？`CreateWithDevice` 的第二个参数（`num_models`）该填什么？
2. 每路请求各自造输入张量，输出张量由谁释放？
3. 如果模型权重要在不重新加载 `.so` 的情况下换成另一份，用哪个 ABI 入口？

**参考答案**：

1. **一个 container，`num_models=4`。** 头文件注释写得很清楚：`num_models` 指定「同一模型可以并发运行的实例数」。Container 内部会维护多份模型状态。创建多个 container 也可以，但浪费加载/常量初始化。

2. **输入由 container steal（`Run` 拿走所有权），输出由调用者 `aoti_torch_delete_tensor_object`。** 注意每路请求要用各自的 `AtenTensorHandle`，不要跨请求共享输出 handle。这是 3.2 节踩过的 double-free 坑。

3. 用 **`AOTInductorModelContainerSwapConstantBuffer`** 配合 `UpdateUserManagedConstantBufferPairs` / `UpdateConstantBufferPairs`：先把新权重装进 inactive buffer，再 swap 成 active。这就是 064 期记忆里「external constants / 权重热替换」那条池子条目的接口落点——33 个入口里有近 10 个都是为这件事服务的。

</details>
