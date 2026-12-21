# PyTorch 每日一课 · 第 066 期

## AOT Inductor 的权重常量：从焊死在 `.so` 里到运行时热替换

- **日期**：2026-12-21
- **难度**：⭐⭐⭐⭐
- **前置知识**：`torch.export` 与 AOT Inductor（第 063 期）、wrapper.cpp/kernel.cpp 分层（第 064 期）、C ABI 直调（第 065 期）
- **预计阅读**：18 分钟
- **关联**：第 064 期 · 「包内无独立权重文件」不是铁律，换个开关就有；第 065 期 · external constants 是 C ABI 直调的下一步

---

## 一、这个领域解决什么问题

AOT Inductor 把模型编译成一个 `.so`，推理时脱离 Python 直接 `dlopen` 跑（第 063~065 期）。代价是：**权重被焊死在产物里**。默认配置下，改一个权重数字就要重新编译整个 `.so`——本机一次 AOT 编译几秒到几十秒，大模型上是分钟级。

生产环境有三个绕不开的需求：

1. **换权重不换代码**：量化后的权重、微调后的新权重、多租户各自权重，都想复用同一份编译好的 kernels。
2. **热更新不中断推理**：在线服务不能为了换权重停进程重载 `.so`。
3. **大模型装不下**：1B+ 参数塞进 `.so` 的 data 段，链接器吃不消，且每次加载整块读进内存。

这一期讲的就是这套机制：**AOT 编译期常量（constant）到底存在哪、有几种存放形态、怎么在运行时替换**。话题单位是「常量的存放与生命周期」，不是某一个 config 参数。

## 二、核心思想：模具与原料

把 `.so` 想成**模具**，权重想成**原料**：

- 默认做法把原料直接浇进模具（weight 字节写进 `.so` 的 data 段）。要换原料，就得重浇一个模具——这就是重编译。
- 外置做法把模具和原料分开：`.so` 里只留一个「去某处取原料」的指针，权重放进独立的 `.blob` 文件。**换原料不换模具**。

这里要先分清楚 AOT 里两个概念：

| | 输入 input | 常量 constant |
|---|---|---|
| 何时确定 | 每次推理调用时传入 | 导出/编译时就固定 |
| 走哪条路 | `Run(inputs, outputs)` 的参数 | 编译进产物或外置 blob |
| 例子 | 待推理的张量 `x` | Linear 的 weight、bias |

**只有常量能被外置和替换**——输入本来就是每次调用现传的，不存在「焊死」问题。所以这个领域的本质是「编译期常量如何脱离编译产物而独立存活」。

PyTorch 给了三个层级的开关（本机 torch 2.14.0 源码里看到的）：

- `aot_inductor.package_constants_on_disk_format`：常量单独落到磁盘，`"binary_blob"` 或 `"pickle_weights"`；
- `aot_inductor.package_constants_in_so`：常量是否编进 `.so`（默认 `True`）；
- C ABI 层 `AOTInductorModelContainerCreateWithExternalConstants` / `UpdateConstantBufferPairs` / `SwapConstantBuffer`：加载时注入外部权重、双缓冲原子切换（声明在 `interface.h`，本期只做源码阅读，不写 C++ driver——留作练习）。

## 三、在 PyTorch 中怎么用

先建一个最小的 Linear + ReLU 模型，权重填成**已知常数** 0.5 / 0.25（这样后面每一步输出都能手算核对），输入全 1。

四档配置各编译一次，看 `.pt2` 包里到底多了什么文件：

```python
import torch, torch.export as E, io, zipfile

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

m = M().eval()
with torch.no_grad():
    m.l.weight.fill_(0.5)
    m.l.bias.fill_(0.25)
x = torch.ones(2, 4)
ep = E.export(m, (x,))

configs = [
    ("default", {}),
    ("blob", {"aot_inductor.package_constants_on_disk_format": "binary_blob"}),
    ("pickle", {"aot_inductor.package_constants_on_disk_format": "pickle_weights"}),
    ("no_so", {"aot_inductor.package_constants_in_so": False,
               "aot_inductor.package_constants_on_disk_format": "binary_blob"}),
]
for tag, cfg in configs:
    buf = io.BytesIO()
    torch._inductor.aoti_compile_and_package(ep, package_path=buf, inductor_configs=cfg)
    buf.seek(0)
    with zipfile.ZipFile(buf) as z:
        names = z.namelist()
        blobs = [n for n in names if n.endswith(".blob")]
        wfiles = [n for n in names if "/weights/" in n]
        print(f"{tag:8s} entries={len(names):2d} blob={len(blobs)} weight_files={len(wfiles)}")
```

```text
default  entries=10 blob=0 weight_files=0
blob     entries=11 blob=1 weight_files=0
pickle   entries=12 blob=0 weight_files=1
no_so    entries=11 blob=1 weight_files=0
```

读法：默认档 10 个条目、没有独立权重文件——这就是第 064 期的反直觉点。打开 `binary_blob` 后多出一个 `.blob`；`pickle_weights` 则多出 `weights_config.json` 和 `data/weights/weight_0`；`no_so` 档把 `package_constants_in_so` 关掉，blob 仍在。

> 第 064 期说「包内无独立权重文件」，那是**默认配置下的事实**，不是 AOT 的必然。换个开关，独立权重文件就出现了——两期不矛盾，是配置不同。

## 四、围绕该领域展开

### 4.1 核心证据：同一份 `.so`，换 blob 就换输出

这是整个领域最硬的一条证据。把 blob 里的权重从 0.5 换成 2.0，其余一切不动（包括 `.so` 本身），看输出：

```python
import torch, torch.export as E, io, zipfile, hashlib

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

m = M().eval()
with torch.no_grad():
    m.l.weight.fill_(0.5)
    m.l.bias.fill_(0.25)
x = torch.ones(2, 4)
ep = E.export(m, (x,))
buf = io.BytesIO()
torch._inductor.aoti_compile_and_package(
    ep, package_path=buf,
    inductor_configs={"aot_inductor.package_constants_on_disk_format": "binary_blob"})
buf.seek(0)
with zipfile.ZipFile(buf) as z:
    names = z.namelist()
    blob_name = [n for n in names if n.endswith(".blob")][0]
    so_name = [n for n in names if n.endswith(".so")][0]
    blob = z.read(blob_name)

print("blob bytes:", len(blob))
print("blob == weight:", blob == torch.full((4, 4), 0.5).numpy().tobytes())
print("bias in blob:", torch.full((4,), 0.25).numpy().tobytes() in blob)

def repack(new_weight):
    out = io.BytesIO()
    with zipfile.ZipFile(buf) as zin, zipfile.ZipFile(out, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if new_weight is not None and item.filename.endswith(".blob"):
                data = new_weight.numpy().tobytes()
            zout.writestr(item, data)
    return out.getvalue()

def so_bytes(pkg):
    with zipfile.ZipFile(io.BytesIO(pkg)) as z:
        return z.read(so_name)

def run(pkg):
    return torch._inductor.aoti_load_package(io.BytesIO(pkg))(x)

pkg_orig = repack(None)
pkg_w2 = repack(torch.full((4, 4), 2.0))
o1 = run(pkg_orig)
o2 = run(pkg_w2)
print("so identical:", so_bytes(pkg_orig) == so_bytes(pkg_w2))
print("orig row0:", [round(v, 4) for v in o1[0].tolist()])
print("w2   row0:", [round(v, 4) for v in o2[0].tolist()])
print("all 2.25:", all(abs(v - 2.25) < 1e-4 for v in o1.flatten().tolist()))
print("all 8.25:", all(abs(v - 8.25) < 1e-4 for v in o2.flatten().tolist()))
```

```text
blob bytes: 64
blob == weight: True
bias in blob: False
so identical: True
orig row0: [2.25, 2.25, 2.25, 2.25]
w2   row0: [8.25, 8.25, 8.25, 8.25]
all 2.25: True
all 8.25: True
```

逐条读：

- `blob bytes: 64` = 4×4 个 float32；`blob == weight` 逐位相等，说明 blob 就是权重的原始字节，没有额外封装。
- `bias in blob: False`——**blob 里只有 weight，没有 bias**。bias 去哪了？下一节解答。
- `so identical: True`：两份包里的 `.so` 逐字节相同，重打包只动了一个 blob 文件。
- 权重 0.5 时输出 `relu(4×0.5 + 0.25) = 2.25`；换成 2.0 后 `relu(4×2.0 + 0.25) = 8.25`。**代码一行没改，输出全变**。

这就是「代码不变、权重可变」的物理证据，也是量化部署、权重热更新的地基。

### 4.2 常量的两种命运：weight 走 blob，bias 被烘焙

同为常量，weight 和 bias 的待遇不同。看 `.so` 的字节里有没有权重的原始字节：

```python
import torch, torch.export as E, io, zipfile

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l(x))

m = M().eval()
with torch.no_grad():
    m.l.weight.fill_(0.5)
    m.l.bias.fill_(0.25)
x = torch.ones(2, 4)
ep = E.export(m, (x,))
wpat = torch.full((4, 4), 0.5).numpy().tobytes()
bpat = torch.full((4,), 0.25).numpy().tobytes()

for tag, cfg in [("default", {}),
                 ("blob", {"aot_inductor.package_constants_on_disk_format": "binary_blob"})]:
    buf = io.BytesIO()
    torch._inductor.aoti_compile_and_package(ep, package_path=buf, inductor_configs=cfg)
    buf.seek(0)
    with zipfile.ZipFile(buf) as z:
        so = z.read([n for n in z.namelist() if n.endswith(".so")][0])
        ksrc = z.read([n for n in z.namelist() if n.endswith(".kernel.cpp")][0]).decode()
    print(f"{tag:8s} weight_in_so={wpat in so} bias_in_so={bpat in so} "
          f"bias_literal={('0.25' in ksrc)}")
```

```text
default  weight_in_so=True bias_in_so=False bias_literal=True
blob     weight_in_so=False bias_in_so=False bias_literal=True
```

- 默认档 `weight_in_so=True`：权重字节确实焊在 `.so` 里，所以没有独立文件。
- blob 档 `weight_in_so=False`：权重搬出去了，`.so` 里只剩引用。
- 两档 `bias_in_so=False`，但 kernel.cpp 里能搜到 `0.25` 字面量——**bias 被编译期折叠成了立即数**，直接写进指令，不占 blob、也不在 data 段。

这接上第 064 期的发现（bias 被烘焙成立即数）：**weight 是 GEMM 的操作数，必须作为数据块供 kernel 读取；bias 作为仿射加项，被 Inductor 折叠进计算**。所以热替换能换 weight，换不了被烘焙的 bias——这是理解「哪些常量可替换」的关键。

> 推断标注：bias 折叠的具体判定逻辑（为何 4 元素折叠而 weight 不折叠）是从产物反推的，未逐行读 Inductor 的 fold 判定源码。

### 4.3 blob 大小 = 权重参数 × 4

外置 blob 只装 weight，所以它的大小可以精确预测。$$|\text{blob}| = 4 \sum_i |W_i| \quad (\text{float32})$$ 扫几档模型验证（bias 不进 blob，所以 4×4 单层是 64 B 而不是 $(16+4)\times4=80$ B）：

```python
import torch, torch.export as E, io, zipfile

def blob_bytes(nlayer, dim):
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ls = torch.nn.ModuleList([torch.nn.Linear(dim, dim) for _ in range(nlayer)])
        def forward(self, x):
            for l in self.ls:
                x = torch.relu(l(x))
            return x
    m = M().eval()
    x = torch.ones(2, dim)
    ep = E.export(m, (x,))
    buf = io.BytesIO()
    torch._inductor.aoti_compile_and_package(
        ep, package_path=buf,
        inductor_configs={"aot_inductor.package_constants_on_disk_format": "binary_blob"})
    buf.seek(0)
    with zipfile.ZipFile(buf) as z:
        n = [x for x in z.namelist() if x.endswith(".blob")][0]
        return z.getinfo(n).file_size

for nl, d in [(1, 4), (2, 4), (3, 4)]:
    print(f"layers={nl} dim={d} weight_f32={nl * d * d} blob_bytes={blob_bytes(nl, d)}")
```

```text
layers=1 dim=4 weight_f32=16 blob_bytes=64
layers=2 dim=4 weight_f32=32 blob_bytes=128
layers=3 dim=4 weight_f32=48 blob_bytes=192
```

三档完全吻合：16/32/48 个 float32 → 64/128/192 字节。这条规律在估算大模型 blob 体积时很有用——一个 1B 参数的 fp32 模型，blob 就是 4 GB，据此决定走 mmap 还是分块加载。

### 4.4 与已发各期的位置关系

- **第 063 期**（export→AOT）：那期把模型变成 `.so`，产物里「1 个 `.so` + 2 个 `.cpp`」，没拆常量。本期拆开常量的存放位置。
- **第 064 期**（wrapper.cpp/kernel.cpp）：那期的反直觉点是「包内无独立权重文件」。本期给出反例——开 `binary_blob` 就有，且揭示 bias 走立即数、weight 走 blob 的分工。
- **第 065 期**（C ABI 直调）：那期用 `dlopen` + 7 参数 `Run` 跑通产物，练习里点了 `CreateWithExternalConstants` 三个入口名但没实测。本期把这条线的 Python 侧（改 blob 重打包）跑通，C ABI 侧留给练习。

沿这条链走下来就完整了：**编译产物结构 → 脱离 Python 运行 → 产物内常量可替换**。

### 4.5 C ABI 层的运行时替换：双缓冲（源码阅读，非本机实测）

Python 侧重打包能换权重，但要「不中断推理地热替换」，得看 C ABI。`interface.h` 里声明了两个关键机制（**源码里看到的，本机未写 C++ 驱动实测**）：

- `AOTInductorModelContainerCreateWithExternalConstants(...)`：创建容器时直接注入外部常量，注释明确写「zero-copy of tensor storage, user retains ownership」——用户持有权重内存、零拷贝，模型从 `.so` 里不加载任何权重。
- `AOTInductorModelContainerUpdateConstantBufferPairs(..., use_inactive, ...)` + `RunConstantFolding` + `SwapConstantBuffer`：先把新权重写进**非活跃缓冲**（`use_inactive=True`），在那里跑完常量折叠，再原子地 swap 成活跃缓冲。推理线程始终读活跃缓冲，所以替换不打断服务。

这套双缓冲是「热更新不中断」的真正实现，Python 侧的改 blob 重打包做不到（它要重新加载整个包）。

> 证据边界：以上三个入口的语义来自本机 torch 2.14.0 头文件注释；本机 CPU 环境可编译 AOT 产物，但要实跑这条 C ABI 链需写 `dlopen` driver（第 065 期套路），本期未做，留给练习。

## 五、什么时候该用 / 不该用

**该用外置 blob / external constants：**

- 同一份 kernels 配多组权重（量化版、微调版、A/B 测试）；
- 需要不中断服务的权重热更新（走 C ABI 双缓冲）；
- 模型大到 `.so` 装不下，或想用 mmap 按需载入权重（配合 `force_mmap_weights`）；
- 量化权重想零拷贝直接喂给推理（避免反序列化进 `.so` data 段）。

**不该用（保持默认内嵌）：**

- 权重终身不变、模型小、追求最简单部署——默认档条目最少、加载路径最短；
- 只有 Python 侧消费者，且不在意重编译成本；
- 环境对 `.pt2` 的附属文件管理不熟：外置档多了 `.blob` 或 `data/weights/`，拷贝产物时容易漏带。

## 六、常见坑

1. **blob 只装 weight，不装 bias**。以为「导出所有参数」就错了——bias 被折叠成立即数，改 blob 改不到 bias。想换 bias 得连 `.so` 一起重编。

2. **换 blob 不做 shape/dtype 校验**。实测把 4×4 的 blob 换成 3×4 的字节（48 B 而非 64 B），`aoti_load_package` 照样加载成功、不报错，输出却是垃圾。**契约靠调用方自觉**，替换前必须自己核对字节数和 dtype。

3. **默认档没有可替换的东西**。不开 `package_constants_on_disk_format`，包里压根没有 `.blob`，「改权重」只能重编。要在编译期就决定好常量是否外置——运行时无法把内嵌常量抠出来。

4. **`pickle_weights` 档目前主要给 Python 用**。config 注释写明它「Can only be load back from python using `aoti_load_package`」，且带 FQN 映射；跨语言 C++ 部署应选 `binary_blob` + external constants，别选 pickle。

## 七、一句话总结

AOT Inductor 的权重常量默认焊死在 `.so` 里；打开 `binary_blob` 后 weight 外置成独立 blob（bias 仍被烘焙成立即数），同一份 `.so` 换 blob 就能换输出——这是量化部署与权重热更新的地基，而真正不中断推理的热替换要靠 C ABI 的双缓冲。

## 今日练习

<details>
<summary>参考答案</summary>

**题目**：沿用正文的 2 层模型（各 Linear(4,4) + ReLU），把第 2 层的权重换成全 1，验证输出变化。提示：blob 里两层权重按顺序拼接，第 1 层占前 64 字节，第 2 层占后 64 字节。

**思路**：复刻 4.1 的 `repack`，只改 blob 后半段。用 `struct` 定位偏移量：

```py
import torch, torch.export as E, io, zipfile

torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(4, 4)
        self.l2 = torch.nn.Linear(4, 4)
    def forward(self, x):
        return torch.relu(self.l2(torch.relu(self.l1(x))))
m = M().eval()
x = torch.ones(2, 4)
ep = E.export(m, (x,))
buf = io.BytesIO()
torch._inductor.aoti_compile_and_package(
    ep, package_path=buf,
    inductor_configs={"aot_inductor.package_constants_on_disk_format": "binary_blob"})
buf.seek(0)

with zipfile.ZipFile(buf) as z:
    blob_name = [n for n in z.namelist() if n.endswith(".blob")][0]
    blob = z.read(blob_name)
print("blob bytes:", len(blob))  # 128 = 两层各 64

out = io.BytesIO()
with zipfile.ZipFile(buf) as zin, zipfile.ZipFile(out, "w") as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == blob_name:
            new_blob = blob[:64] + torch.ones(4, 4).numpy().tobytes()
            data = new_blob
        zout.writestr(item, data)
out.seek(0)

ref = m(x)
got = torch._inductor.aoti_load_package(out)(x)
print("changed:", not torch.allclose(ref, got, atol=1e-4))
```

第 2 层权重换成全 1 后，输出必然改变（`changed: True`）。**关键**：blob 内权重顺序 = 导出图里常量的顺序，与模型定义顺序一致，但不要依赖这个顺序硬编码偏移——更稳的做法是从 `ExportedProgram` 的 state_dict 拿到每个参数的 FQN 和大小，用 `pickle_weights` 档的 `weights_config.json` 对照。

**进阶**：查 `interface.h` 里 `UpdateConstantBufferPairs` 的完整参数表，用第 065 期的 `dlopen` driver 套路写一个 C++ 程序，实测 `use_inactive=True` → `RunConstantFolding` → `SwapConstantBuffer` 的三步热替换。这是本期留的 C ABI 未实测部分。

</details>
