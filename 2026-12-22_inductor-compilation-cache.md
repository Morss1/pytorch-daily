# PyTorch 每日一课 · 第 067 期

## Inductor 的编译缓存体系 —— 一次 `torch.compile` 的活，为什么不用每次都重干

**日期**：2026-12-22　**难度**：⭐⭐⭐⭐　**前置知识**：`torch.compile` 的基本用法（第 003 期）、Python 装饰器与字典缓存、对「编译」一词有「源码→机器码」的直觉
**预计阅读时间**：20 分钟
**关联**：第 003 期 · `torch.compile` 的编译入口；第 052 期 · C++ 扩展那 5 秒编译费；第 053 期 · Inductor 生成码；第 063/064/066 期 · export → AOT 部署链（那条链上的每次 AOT 编译都在付同一笔「编译税」，本期讲清楚这笔税怎么被缓存摊薄）

---

## 一、这个领域解决什么问题

`torch.compile(model)` 第一次跑一个模型要等好几秒——第 052 期量过，光是把 `<torch/extension.h>` 编进一个翻译单元就是 3.57 秒、982 MB 峰值内存。第 063~066 期每次 `aoti_compile_and_package` 也要等几秒。**如果每次启动进程都从零付这笔钱，编译路线在生产里就没法用了。**

编译缓存要解决的就是这件事：**把「这次编译的结果」存下来，下次遇到同样的活，直接取货，不再重干。**

但它不是「一个缓存」这么简单。一次 `torch.compile` 经过 Dynamo（抓图）→ AOTAutograd（拆前向反向）→ Inductor（生成 kernel、调编译器）三道工序，每道工序的产物都能缓存，而且缓存的**粒度、key、失效条件、存活范围全都不一样**。它们叠成一层漏斗：越靠外的缓存命中越省事，但 key 越严格、命中率越低；越靠内的缓存越容易命中，但省下的活越少。

这一期就把这个漏斗拆开看：一共有几层、每层 key 由什么组成、怎么观测命中、以及什么时候你会被它坑——尤其是「benchmark 跑出来第一次特别慢」和「改了代码却好像没生效」这两类经典问题。

> 证据边界先说清楚：本期所有 counter、落盘产物、耗时判定全部在**本机 torch 2.14.0 / Apple M5 / CPU** 真跑（scratch-067）；counter 名称与默认值在**本机源码**里核对过（标「源码」处）。NVIDIA GPU 上的 Triton/autotune 缓存层本机无法实测，只在末尾标为跨硬件迁移提示。

---

## 二、核心思想：四层缓存是个漏斗

用「厨房出菜」打个比方。你要做一道菜（`model` 处理一个输入）：

- **第 0 层 · 进程内帧缓存（Dynamo code cache）**：厨师站在灶台前，刚做过的这一道记住了配方，同一份订单再来直接端——**最快，但下班（进程退出）就忘**。
- **第 1 层 · FX Graph Cache**：把「这道菜的工序单」写进公共菜谱柜（磁盘）。换一个厨师（新进程）来，翻菜谱柜就能照着做，不用重新看你的代码想工序——**省掉 Dynamo 抓图**。
- **第 2 层 · AOTAutograd Cache**：工序单再细一层，把「前向怎么做、反向怎么配」分开存。命中它就省掉自动微分的图分解——**省掉 AOTAutograd 的活**。
- **第 3 层 · Inductor Code Cache**：最后把真正编译好的 `.so`（机器码）存在盘上。命中它连 C++ 编译器都不用启动——**省掉第 052 期那 3.57 秒**。

四层的关系有两个关键点：

1. **命中是「短路」的**：第 1 层命中，后面几层的产物往往也在（它们是一起序列化的）；第 1 层 miss，才往下走。所以你会看到 `fxgraph_cache_miss` 和 `autograd_cache_miss` 成对出现——这不是巧合，是同一条流水线的两级。
2. **key 越往外越严格**：第 0 层 key 是 Python code object + guard（shape/dtype/device 等）；第 1、2 层把图结构和 guard 序列化成 hash；第 3 层把生成码 + config + `torch_key`（torch/triton 版本指纹）编成 hash。**改模型里的一个常数，图的 hash 就变，整条链从头编译。**

缓存收益的盈亏平衡，本质是一次编译费被多少次调用摊薄。若编译一次花 $t_c$，每次调用相对 eager 省 $\Delta t$，则回本需要：

$$N^{*} = \frac{t_c}{\Delta t}$$

缓存把 $t_c$ 从「每个进程启动都付一次」变成「所有进程只付一次」——本机实测冷启动是秒级、热启动是亚秒级（见第五节），差 5 倍以上。这就是为什么第六节那几期 AOT 部署每次都要重新编译很疼，而正式服务起来之后就无所谓了。

---

## 三、在 PyTorch 中怎么用

### 3.1 缓存放在哪、怎么隔离

缓存默认落在系统临时目录下的 `torchinductor_<用户名>`。要自己控制位置，**必须在 `import torch` 之前**设 `TORCHINDUCTOR_CACHE_DIR`——这是踩过坑的（见第七节坑 1）。实验里我用 `tempfile.mkdtemp()` 给每个块一个干净目录：

```python
import os, tempfile
os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="ti_L0_")
import torch
```

### 3.2 第 0 层：进程内帧缓存

`torch._dynamo.utils.counters["stats"]["calls_captured"]` 记录 Dynamo 实际抓图的次数。连续调用同一个编译后模型，这个数不增长；`torch._dynamo.reset()` 清空进程内缓存后，下一次调用又抓一遍：

```python
import os, tempfile
os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="ti_L0_")
import torch
from torch._dynamo.utils import counters

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

net = torch.compile(Net().eval(), backend="inductor")
x = torch.randn(64, 64)

def cap():
    return counters["stats"]["calls_captured"]

print("before any call:", cap())
for i in range(1, 4):
    net(x)
    print("call#%d: calls_captured=%d" % (i, cap()))
torch._dynamo.reset()
net(x)
print("after reset, next call: calls_captured=%d" % cap())
```

```text
before any call: 0
call#1: calls_captured=3
call#2: calls_captured=3
call#3: calls_captured=3
after reset, next call: calls_captured=6
```

读法：`call#1` 之后是 3 不是 1——本机 2.14.0 对一次编译触发 3 次 capture（推理 + AOT 分解等内部步骤），**具体次数是版本细节，别当常数背**。关键是 `call#2`/`call#3` 纹丝不动（命中帧缓存，不再抓图），`reset()` 之后又涨到 6（重新抓了 3 次）。注意 `counters` 是累积的，`reset()` 不把它清零。

### 3.3 落盘产物长什么样

编译一次，缓存目录里出现五类东西。把 hash 名归一化后数一数：

```python
import os, tempfile, pathlib, torch

C = tempfile.mkdtemp(prefix="ti_tree_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = C
import torch._inductor.codecache as cc

class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)

net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
root = pathlib.Path(cc.cache_dir())

# 归一层：把长 hash 名归一化，只数每类产物
def count(pattern):
    return len(list(root.rglob(pattern)))

print("fxgraph (序列化的图+guard):", count("fxgraph/*/*/*"))
print("aotautograd (前向+反向图):", count("aotautograd/*/*"))
print("kernel.cpp:", count("*.cpp"))
print("compiled .so:", count("*.so"))
print("lock files:", count("*.lock"))
```

```text
fxgraph (序列化的图+guard): 1
aotautograd (前向+反向图): 1
kernel.cpp: 2
compiled .so: 4
lock files: 2
```

这五类正好对应漏斗的每一层：`fxgraph/` 是第 1 层，`aotautograd/` 是第 2 层，`*.cpp` + `*.so` 是第 3 层（一个 wrapper `.so` + 一个 kernel `.so`，各自的 `.cpp`），`locks/` 是多进程并发编译时的文件锁。第 053/064 期拆开看的那两个 `.cpp`、那个 `.so`，就是这里的产物。

---

## 四、围绕该领域展开

### 4.1 两层磁盘缓存的命中信号

第 1、2 层的命中/失效写在 `counters` 里（`源码`：名称出现在 `torch/_inductor/codecache.py:2445/2462` 与 `torch/_functorch/_aot_autograd/autograd_cache.py`）。同一段编译代码，在两个**独立进程**里跑——第一个是冷缓存，第二个复用同一目录：

```python
import os, tempfile, subprocess, sys

CACHE = tempfile.mkdtemp(prefix="ti_counter_")
PY = sys.executable
WORKER = r'''
import os, torch
from torch._dynamo.utils import counters
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
print("inductor:", dict(counters.get("inductor", {})))
print("aot:", dict(counters.get("aot_autograd", {})))
'''
env = dict(os.environ)
env["TORCHINDUCTOR_CACHE_DIR"] = CACHE
for tag in ("cold", "warm"):
    p = subprocess.run([PY, "-c", WORKER], capture_output=True, text=True, env=env)
    print("=== %s ===" % tag)
    print(p.stdout.strip())
```

```text
=== cold ===
inductor: {'fxgraph_cache_miss': 1}
aot: {'total': 1, 'autograd_cache_miss': 1, 'autograd_cache_saved': 1, 'ok': 1}
=== warm ===
inductor: {'fxgraph_cache_hit': 1}
aot: {'total': 1, 'autograd_cache_hit': 1, 'ok': 1}
```

冷进程：`fxgraph_cache_miss` + `autograd_cache_miss` + `autograd_cache_saved`（ miss 之后把结果写盘）。热进程：两个 `hit`，没有 `saved`——因为盘上已经有了。**这就是 4.1 开头说的「成对出现」**：一个 miss 拖着下游一起 miss，一个 hit 带着下游一起 hit。

### 4.2 缓存的 key 由什么组成

第 3 层输出的 hash 名，是判断「key 变没变」最直接的信号：key 不变就复用旧 `.so`，key 变就新建一个。用「每步新增了几个 kernel」观测（**注意要数全部 hash，不能只取排序后第一个**——这是我踩的坑 5）：

```python
import os, tempfile, subprocess, sys

PY = sys.executable
WORKER = r'''
import os, sys, pathlib, torch
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
bias = float(sys.argv[2]); shape = int(sys.argv[3])
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + bias)
net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(shape, shape))
r = pathlib.Path(sys.argv[1])
hashes = sorted({p.name.split(".")[0] for p in r.rglob("*.main.cpp")})
print("count:", len(hashes))
'''

def run(cache, bias, shape):
    p = subprocess.run([PY, "-c", WORKER, cache, str(bias), str(shape)],
                       capture_output=True, text=True)
    return int([l for l in p.stdout.splitlines() if l.startswith("count:")][0].split()[1])

C = tempfile.mkdtemp(prefix="ti_key_")
n1 = run(C, 1.0, 64)   # 首次 -> 1 个 kernel
n2 = run(C, 1.0, 64)   # 完全相同 -> 仍 1 个（复用）
n3 = run(C, 2.0, 64)   # 改常数 -> 2 个
n4 = run(C, 1.0, 128)  # 改形状 -> 3 个
print("kernels after run1 (baseline):", n1)
print("kernels after run2 (same):    ", n2)
print("kernels after run3 (bias=2):  ", n3)
print("kernels after run4 (shape128):", n4)
print("same input reuses cache:", n2 == n1)
print("bias change invalidates:", n3 > n2)
print("shape change invalidates:", n4 > n3)
```

```text
kernels after run1 (baseline): 1
kernels after run2 (same):     1
kernels after run3 (bias=2):   2
kernels after run4 (shape128): 3
same input reuses cache: True
bias change invalidates: True
shape change invalidates: True
```

结论：同样的代码 + shape，第二次直接复用（还是 1 个 kernel）；把 forward 里的常数 `bias` 从 1.0 改成 2.0，图就变了 → 新建第 2 个 kernel；把输入 shape 从 64 改成 128，guard 变了 → 再新建第 3 个。所以 key 至少包含**图结构（含被折叠的常数）+ 输入 shape**，往外还叠 config 和版本指纹（`torch_key`）。这解释了一个反直觉现象：你把 `bias` 从常量改成 `nn.Parameter`，或者直接改了常数，编译缓存会整体失效——哪怕数学上只差一点点。

### 4.3 关掉第 1 层，会发生什么

`fx_graph_cache` 是第 1 层的总开关（`源码`：默认 `True`，在 config 里）。关掉它，观察 counter：

```python
import os, tempfile, subprocess, sys

CACHE = tempfile.mkdtemp(prefix="ti_fxoff_")
PY = sys.executable
WORKER = r'''
import os, torch
import torch._inductor.config as cfg
cfg.fx_graph_cache = False
from torch._dynamo.utils import counters
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
print("inductor:", dict(counters.get("inductor", {})))
print("aot:", dict(counters.get("aot_autograd", {})))
'''
env = dict(os.environ)
env["TORCHINDUCTOR_CACHE_DIR"] = CACHE
for tag in ("run1", "run2"):
    p = subprocess.run([PY, "-c", WORKER], capture_output=True, text=True, env=env)
    print("=== %s ===" % tag)
    print(p.stdout.strip())
```

```text
=== run1 ===
inductor: {}
aot: {'total': 1, 'autograd_cache_bypass': 1, 'ok': 1}
=== run2 ===
inductor: {}
aot: {'total': 1, 'autograd_cache_bypass': 1, 'ok': 1}
```

两点值得注意：

- `inductor` 的 counter 空了——第 1 层整个不工作，`fxgraph_cache_hit/miss` 都不会出现。
- AOT 层从 `autograd_cache_hit` 变成 `autograd_cache_bypass`。**关第 1 层不等于「只跳过第 1 层」**：AOTAutograd cache 依赖 FX graph cache 的序列化结果做 key，第 1 层关了，第 2 层也跟着作废（bypass）。漏斗的耦合就在这种地方露出来。

### 4.4 命中到底省了多少时间

绝对毫秒在不同进程间抖动大（第 039 期的教训），所以这里只输出**判定标签**，不写死点估计：

```python
import os, tempfile, subprocess, sys, statistics

PY = sys.executable
WORKER = r'''
import os, time, sys, torch
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor")
x = torch.randn(64, 64)
t0 = time.perf_counter(); net(x); t1 = time.perf_counter()
print("ms:", (t1 - t0) * 1000)
'''

def first_call_ms(env, cache):
    p = subprocess.run([PY, "-c", WORKER, cache], capture_output=True, text=True, env=env)
    return float([l for l in p.stdout.splitlines() if l.startswith("ms:")][0].split()[1])

C = tempfile.mkdtemp(prefix="ti_lat_")
# 父进程继承的环境里去掉缓存变量，统一由子进程 argv 指定
env = dict(os.environ)
env.pop("TORCHINDUCTOR_CACHE_DIR", None)
cold = first_call_ms(env, C)                    # 空缓存 -> 冷
warm = [first_call_ms(env, C) for _ in range(2)]  # 已有缓存 -> 热
ratio = cold / statistics.median(warm)
print("cold first call is seconds-level:", cold > 1000)
print("warm first call is sub-second:", all(w < 1000 for w in warm))
print("cold/warm > 5x:", ratio > 5)
```

```text
cold first call is seconds-level: True
warm first call is sub-second: True
cold/warm > 5x: True
```

本机冷启动约 3 秒级、热启动亚秒级、差 5 倍以上（两轮独立进程判定一致）。回到第二节的 $N^*$：对小模型，编译费要摊到几百甚至上千次调用才回本；对大模型、长序列，编译完一次跑很多步，摊薄就快得多——**这正是「训练/长推理值得 compile，短任务不值得」的量化根据**。

### 4.5 在整条链路里的位置

把第六节那几期串起来看，这些缓存不是孤立功能，而是同一套 Dynamo+Inductor 引擎在不同「编译时机」上的共享底座：

- **第 003 期 `torch.compile`**：JIT 路径，编译产物进本机缓存（本期讲的四层），立刻执行。
- **第 063~066 期 export + AOT**：AOT 路径，产物打包成 `.pt2`，部署到别的进程/机器。AOT 每次编译也走同一套 Inductor code cache（第 3 层），所以你连续 AOT 编译两次同样的模型，第二次会快——只是产物仍然会被完整打包。
- **第 052 期构建成本**：讲的是「一次编译到底贵在哪」，本期讲的是「怎么让这钱只付一次」。前者是成本的结构，后者是成本的摊销。

一句话归位：**缓存是编译路线的「复用层」，compile 与 AOT 是它的两种「消费方式」。** 它们是上下游，不是并列关系。

---

## 五、什么时候该用 / 不该用

**该依赖缓存的场景**：

- 服务化 / 长训练：进程起来编译一次，之后几万次调用摊薄编译费。
- CI 里反复跑同一批模型：共享一个缓存目录（挂载盘），跨 job 复用。
- AOT 部署包固定、权重热替换（第 066 期）：模型结构不变 → key 不变 → 编译产物稳定复用。

**不该依赖 / 要主动清缓存的场景**：

- **benchmark 冷启动**：如果你要测「用户第一次点开要等多久」，缓存会让你测成热的。用干净的 `TORCHINDUCTOR_CACHE_DIR` 或每次清目录。
- **验证「改代码是否生效」**：`torch._dynamo.reset()` 只清进程内第 0 层；磁盘三层靠 key 自动失效，一般不用手动清。但如果你改的是被 `-isystem` 引入的头文件（第 052 期的坑），key 可能没覆盖到，就要手动清盘缓存。
- **多机分布式**：各节点 cache dir 不共享就各编各的；共享要保证版本/架构一致，否则 `torch_key` 不匹配会反复 miss。
- **调试编译产物**：想看新生成的 `.cpp`，得先确认命中的是旧 `.so` 还是新编的——用 counter 判断，别靠猜。

---

## 六、常见坑

1. **`global_cache_dir` 运行期设置不生效**：本机 2.14.0 里 `icfg.global_cache_dir = "..."` 之后 `cc.cache_dir()` 仍指向系统临时目录；必须用 `TORCHINDUCTOR_CACHE_DIR` **在 import torch 之前**设。按 `源码` 的提示走环境变量这条路。
2. **`cache_stats()` 在 2.14.0 里调用会抛异常/返回 None**（本机实测），别拿它当 counter 用；观测命中请用 `torch._dynamo.utils.counters` 的 `inductor` / `aot_autograd` 两个子字典。
3. **benchmark 被缓存污染**：同一个进程内第二次调用命中帧缓存，测的是「热路径」不是「首次编译」；跨进程第二次命中磁盘缓存，测的是「热启动」。两种「第二次」含义不同，写结论时标清楚口径。
4. **关 `fx_graph_cache` 会连坐 AOTAutograd**：见 4.3，counter 从 `hit` 变 `bypass`，不是「只少一层」。
5. **数 hash 只取排序第一个会误判失效**：缓存目录会累积历史产物，新增的第 2、3 个 kernel 排在后面，取 `[0]` 会一直看到旧 hash，得出「改了没生效」的假结论。要数集合的全部元素（4.2 的做法）。

---

## 七、一句话总结

`torch.compile` 的编译结果被存在一层漏斗式缓存里——进程内帧缓存最快但随进程消亡，磁盘上的 FX graph / AOTAutograd / code cache 三层跨进程复用；key 由代码 + shape + config + 版本指纹共同决定，改任何一项就从头编译。理解这四层，你才知道「第一次慢」是首次税、「改了没生效」多半是 key 没变、以及 benchmark 到底测的是冷还是热。

---

## 八、今日练习

把 4.2 的实验改一改：**在模型不变、shape 不变的前提下**，只改 `torch._inductor.config.cpp.simdlen`（比如从默认改成 `256`），观察是否也会新建一个 kernel。想一想：如果它**没有**新建，说明 config 在不在第 3 层的 key 里？如果新建了，再去数一下 `counters` 里第 1、2 层是 hit 还是 miss——这能告诉你「改编译配置」和「改模型代码」在哪一层分叉。

<details><summary>今日练习 · 参考答案</summary>

```py
import os, tempfile, subprocess, sys

PY = sys.executable
WORKER = r'''
import os, sys, pathlib, torch
import torch._inductor.config as cfg
cfg.cpp.simdlen = int(sys.argv[2])   # 只改编译配置
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x * 2 + 1)
net = torch.compile(Net().eval(), backend="inductor")
net(torch.randn(64, 64))
r = pathlib.Path(sys.argv[1])
print("kernels:", len({p.name.split(".")[0] for p in r.rglob("*.main.cpp")}))
from torch._dynamo.utils import counters
print("inductor:", dict(counters.get("inductor", {})))
'''
C = tempfile.mkdtemp(prefix="ti_ex_")
# 先跑默认配置，再跑改了 simdlen 的配置；对比 kernels 数量与 counter
```

要点（**2026-12-23 第 068 期订正**：原答按推断写「第 1/2 层仍 hit」，本机双进程独立实测不成立）：`cpp.simdlen` 属于 `inductor_config`，而 `FxGraphHashDetails` 把 `config.save_config_portable()` 整份配置纳入 `_fx_graph_cache_key`（`codecache.py:1645`），所以改 `simdlen` 会让**第 1 层 FX Graph Cache 一起 miss**，连第 2 层一并失效；不是「只失效第 3 层」。核对第 068 期的 `debug_lines` 配料表可见 `inductor_config[cpp.simdlen]` 这一行。另外 `simdlen=256` 在 ARM 上匹配不到向量 ISA 会静默退标量（第 053 期），但这不影响它作为 key 的一部分。

</details>

---

## 九、跨硬件迁移提示（非本机实测）

- 本机是 CPU + Inductor C++ 后端，缓存分层对应 Dynamo / AOT / C++ code cache。**NVIDIA GPU 上第 3 层是 Triton kernel cache + CUDA autotune cache**，多出 `autotune_local_cache` / `binary_remote_cache` 等（config 里能看到这些开关），本机无 CUDA 无法实测。
- 「图结构 + shape + config + 版本指纹」这个 key 的构成思路是**跨硬件通用的抽象**：换到任何加速器，编译缓存都要回答同样四个问题——产物是什么、key 是什么、存在哪、何时失效。
- 具体到 TMA / wgmma / 线程块簇这些 NVIDIA 特有机制（第 044/046/047 期），它们的编译产物同样落在 code cache 里，但 key 还要额外绑 GPU 架构（SM 版本）——本机没有对应硬件，标为二手推断，不做实测结论。
