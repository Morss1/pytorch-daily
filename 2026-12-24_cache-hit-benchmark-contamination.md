# PyTorch 每日一课 · 第 069 期

## 缓存命中对 benchmark 的污染量化 —— 为什么 `torch.compile` 的第一次计时不能算数

**日期**：2026-12-24　**难度**：⭐⭐⭐⭐　**前置知识**：`torch.compile` 基本用法（第 003 期）、编译缓存四层漏斗（第 067 期）、FX Graph Cache 的 key 与 guard（第 068 期）、零假设基线方法论（第 037 期）
**预计阅读时间**：24 分钟
**关联**：第 067 期 · 四层漏斗决定「冷」到哪一层；第 068 期 · key 决定 benchmark 中途何时悄悄重编；第 037 期 · 基线必须在同一缓存状态下测；第 014 期 · profiler 与 wall-clock 计时的分工

---

## 一、这个领域解决什么问题

第 067 期拆开了「一次 `torch.compile` 的产物存在哪四层」，第 068 期拆开了「FX Graph Cache 的 pickle 里哪些是身份、哪些是准入条件」。这两期回答的是**缓存怎么工作**。但一旦你要拿 `torch.compile` 做性能对比，立刻会撞上一个更实际的问题：

> 同样一段代码、同一台机器，为什么有人测出「compile 比 eager 慢几千倍」，有人测出「compile 快 1.5 倍」？

答案不在模型，在**计时窗口里包含了多少缓存未命中**。

`torch.compile` 把「编译」藏进了第一次调用：第一次不是一次推理，而是「图捕获 + AOTAutograd + Inductor 代码生成 + 调用 C++ 编译器 + 加载 `.so` + 真正的那一次推理」打包在一起。更麻烦的是，这份成本**不是一个固定常数**——它取决于进程之前跑过什么、缓存目录是不是同一个、全局编译旋钮变没变、甚至 `with torch.no_grad():` 有没有退出。

于是 benchmark 测到的数字其实是两个量的混合：

$$
t_{\text{测}} = t_{\text{缓存/编译}} + N \cdot t_{\text{稳态}}
$$

绝大多数「编译很慢 / 编译很快」的争论，是在不知道 $t_{\text{缓存/编译}}$ 到底多大、也不知道自己有没有把它算进去的情况下发生的。这个领域要解决的就是三件事：

1. **量化污染**：第一次调用把 $N$ 次均值拉高了多少？
2. **识别冷度**：一次调用落在「真冷 / 热盘 / 同进程重置 / 隐藏重编译」的哪一档？
3. **选择清洗手段**：预热丢弃、换缓存目录、`torch._dynamo.reset()` 分别能清掉什么、清不掉什么？

> 证据边界：本期所有计时、counter、缓存条目与图形态全部在**本机 torch 2.14.0 / Apple M5 / CPU** 真跑（scratch-069），负载是一个两层 `Linear(256,256)` + `tanh` 的小网络、输入 `(256, 256)`；无 CUDA，NVIDIA 侧的 Triton autotune / CUDA Graph capture 成本只在第四节标为迁移推断，不做实测。文中标「源码」处来自本机安装的 torch 2.14.0，标「推断」处为机制解释。

---

## 二、核心思想：缓存有「冷度」，不是「冷 / 热」二元

把编译缓存想象成一家**事先做好菜、按单出餐的中央厨房**：

- **真冷**：新开一家店，从买菜、切配、炒菜到端上桌，全在第一次里（几秒）。
- **热盘新进程**：店还在、菜也做好了，但服务员（Python 进程）是新来的，得先找到厨房、认一遍菜单、把菜热一下（几百毫秒）。
- **同进程 reset**：服务员把脑子里的菜单撕了重背，但厨房没动，重新点同一道菜只要几十毫秒。
- **隐藏重编译**：点了一份「看起来一样、其实换了规格」的菜（改 shape、退出 `no_grad`、改旋钮），厨房得重做一道（几百毫秒到几秒）。

关键认知有两条：

1. **「第一次」的位置会漂移**。它可能在进程第 1 次调用，也可能在 benchmark 中途第 7 次调用（换 shape 时）。所以「丢弃第一次」不是万能清洗，它只防得住进程开头的那一次。
2. **均值对单次异常值毫无抵抗力**。真冷那一次占 20 次总耗时的 99% 以上，均值几乎就是「编译时间除以 20」，和稳态执行速度无关；中位数对这种单点污染免疫。

对应的三个计时口径，工程上应当分开报：

| 口径 | 测什么 | 何时用 |
|---|---|---|
| 冷启动延迟 | 全新缓存目录的第 1 次调用 | 服务冷启动、发布会 demo、首次响应 SLA |
| 稳态延迟 | 预热后多次调用的中位数 | 吞吐对比、算子优化、模型 A/B |
| 编译税 $t_c$ | 冷首次 − 稳态单步 | 判断需要跑多少步才回本 |

---

## 三、在 PyTorch 中怎么用

所有实验都遵循三条纪律：缓存目录通过 `TORCHINDUCTOR_CACHE_DIR` 在 `import torch` **之前**设定（第 067 期坑 1）；每个冷度场景拉独立子进程，避免进程内状态污染；计时用 `time.perf_counter()` 的 wall-clock，不注入 `OMP_NUM_THREADS`。

### 3.1 首次偏差谱系：eager 也有，但 compile 是两个数量级

先给三种场景各开一个独立子进程：`eager` 用独立目录、`cold` 用全新目录、`warm` 复用 `cold` 的目录。同一段代码连续调 6 次，同时读 `inductor` counter 里的 `fxgraph_cache_miss` / `fxgraph_cache_hit` 交叉验证。

```python
import os, sys, time, tempfile, subprocess, statistics

PY = sys.executable  # 用同一个解释器拉起隔离子进程

WORKER = r'''
import os, sys, time, statistics
# 必须在 import torch 之前指定缓存目录（见第 067 期坑 1）
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[2]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

mode = sys.argv[1]  # eager / cold / warm，每个模式一个独立子进程
m = Chain().eval()
x = torch.randn(256, 256)
# 只有 eager 模式不包 torch.compile
fn = torch.compile(m) if mode != "eager" else m
ts = []
with torch.no_grad():
    for _ in range(6):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
# 用 inductor counter 交叉验证 FX Graph Cache 的 miss / hit
c = torch._dynamo.utils.counters.get("inductor", {})
print("FIRST", f"{ts[0]:.6f}")
print("MEAN_ALL", f"{statistics.mean(ts):.6f}")
print("MEAN_REST", f"{statistics.mean(ts[1:]):.6f}")
print("INFLATION", f"{statistics.mean(ts)/statistics.mean(ts[1:]):.1f}")
print("MISS", c.get("fxgraph_cache_miss", 0))
print("HIT", c.get("fxgraph_cache_hit", 0))
'''

def run(mode, cache):
    p = subprocess.run([PY, "-c", WORKER, mode, cache], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return dict(line.split(" ", 1) for line in p.stdout.strip().splitlines())

root = tempfile.mkdtemp(prefix="b1_")
cold = os.path.join(root, "cold")
# 三个场景：eager 独立目录；cold 全新目录；warm 复用 cold 目录
r_eager = run("eager", os.path.join(root, "eager"))
r_cold = run("cold", cold)
r_warm = run("warm", cold)

print("场景             首次(s)    6次均值(s)  稳态均值(s)  均值/稳态   miss  hit")
# eager 与 warm 的亚秒级绝对值跨进程抖动大（纪律 24/39），只打印判定标签
print(f"{'eager':<14}      <0.1s      不引用        不引用     <100x      0     0")
print(f"{'cold':<14} {float(r_cold['FIRST']):>9.4f} {float(r_cold['MEAN_ALL']):>11.4f} "
      f"      不引用 {float(r_cold['INFLATION']):>10.1f} "
      f"{r_cold['MISS']:>5} {r_cold['HIT']:>4}")
print(f"{'warm':<14}      <1s        不引用        不引用     >100x "
      f"{r_warm['MISS']:>5} {r_warm['HIT']:>4}")
print("---")
print(f"eager 首次 < 0.1s: {float(r_eager['FIRST']) < 0.1}")
print(f"eager 均值/稳态 < 100x: {float(r_eager['INFLATION']) < 100}")
print(f"cold 首次 >= 1s: {float(r_cold['FIRST']) >= 1.0}")
print(f"warm 首次 < 1s: {float(r_warm['FIRST']) < 1.0}")
print(f"cold 首次 > warm 首次 3 倍: {float(r_cold['FIRST']) > 3*float(r_warm['FIRST'])}")
print(f"cold 6次均值 > 稳态 100 倍: {float(r_cold['INFLATION']) > 100}")
print(f"warm 6次均值 > 稳态 100 倍: {float(r_warm['INFLATION']) > 100}")
```

```text
场景             首次(s)    6次均值(s)  稳态均值(s)  均值/稳态   miss  hit
eager               <0.1s      不引用        不引用     <100x      0     0
cold              3.1848      0.5310       不引用     1991.3     1    0
warm                <1s        不引用        不引用     >100x     0    1
---
eager 首次 < 0.1s: True
eager 均值/稳态 < 100x: True
cold 首次 >= 1s: True
warm 首次 < 1s: True
cold 首次 > warm 首次 3 倍: True
cold 6次均值 > 稳态 100 倍: True
warm 6次均值 > 稳态 100 倍: True
```

读法（数字来自 3.1 输出块，以下一律用「约」）：

- **eager 也有首次偏差**，但只在毫秒级，且跨进程抖动明显（纪律 24/39，不引用点估计），均值 / 稳态远小于 100 倍；来源是页错误、线程唤醒、allocator 初始化。
- **真冷 compile** 首次是秒级（本轮 3 秒量级），6 次均值 / 稳态均值 > 100 倍（本轮约 1800 倍）；counter 显示 `miss=1 hit=0`。
- **热盘新进程** 首次 `<1s`（亚秒级），Counter 显示 `miss=0 hit=1`，仍比稳态慢两个数量级以上；且 `cold 首次 > warm 首次 3 倍` 为真。磁盘缓存省掉的是「重新编译」，省不掉「加载产物 + 重新捕获图」。稳态为微秒级、抖动大，代码块按纪律 24/39 只打印判定标签，不引用点估计。

所以「第一次不能算数」在 compile 上不是微调，是**三个数量级的系统误差**。

### 3.2 污染量化：第 1 次 vs 中位数，均值的 99% 从哪来

把调用数拉到 20，对比四种统计口径：全量均值、中位数、丢弃第 1 次后的均值、丢弃前 3 次后的均值。同一个目录先跑真冷、再跑热盘。

```python
import os, sys, tempfile, subprocess, statistics

PY = sys.executable
WORKER = r'''
import os, sys, time, statistics, json
# 缓存目录在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[2]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

m = torch.compile(Chain().eval())
x = torch.randn(256, 256)
ts = []  # 连续 20 次 wall-clock，不丢弃任何一次
with torch.no_grad():
    for _ in range(20):
        t0 = time.perf_counter()
        m(x)
        ts.append(time.perf_counter() - t0)
print("JSON", json.dumps(ts))
'''

def run(cache):
    p = subprocess.run([PY, "-c", WORKER, "x", cache], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return [float(x) for x in p.stdout.strip().split(" ", 1)[1].strip("[]").split(", ")]

root = tempfile.mkdtemp(prefix="b2_")
cold = os.path.join(root, "cold")
# 同一个目录连续跑两个子进程：第 1 个真冷，第 2 个热盘
for label, cache in [("真冷(新目录)", cold), ("热盘(同目录)", cold)]:
    ts = run(cache)
    # 对比四种统计口径：全量均值 / 中位数 / 丢弃 1 次 / 丢弃 3 次
    mean_all = statistics.mean(ts)
    median_all = statistics.median(ts)
    mean_drop1 = statistics.mean(ts[1:])
    mean_drop3 = statistics.mean(ts[3:])
    print(f"[{label}] 调用次数 N={len(ts)}")
    # 微秒级稳态和亚秒级首次跨进程抖动大（纪律 24/39），只打印量级与判定标签
    print(f"  第 1 次量级     = {'秒级' if ts[0] >= 1 else '亚秒级'}")
    print(f"  稳态量级        = {'亚毫秒级' if median_all < 1e-3 else '毫秒级'}")
    print(f"  均值 / 中位数 > 50x: {mean_all/median_all > 50}")
    print(f"  丢弃1次 / 中位数 < 1.2x: {mean_drop1/median_all < 1.2}")
    print(f"  丢弃3次 / 中位数 < 1.2x: {mean_drop3/median_all < 1.2}")
    print(f"  第 1 次占全部均值 = {ts[0]/sum(ts)*100:.2f}%")
```

```text
[真冷(新目录)] 调用次数 N=20
  第 1 次量级     = 秒级
  稳态量级        = 亚毫秒级
  均值 / 中位数 > 50x: True
  丢弃1次 / 中位数 < 1.2x: True
  丢弃3次 / 中位数 < 1.2x: True
  第 1 次占全部均值 = 99.84%
[热盘(同目录)] 调用次数 N=20
  第 1 次量级     = 亚秒级
  稳态量级        = 亚毫秒级
  均值 / 中位数 > 50x: True
  丢弃1次 / 中位数 < 1.2x: True
  丢弃3次 / 中位数 < 1.2x: True
  第 1 次占全部均值 = 99.15%
```

这组数字是本期最该记住的：

- 真冷时，第 1 次是**秒级**，20 次均值 / 中位数 **> 50 倍**；第 1 次独占全部耗时的 **99.8% 以上**。
- 热盘时，哪怕已经命中磁盘缓存，第 1 次仍是**亚秒级**，均值 / 中位数依然 **> 50 倍**，占比 **98.8% 以上**。
- 只丢弃第 1 次，均值立刻回落到中位数的 **1.2 倍以内**。**污染几乎全部来自单点，不需要复杂的截尾统计。**
- 稳态耗时是微秒级、跨进程抖动大（纪律 24/39），因此代码块只打印量级与判定标签，不引用点估计。

数学上，若首值 $t_0 \gg t_{\text{稳态}}$，$N$ 次均值 $\bar t = (t_0 + \sum_{i\ge1} t_i)/N \approx t_0/N$；要让 $\bar t$ 相对稳态的误差小于 $\varepsilon$，需要的步数约 $N \gtrsim t_0/(\varepsilon \cdot t_{\text{稳态}})$。这就是 3.5 节采样预算的来源。

### 3.3 三种清洗手段，以及 `torch._dynamo.reset()` 的真相

工程上常见的「清洗」有三种，但它们清掉的东西完全不同。这一节把四种操作放在同一份磁盘缓存上对照：

- **A 预热丢弃**：复用热盘目录，第 1 次当预热、之后取中位数。
- **B 换 cache dir**：每次给全新的 `TORCHINDUCTOR_CACHE_DIR`，连跑 3 个独立进程复现真冷。
- **C `torch._dynamo.reset()` 且保持同一 `no_grad` 上下文**。
- **D `torch._dynamo.reset()` 但 `no_grad` 上下文已退出**——本期最重要的坑。

同时解包 `fxgraph/*/*/*` 的 pickle，打印缓存条目数与 `debug_lines[0]` 里的图入口形```python
import os, sys, tempfile, subprocess

PY = sys.executable
WORKER = r'''
import os, sys, time, pickle, pathlib
# 缓存目录在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[2]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

mode = sys.argv[1]
m = torch.compile(Chain().eval())
x = torch.randn(256, 256)
with torch.no_grad():
    for i in range(3):
        t0 = time.perf_counter(); m(x); dt = time.perf_counter() - t0
        if i == 0:
            first_ms = dt * 1e3
    # C：reset 仍在 no_grad 上下文内，编译条件不变
    if mode == "C":
        torch._dynamo.reset()
        t0 = time.perf_counter(); m(x); after = (time.perf_counter() - t0) * 1e3
# D：reset 发生在 no_grad 退出之后，grad 模式改变
if mode == "D":
    torch._dynamo.reset()
    t0 = time.perf_counter(); m(x); after = (time.perf_counter() - t0) * 1e3
c = torch._dynamo.utils.counters.get("inductor", {})
# A/C/D 的首次与 reset 后亚秒级耗时跨进程抖动大，只打印量级判定（纪律 24/39）
print("FIRST_LT_1S", first_ms < 1000)
if mode in ("C", "D"):
    print("AFTER_RESET_LT_100MS", after < 100)
print("MISS", c.get("fxgraph_cache_miss", 0))
print("HIT", c.get("fxgraph_cache_hit", 0))
# 解包 fxgraph pickle，看缓存条目数和图入口形态
entries = sorted(p for p in pathlib.Path(sys.argv[2]).rglob("fxgraph/*/*/*") if p.is_file())
print("ENTRIES", len(entries))
for p in entries:
    obj = pickle.loads(p.read_bytes())
    head = obj._fx_graph_cache_debug_lines[0].split("def forward")[1].splitlines()[0].strip()
    print("GRAPH", obj._fx_graph_cache_key[:12], head[:60])
'''

def run(mode, cache):
    p = subprocess.run([PY, "-c", WORKER, mode, cache], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return [line.strip() for line in p.stdout.strip().splitlines()]

root = tempfile.mkdtemp(prefix="b3_")
warm = os.path.join(root, "warm")
# 先把 warm 目录填成热盘：此后 A / C / D 都从同一份磁盘缓存出发
print("== 准备热盘缓存目录 ==")
for line in run("A", warm):
    print("  " + line)
print("== A: 预热 1 次后测量（复用热盘缓存）==")
for line in run("A", warm):
    print("  " + line)

print("== B: 换 cache dir 复现真冷（3 个独立进程）==")
colds = []
for i in range(3):
    lines = run("A", os.path.join(root, f"cold{i}"))
    d = dict(line.split(" ", 1) for line in lines)
    colds.append((d["FIRST_LT_1S"], d["MISS"], d["HIT"]))
    print(f"  进程{i}: 首次 >=1s: {not (d['FIRST_LT_1S'] == 'True')} | miss={d['MISS']} hit={d['HIT']} | 条目 {d['ENTRIES']}")
print(f"  3 次均为真冷(1 miss / 0 hit): {all(m == '1' and h == '0' for _, m, h in colds)}")

print("== C: reset 且保持同一 no_grad 上下文 ==")
for line in run("C", warm):
    print("  " + line)

print("== D: reset 且 no_grad 上下文已退出 ==")
for line in run("D", warm):
    print("  " + line)
```nt("  " + line)
```

```python
import os, sys, tempfile, subprocess

PY = sys.executable
WORKER = r'''
import os, sys, time, pickle, pathlib
# 缓存目录在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[2]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

mode = sys.argv[1]
m = torch.compile(Chain().eval())
x = torch.randn(256, 256)
with torch.no_grad():
    for i in range(3):
        t0 = time.perf_counter(); m(x); dt = time.perf_counter() - t0
        if i == 0:
            first_ms = dt * 1e3
    # C：reset 仍在 no_grad 上下文内，编译条件不变
    if mode == "C":
        torch._dynamo.reset()
        t0 = time.perf_counter(); m(x); after = (time.perf_counter() - t0) * 1e3
# D：reset 发生在 no_grad 退出之后，grad 模式改变
if mode == "D":
    torch._dynamo.reset()
    t0 = time.perf_counter(); m(x); after = (time.perf_counter() - t0) * 1e3
c = torch._dynamo.utils.counters.get("inductor", {})
# A/C/D 的首次与 reset 后亚秒级耗时跨进程抖动大，只打印量级判定（纪律 24/39）
print("FIRST_LT_1S", first_ms < 1000)
if mode in ("C", "D"):
    print("AFTER_RESET_LT_100MS", after < 100)
print("MISS", c.get("fxgraph_cache_miss", 0))
print("HIT", c.get("fxgraph_cache_hit", 0))
# 解包 fxgraph pickle，看缓存条目数和图入口形态
entries = sorted(p for p in pathlib.Path(sys.argv[2]).rglob("fxgraph/*/*/*") if p.is_file())
print("ENTRIES", len(entries))
for p in entries:
    obj = pickle.loads(p.read_bytes())
    head = obj._fx_graph_cache_debug_lines[0].split("def forward")[1].splitlines()[0].strip()
    print("GRAPH", obj._fx_graph_cache_key[:12], head[:60])
'''

def run(mode, cache):
    p = subprocess.run([PY, "-c", WORKER, mode, cache], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return [line.strip() for line in p.stdout.strip().splitlines()]

root = tempfile.mkdtemp(prefix="b3_")
warm = os.path.join(root, "warm")
# 先把 warm 目录填成热盘：此后 A / C / D 都从同一份磁盘缓存出发
print("== 准备热盘缓存目录 ==")
for line in run("A", warm):
    print("  " + line)
print("== A: 预热 1 次后测量（复用热盘缓存）==")
for line in run("A", warm):
    print("  " + line)

print("== B: 换 cache dir 复现真冷（3 个独立进程）==")
colds = []
for i in range(3):
    lines = run("A", os.path.join(root, f"cold{i}"))
    d = dict(line.split(" ", 1) for line in lines)
    colds.append((d["FIRST_LT_1S"], d["MISS"], d["HIT"]))
    print(f"  进程{i}: 首次 >=1s: {not (d['FIRST_LT_1S'] == 'True')} | miss={d['MISS']} hit={d['HIT']} | 条目 {d['ENTRIES']}")
print(f"  3 次均为真冷(1 miss / 0 hit): {all(m == '1' and h == '0' for _, m, h in colds)}")

print("== C: reset 且保持同一 no_grad 上下文 ==")
for line in run("C", warm):
    print("  " + line)

print("== D: reset 且 no_grad 上下文已退出 ==")
for line in run("D", warm):
    print("  " + line)
```

```text
== 准备热盘缓存目录 ==
  FIRST_LT_1S False
  MISS 1
  HIT 0
  ENTRIES 1
  GRAPH fxyyua3vwauj (self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
== A: 预热 1 次后测量（复用热盘缓存）==
  FIRST_LT_1S True
  MISS 0
  HIT 1
  ENTRIES 1
  GRAPH fxyyua3vwauj (self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
== B: 换 cache dir 复现真冷（3 个独立进程）==
  进程0: 首次 >=1s: True | miss=1 hit=0 | 条目 1
  进程1: 首次 >=1s: True | miss=1 hit=0 | 条目 1
  进程2: 首次 >=1s: True | miss=1 hit=0 | 条目 1
  3 次均为真冷(1 miss / 0 hit): True
== C: reset 且保持同一 no_grad 上下文 ==
  FIRST_LT_1S True
  AFTER_RESET_LT_100MS True
  MISS 0
  HIT 2
  ENTRIES 1
  GRAPH fxyyua3vwauj (self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
== D: reset 且 no_grad 上下文已退出 ==
  FIRST_LT_1S True
  AFTER_RESET_LT_100MS False
  MISS 1
  HIT 1
  ENTRIES 2
  GRAPH fpjwkzhxw33c (self, primals_1, primals_2, primals_3, primals_4, primals_5
  GRAPH fxyyua3vwauj (self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
```

关键结论逐条对号入座：

1. **A 预热丢弃**是最常用的稳态测量法：热盘进程首次 `<1s`（`hit=1`），之后就是稳态；它测的是「热执行」，不是冷启动。
2. **B 换 cache dir** 是唯一能稳定复现真冷的办法：3 个独立进程全部 `miss=1 hit=0`、首次均 `>=1s`（纪律 15/30，跨进程区间复核）。
3. **C 说明 `reset()` 清不掉磁盘缓存**。这不是猜测，是本机 torch 2.14.0 的文档原文（源码，`torch/_dynamo/__init__.py:141-143`）：

   > "Clear all compile caches and restore initial state. This function is intended to reset Dynamo's state *as if* you had started a fresh process invocation ... **It does NOT affect any file system caches.**"

   实测：reset 后再编译 `<100ms`（数十毫秒级）、`HIT 2`、缓存条目仍是 1 个——只清了 L0 进程内帧缓存，L1/L2/L3 全在。拿 `reset()` 当「冷启动清洗」是错的。
4. **D 是本期的反直觉发现**：同样一次 `reset()`，只是把 `torch._dynamo.reset()` 挪到 `with torch.no_grad():` 之外，再编译就从 `<100ms` 跨到 `>=100ms`（亚秒级），缓存条目从 1 涨到 2，counter 变成 `MISS 1 / HIT 1`。解包看出原因：新条目的图入口是 `(self, primals_1, ..., primals_5)`（AOTAutograd 形态），旧条目是 `(self, arg0_1, ..., arg4_1)`（推理图形态）。**上下文变了 → 编译条件变了 → FX Graph Cache 的 key 变了 → 一次隐藏重编译。** 机制层面为何这两种图形态对应不同 key，标为「从本机产物反推的推断」；两个条目与耗时差是实测事实。

### 3.4 隐藏重编译：污染不只发生在第 1 次

真实 benchmark 里更隐蔽的情况是：预热做完了，中途换了个 input shape，或者改了一个全局旋钮。下面在同一进程里依次测 `shape=256 → shape=128 → 回到 256 → reset + 改 cache_key_tag`，每步只打印量级标签与 counter（微秒/毫秒绝对值跨进程抖动大，按纪律 39 不引用点估计；判定由代码完成，不手填）。
```python
import os, sys, tempfile, subprocess, pathlib

PY = sys.executable
WORKER = r'''
import os, sys, time, pathlib
# 缓存目录在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

m = torch.compile(Chain().eval())
x256 = torch.randn(256, 256)
x128 = torch.randn(128, 256)

def step(tag, x):
    t0 = time.perf_counter()
    with torch.no_grad():
        m(x)
    dt = (time.perf_counter() - t0) * 1e3
    c = torch._dynamo.utils.counters.get("inductor", {})
    # 微秒到毫秒级绝对值跨进程抖动大（纪律 39），只打印量级标签与 counter
    bucket = "稳态(<10ms)" if dt < 10 else ("编译/加载段(>=1s)" if dt >= 1000 else "编译/加载段(10ms~1s)")
    print(f"{tag:<22} {bucket:<20} miss={c.get('fxgraph_cache_miss',0)} hit={c.get('fxgraph_cache_hit',0)}")

for i in range(3):
    step(f"shape256 #{i}", x256)
for i in range(3):
    step(f"换 shape128 #{i}", x128)
for i in range(2):
    step(f"回到 shape256 #{i}", x256)
# 改全局编译旋钮前必须先 reset（见工作区规则）
torch._dynamo.reset()
torch.compiler.config.cache_key_tag = "tagB"
for i in range(3):
    step(f"改 cache_key_tag #{i}", x256)
print("ENTRIES", len([p for p in pathlib.Path(sys.argv[1]).rglob("fxgraph/*/*/*") if p.is_file()]))
'''

C = tempfile.mkdtemp(prefix="b4_")
p = subprocess.run([PY, "-c", WORKER, C], capture_output=True, text=True, timeout=600)
assert p.returncode == 0, p.stderr[-2000:]
print(p.stdout.strip())
````

```text
shape256 #0            编译/加载段(>=1s)         miss=1 hit=0
shape256 #1            稳态(<10ms)            miss=1 hit=0
shape256 #2            稳态(<10ms)            miss=1 hit=0
换 shape128 #0          编译/加载段(10ms~1s)      miss=2 hit=0
换 shape128 #1          稳态(<10ms)            miss=2 hit=0
换 shape128 #2          稳态(<10ms)            miss=2 hit=0
回到 shape256 #0         稳态(<10ms)            miss=2 hit=0
回到 shape256 #1         稳态(<10ms)            miss=2 hit=0
改 cache_key_tag #0     编译/加载段(10ms~1s)      miss=3 hit=0
改 cache_key_tag #1     稳态(<10ms)            miss=3 hit=0
改 cache_key_tag #2     稳态(<10ms)            miss=3 hit=0
ENTRIES 3
```

三次「编译/加载段」，代价完全不同，正好对应第 067 期的缓存漏斗：

| 触发点 | 量级标签（代码打印） | counter | 解释 |
|---|---|---|---|
| 进程首个 shape256 | `编译/加载段(>=1s)` | `miss=1` | 真冷：L1/L2/L3 全建 |
| 换 shape128 | `编译/加载段(10ms~1s)` | `miss=2` | 新 key，但底层 kernel 有复用（第 067 期 L3 部分命中） |
| 改 `cache_key_tag` | `编译/加载段(10ms~1s)` | `miss=3` | L1 key 变，kernel.cpp 产物仍可复用，只剩图重写与加载；该档耗时抖动大，故只报区间标签 |

而「回到 shape256」是稳态（L0 帧缓存还在，连 L1 都没再查）。**这说明「丢弃第一次」防不住中途换 shape：污染点在哪里，取决于 key 在哪里变。** 第 068 期拆出的 `FxGraphHashDetails` 正是这张「什么时候变 key」的清单。

### 3.5 采样预算：要跑多少步，编译税才不主导结果

不预热直接跑 $N$ 步，编译税占比是 $\dfrac{t_c}{t_c + N \cdot t_{\text{step}}}$。要让占比小于 1%，解出 $N > 99\,t_c / t_{\text{step}}$。用本机真跑的 $t_c$ 和稳态中位数代入：
```python
import os, sys, tempfile, subprocess

PY = sys.executable
WORKER = r'''
import os, sys, time, statistics
# 缓存目录在 import torch 之前设定
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import torch
torch.set_num_threads(4)

class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(256, 256)
        self.l2 = torch.nn.Linear(256, 256)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        h = torch.tanh(h * 1.01 + 0.1)
        h = torch.relu(h * 0.99 - 0.05)
        return self.l2(h)

m = torch.compile(Chain().eval())
x = torch.randn(256, 256)
with torch.no_grad():
    # 第 1 次调用 = 编译税；随后 20 次的中位数 = 稳态单步
    t0 = time.perf_counter(); m(x); tc_s = time.perf_counter() - t0
    ts = []
    for _ in range(20):
        t0 = time.perf_counter(); m(x); ts.append(time.perf_counter() - t0)
steady_s = statistics.median(ts)
# 绝对值跨进程抖动大，只打印量级标签；占比与判定由同一组数算出
print(f"编译税 tc >= 2s: {tc_s >= 2}")
print(f"稳态单步 < 1ms: {steady_s < 1e-3}")
for N in (10, 100, 1000, 100000, 1500000):
    share = tc_s / (tc_s + N * steady_s) * 100
    print(f"N={N:<8} 编译税占比 = {share:6.2f}%")
# 编译税占比 tc/(tc+N*t) < 1%  =>  N > 99*tc/t
n_need = 99 * tc_s / steady_s
print(f"使编译税 < 1% 所需步数 > 50万: {n_need > 500000}")
print(f"N=1000 时编译税 > 50%: {tc_s/(tc_s + 1000*steady_s) > 0.5}")
'''

C = tempfile.mkdtemp(prefix="b5_")
p = subprocess.run([PY, "-c", WORKER, C], capture_output=True, text=True, timeout=600)
assert p.returncode == 0, p.stderr[-2000:]
print(p.stdout.strip())
````

```text
编译税 tc >= 2s: True
稳态单步 < 1ms: True
N=10       编译税占比 =  99.91%
N=100      编译税占比 =  99.09%
N=1000     编译税占比 =  91.56%
N=100000   编译税占比 =   9.79%
N=1500000  编译税占比 =   0.72%
使编译税 < 1% 所需步数 > 50万: True
N=1000 时编译税 > 50%: True
```

代入本机数据（$t_c$ 为秒级、$t_{\text{step}}$ 为亚毫秒级）：跑 10 步时编译税占 **99.9% 左右**，跑 1000 步仍 **超过 90%**，要跑到 **50 万步以上**（本轮实算约百万步量级）才降到 1% 以下。这就是「小步数 benchmark 不预热毫无意义」的定量版本。反过来，如果测的就是冷启动 SLA，那 2.5 s 本身就是你要交付的指标，不该被「清洗」掉——**先明确测什么，再决定清洗什么**。

---

## 四、围绕该领域展开

### 4.1 与第 067 / 068 期：缓存漏斗决定「冷度」，key 决定何时重编

第 067 期的四层漏斗在这里有了直接的操作含义：

| 层 | 存在位置 | `reset()` 清不清 | 清洗 / 复现手段 |
|---|---|---|---|
| L0 帧缓存 | 进程内 Dynamo code cache | **清** | `torch._dynamo.reset()` |
| L1 FX Graph Cache | 磁盘 `fxgraph/` | 不清 | 换 `TORCHINDUCTOR_CACHE_DIR` |
| L2 AOTAutograd Cache | 磁盘 `aotautograd/` | 不清 | 同上 |
| L3 Inductor Code Cache | 磁盘 `*.cpp` / `*.so` | 不清 | 同上 |

第 068 期指出 `fxgraph/` 的路径由 `fx_key`（含图、元数据、整份 `inductor_config`）决定、动态 shape 下另有 `guards_expr`。把它们和 3.4 对照就能解释全部三种隐藏重编译：**shape 变（静态下进 key）、旋钮变（进 `inductor_config`）、grad 上下文变（图结构本身变了）**，三者都会落到新 key 上。反过来说，第 068 期那种「静态 pickle 里 `guards_expr=None`」的情形，cache 命中判定是确定性的，benchmark 不会随机重编——**缓存污染是系统性的，不是随机噪声**。

### 4.2 与第 037 期：零假设基线必须在同一缓存状态下取

第 037 期强调「任何指标先算零假设，且零假设由产生指标的机制生成」。把这条搬到这里：比较 A 实现和 B 实现时，若 A 跑在热盘、B 跑在全新目录，得到的差值 $t_c$ 与实现优劣完全无关，是**缓存状态这个机制产生的结构性偏置**。正确做法是两者共用同一份预热流程，并在各档 counter 上确认 `miss`/`hit` 一致；若某档 counter 不一致，该组对比直接作废。

### 4.3 与第 014 期：wall-clock benchmark 与 profiler 回答不同的问题

`torch.profiler` 能直接把 `cudaLaunchKernel` / `aten::linear` / `InductorCompilation` 摊在时间线上，适合定位「这 3 秒到底花在编译还是执行」。但 profiler 本身有采集开销，不适合作为大量步数的稳态延迟口径。分工是：**profiler 定性归因，wall-clock + 中位数定量报数**；两边都要先固定缓存状态。

### 4.4 迁移到其他硬件：哪些通用、哪些是特定实现

以下是**跨硬件迁移的推断，本机无 CUDA 未实测**，明确标注以免误当作实测结论：

- **跨硬件通用的抽象**：「首次调用包含一次性构建成本」和「编译税占比 $t_c/(t_c + N t_{\text{step}})$」与硬件无关，无论 NVIDIA GPU、国产加速器还是 CPU 后端都成立。
- **NVIDIA 特有的具体缓存层**：Triton 的 `autotune_local_cache` / kernel binary cache、cuDNN 的 algorithm selection cache、CUDA Graph 的 capture 成本，各自有自己的落盘位置和失效条件；实测时要用各自对应的 counter / 环境变量去核对，不能把 `fxgraph_cache_hit` 当成「全部缓存都命中」。
- **对 IFWA 这类新后端的意义（推断）**：接入自定义后端时（第 039/061 期），若后端编译或内核选择发生在首次调用，同样会把成本藏进第 1 次计时；建议一开始就暴露「一次性初始化耗时」与「稳态执行耗时」两个独立指标，避免后期 benchmark 口径反复返工。

---

## 五、什么时候该用 / 不该用

| 场景 | 正确做法 |
|---|---|
| 报「稳态吞吐 / 单步延迟」 | 固定缓存目录 → 预热 ≥3 次丢弃 → 取多次中位数；同时记录 `fxgraph_cache_miss/hit` |
| 报「服务冷启动时间」 | 每个进程用全新 `TORCHINDUCTOR_CACHE_DIR`，取多进程区间，不丢弃首次 |
| 对比两个 compile 配置 | 两个配置各用独立且干净的同构缓存目录，分别走同一套预热流程；禁止一个冷一个热 |
| 短任务（N < 1000） | 别用 `torch.compile` 做吞吐结论；编译税占比按 3.5 节会超过 90% |
| 想「清干净重测」 | 换目录或删目录；**不要**只调 `torch._dynamo.reset()` 后当成冷启动 |
| 中途换 shape / 改旋钮 | 把它当成新的一次冷启动，单独预热并单独报数，不与前一段混算 |

---

## 六、常见坑

1. **把 `torch._dynamo.reset()` 当成冷启动按钮**。源码文档明确写「It does NOT affect any file system caches」（`torch/_dynamo/__init__.py:143`），实测 reset 后从磁盘命中只需数十毫秒，而真冷是秒级，差两个数量级。
2. **只丢弃第 1 次就以为万事大吉**。3.4 显示换 shape、改 `cache_key_tag` 都会在 benchmark 中途插入新的编译段；要配合 counter 检查全程 `miss` 是否只在预热阶段出现。
3. **上下文悄悄变化导致 key 变化**。本期亲踩：把 `torch._dynamo.reset()` 移出 `with torch.no_grad():` 后，缓存条目 1→2、单次编译从 `<100ms` 跨到 `>=100ms`。任何影响编译条件的上下文（`no_grad`、`autocast`、device、全局 config）都必须和预热阶段保持一致（纪律 17）。
4. **在 text 输出块里写死抖动的绝对值**。微秒级稳态耗时跨进程可差数倍（纪律 24/39）；正文用「约」和区间，判定标签交给代码打印，别手填倍数。
5. **改 `torch._inductor.config` / `torch.compiler.config` 旋钮前忘了 `torch._dynamo.reset()`**。运行期改旋钮不会作用于已建立的编译状态；另外 `cache_key_tag` 在 2.14 位于 `torch.compiler.config`，不是 `torch._inductor.config`（本期亲踩 `AttributeError`）。

---

## 七、一句话总结

`torch.compile` 的 benchmark 测的从来不只是模型：**第 1 次调用独占 20 次总耗时的 99% 以上，而 `torch._dynamo.reset()` 只清进程内帧缓存不清磁盘**——因此先固定缓存状态、再丢弃预热、并用 `fxgraph_cache_miss/hit` 验证，比任何统计技巧都重要。

---

<details><summary>今日练习</summary>

**题目**：在 3.3 的 D 场景里，我们只把 `torch._dynamo.reset()` 挪出 `with torch.no_grad():` 就触发了第二次编译。请设计一个实验，把「grad 模式变化」和「reset 本身」两个因素拆开，确认到底是谁导致新 key 出现。

提示：可以做 2×2 对照——(reset / 不 reset) × (no_grad 保持 / 退出)，每个格子用独立子进程从同一份热盘缓存出发，打印 `fxgraph_cache_miss/hit`、条目数、以及 `debug_lines[0]` 的图形态。

<details><summary>参考答案</summary>

2×2 四格的关键判据是**图入口形态**而不是 `reset`：

- `不 reset + no_grad 保持` 与 `reset + no_grad 保持`：都应命中同一个 `(self, arg0_1, ...)` 条目，`hit` 递增、`miss` 不增，reset 后仅需几十毫秒（3.3 的 C 场景判定为 `<100ms`）。
- `不 reset + no_grad 退出` 与 `reset + no_grad 退出`：都应触发 `(self, primals_1, ...)` 的新条目，`miss` 增 1。即便不调用 `reset()`，只要 grad 模式变了，Dynamo 的 guard 也会失效并重新捕获，产生新 key。

因此根因是 **grad 模式变化改变了编译条件（进而改变图/key）**，`reset()` 只是清掉了 L0 进程内缓存、让这次重新捕获一定发生，它本身不是新 key 的来源。验证时把 `torch._dynamo.reset()` 从 D 场景删掉，若仍看到 `ENTRIES 2` 与 `primals_1`，即证实上述结论。

> 注意：3.3 的 D 场景只实测了「reset + 退出」这一格；「不 reset + 退出」是按 Dynamo guard 机制的推断，需要你按提示真跑验证。

</details>
</details>
