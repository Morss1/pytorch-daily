# PyTorch 每日一课 · 第 073 期

## 三张全局状态清单的逐项对照 —— 11 个扰动 × 3 张表，谁在守哪一道门

- 日期：2026-12-30
- 难度：⭐⭐⭐⭐⭐
- 前置知识：Python 全局状态、`torch.compile` 基本用法（本期独立可读，不依赖前几期）
- 预计阅读时间：20 分钟
- 关联：第 067 期（编译缓存四层漏斗）、第 068 期（FX Graph Cache 配料表）、第 070 期（2×2 对照与 `GlobalStateGuard` 11 字段）、第 071 期（Dynamo 帧缓存 guard 树）、第 072 期（11 字段逐个扰动，L0/L1 两道门）

> **结论先行**：`torch.compile` 链路里根本不存在「一张全局状态表」。本机 torch 2.14.0 全真跑 11 个字段扰动：**L0 帧缓存拦截 11/11，L1 FX Graph Cache 换 key 9/11，图分区去重的 10 元组只变 8/11**。沿这 11 个字段看，三张表是严格嵌套的 $11 \supset 9 \supset 8$；但一旦反向拨动 10 元组独有的 `saved_tensors_hooks`，嵌套关系立刻被打破——`disable_saved_tensors_hooks` 只改 10 元组，L0 与 L1 全都无感。**三张表不是同一份清单的三个副本，而是三道门各自按「自己会影响什么」裁出来的不同切片。**

---

## 1. 这个领域解决什么问题

编译缓存的默认假设是：**同一份 Python 代码 + 同一份输入 → 同一份产物**。但 PyTorch 的全局开关并不是输入参数，它们藏在进程里，随时能改。上一期（072）已经证明：改一个 `allow_tf32`，`GlobalStateGuard` 就报 `GLOBAL_STATE changed`，L0 帧缓存换卡。

但「守卫」这件事其实分散在三个完全不同的位置，各自回答的问题不一样：

| 门 | 机制 | 状态清单 | 回答的问题 | 源码位置（本机 2.14.0） |
|---|---|---|---|---|
| L0 进程内帧缓存 | `GlobalStateGuard` | 11 字段 JSON | 这张配方卡还能不能放行？ | `torch/_C/_dynamo/guards.pyi:13`、`convert_frame.py:333` |
| 图分区去重 | `get_global_state_key()` | 10 元组 | 两次编译里这两个节点是不是同一个可复用分区？ | `graph_region_tracker.py:153-165`、`:241` |
| L1 磁盘 FX Graph Cache | `FxGraphHashDetails` | 30 个属性 → 659 行配料表 | 磁盘上该取哪一份已编译产物？ | `codecache.py:1344`、`:1580-1651`、`:1772` |

为什么要三张而不是一张？因为**三道门的代价与保守度不同**：

- L0 是每次调用前的准入检查，多一个字段只是多一次比较，所以宁可保守：11 个全盯。
- 图分区去重发生在 `GraphRegionTracker._hash_node()`（`graph_region_tracker.py:241`），它把 `get_global_state_key()` 与文件名、行号、指令指针、归一化参数一起 SHA256，用来判断「前面编译过的节点能不能直接复用」。它关心的是**图节点的身份**，不是所有进程开关。
- L1 要决定磁盘 key，key 一旦变就要重新编译 + 重新落盘，代价是秒级；所以它只哈希**确实会改变图或生成码**的字段（`codecache.py:1580-1615` 的注释逐条写明了理由）。

如果只有一张表，要么 L1 因为一个无关开关频繁重编译，要么 L0 漏守某个真正影响正确性的状态。三张表的存在本身，就是「正确性 vs 命中率」分层权衡的结果。

---

## 2. 核心思想：同一批开关，三副不同的眼镜

用中央厨房类比（承接 067 的四层漏斗）：

- **L0 灶台配方卡**戴的是「安全眼镜」：只要 11 项口味牌有一项变了，就把旧卡撤下，重新核对一遍。
- **图分区牌**戴的是「行政区划眼镜」：只认 10 个字段，判断「这块区域是不是还是原来那块区域」。
- **L1 备料库料号**戴的是「成品眼镜」：只把会改变菜谱内容或成品性质的开关哈希进料号；改了不影响成品的开关，料号不变。

三副眼镜的**镜片范围既不重合也不互相包含**。从 11 字段 JSON 和 10 元组的项目名就能看出来：

- 有 8 项是共同关注的（`grad_mode`↔`is_grad_enabled`、`num_threads`↔`get_num_threads` 是同一开关的两种命名，另 6 项同名）；
- 11 字段独有 3 项：`autocast_state`、`torch_function`、`torch_function_all_disabled`；
- 10 元组独有 2 项：`is_inference_mode_enabled`、`saved_tensors_hooks`。

这 3 + 2 就是本期最值得记住的「口径差」。下面全部用真跑把它坐实。

---

## 3. 在 PyTorch 中怎么用：11 个扰动 × 3 张表

本机环境：torch 2.14.0，Apple M5 / arm64，**CPU only（无 CUDA）**。被测函数是固定的 `lambda inp: (inp @ W).relu()`，$W$ 与输入由 `manual_seed(0)` 固定。**每个扰动一个独立进程** + 独立 `TORCHINDUCTOR_CACHE_DIR`，避免进程间状态与缓存污染（方法论纪律 17/29）。

### 3.1 先看清三张表的字段面

```python
"""3.1：三张清单的定义面：字段数、字段名、以及配料表的属性来源。"""
import json
import os
import tempfile

os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="def073_")
import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.graph_region_tracker import get_global_state_key
from torch._inductor.codecache import FxGraphHashDetails

state = json.loads(GlobalStateGuard().__getstate__())
print("DOC", GlobalStateGuard.__doc__)
print("L0_JSON_KEYS", len(state), ",".join(state))
NAMES = ("is_grad_enabled", "is_inference_mode_enabled", "get_num_threads",
         "allow_fp16_reduce", "allow_bf16_reduce", "default_dtype",
         "deterministic_algorithms", "allow_tf32",
         "deterministic_algorithms_warn_only", "saved_tensors_hooks")
key = get_global_state_key()
print("GRT_TUPLE", len(key))
for n, v in zip(NAMES, key):
    print("  ", n, "=", v)

x = torch.randn(4, 4)
d = FxGraphHashDetails(None, (x,), {}, [])
attrs = list(vars(d))
print("FX_ATTRS_COUNT", len(attrs))
print("FX_ATTRS", ",".join(attrs))
print("FX_GLOBAL_ATTRS", "deterministic_algorithms_settings",
      d.deterministic_algorithms_settings, "cpp_runtime_thread_count",
      d.cpp_runtime_thread_count, "cuda_matmul_settings", d.cuda_matmul_settings)
```

```text
DOC Guard on PyTorch global flags such as no_grad
L0_JSON_KEYS 11 allow_bf16_reduce,allow_fp16_reduce,allow_tf32,autocast_state,default_dtype,deterministic_algorithms,deterministic_algorithms_warn_only,grad_mode,num_threads,torch_function,torch_function_all_disabled
GRT_TUPLE 10
   is_grad_enabled = True
   is_inference_mode_enabled = False
   get_num_threads = 4
   allow_fp16_reduce = (True, True)
   allow_bf16_reduce = (True, True)
   default_dtype = torch.float32
   deterministic_algorithms = False
   allow_tf32 = False
   deterministic_algorithms_warn_only = False
   saved_tensors_hooks = True
FX_ATTRS_COUNT 30
FX_ATTRS gm,example_inputs,cache_key_tag,nested_inductor_config_patches,fx_kwargs,user_defined_triton_source,deterministic_algorithms_settings,cpp_runtime_thread_count,provenance_tracking_level,provenance_tracking_to_timeline,default_dtype,cuda_matmul_settings,compile_on_one_rank,torch_version,system_info,inductor_config,inductor_config_comms,pre_grad_custom_pass,post_grad_custom_pre_pass,precompile_enabled,post_grad_custom_post_pass,joint_custom_pre_pass,joint_custom_post_pass,_pre_fusion_custom_pass,_post_fusion_custom_pass,_fuse_ddp_communication_passes,custom_backend_passes,custom_backend_codegen_configs,_custom_partitioner_fn,var_to_hint_override
FX_GLOBAL_ATTRS deterministic_algorithms_settings (False, False, True) cpp_runtime_thread_count 4 cuda_matmul_settings ('none', True, True)
```

三个细节直接来自源码与本机对象：

1. `GlobalStateGuard` 的 docstring 只有一句 `Guard on PyTorch global flags such as no_grad`（`guards.pyi:13`），字符串通过 `__getstate__()` 导出，C++ 侧按字典序排成 11 个键。
2. `get_global_state_key()` 的 10 元组里，`allow_fp16_reduce` / `allow_bf16_reduce` 读出来是 `(True, True)` 二元组，而 11 字段里对应的 `allow_fp16_reduce` / `allow_bf16_reduce` 是 `0/1` 标量——**连取值形态都不一样**，不能简单按名字对齐。
3. `FxGraphHashDetails` 有 30 个属性，其中真正携带全局开关的是 `deterministic_algorithms_settings`、`cpp_runtime_thread_count`、`default_dtype`、`cuda_matmul_settings`，其余大部分是 `inductor_config`（603 行）、`inductor_config_comms`、`torch_version`、`system_info` 这类配置与版本指纹（068 期拆过那份 659 行配料表）。

`reason()` 的字符串是 C++ 生成的，和 11 字段也不是一一对应。在本机 `libtorch_python.dylib` 里能直接查到 9 个带尾空格的静态标签（`grad_mode `、`torch_function `、`deterministic_algorithms `、`deterministic_algorithms_warn_only `、`allow_tf32 `、`allow_fp16_reduce `、`allow_bf16_reduce `、`num_threads `、`default_dtype `），加上动态拼接的 `autocast(<device>)_enabled ` / `)_dtype ` / `autocast_cache_enabled `。**没有 `torch_function_all_disabled ` 这个标签**——这是 3.4 会验证的塌缩现象。

### 3.2 核心矩阵：11 个字段扰动 + 2 个反向扰动

判定标准全部是**真实对象变化**，不靠推测：

- `L0`：`GlobalStateGuard().__getstate__()` 的 11 字段 JSON 有无差异（同时打印 `reason()`）；
- `GRT`：`get_global_state_key()` 的 10 元组有无差异；
- `FX`：`compiled_fx_graph_hash()` 返回的真实 `fx_key` 是否与基线相同；
- `REAL`：659 行配料表排除 ASLR 噪声行后，真实变化的行数（见 3.3）。

```python
"""3.2：11 个字段扰动 + 2 个反向扰动 × 3 张清单矩阵（每格独立进程）。"""
import json
import os
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="mat073_")
ENV = {"PATH": os.environ["PATH"], "HOME": "/Users/morssi", "TMPDIR": "/tmp"}
ENV.pop("TORCH_LOGS", None)

CHILD = r"""
import json, os, sys
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[3]
import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.graph_region_tracker import get_global_state_key
from torch._inductor import codecache

G0 = GlobalStateGuard()
S0 = json.loads(G0.__getstate__())
K0 = get_global_state_key()
NAMES = ("is_grad_enabled", "is_inference_mode_enabled", "get_num_threads",
         "allow_fp16_reduce", "allow_bf16_reduce", "default_dtype",
         "deterministic_algorithms", "allow_tf32",
         "deterministic_algorithms_warn_only", "saved_tensors_hooks")
KEYS, LINES = [], []
_orig = codecache.compiled_fx_graph_hash
def wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); LINES.append(lines); return key, lines
codecache.compiled_fx_graph_hash = wrap

case = sys.argv[1]
if case == "allow_bf16_reduce":
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
elif case == "allow_fp16_reduce":
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
elif case == "allow_tf32":
    torch.backends.cuda.matmul.allow_tf32 = True
elif case == "autocast_state":
    torch.set_autocast_enabled("cpu", True)
    torch.set_autocast_dtype("cpu", torch.bfloat16)
elif case == "default_dtype":
    torch.set_default_dtype(torch.float64)
elif case == "deterministic_algorithms":
    torch.use_deterministic_algorithms(True)
elif case == "deterministic_algorithms_warn_only":
    torch.use_deterministic_algorithms(True, warn_only=True)
elif case == "grad_mode":
    torch.set_grad_enabled(False)
elif case == "num_threads":
    torch.set_num_threads(2)
elif case == "torch_function":
    torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
elif case == "torch_function_all_disabled":
    torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
elif case == "inference_mode":
    CTX = torch.inference_mode(); CTX.__enter__()
elif case == "disable_saved_tensors_hooks":
    CTX = torch.autograd.graph.disable_saved_tensors_hooks("no hooks"); CTX.__enter__()
elif case == "NONE":
    pass
else:
    raise ValueError(case)

S1 = json.loads(GlobalStateGuard().__getstate__())
K1 = get_global_state_key()
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
def fn(inp): return (inp @ W).relu()
torch.compile(fn)(x).sum().item()

l0 = ",".join(k for k in S0 if S0[k] != S1[k])
grt = ",".join(NAMES[i] for i in range(10) if K0[i] != K1[i])
reason = G0.reason().strip()
base_key = sys.argv[2]
base_lines = json.load(open(sys.argv[4])) if base_key != "NONE" else LINES[0]
# 排除 fx_kwargs[get_decomp_fn] 行的 ASLR 地址噪声
real = [i for i in range(len(LINES[0]))
        if "fx_kwargs[get_decomp_fn]" not in LINES[0][i]
        and LINES[0][i] != base_lines[i]]
print("REC", json.dumps({"case": case, "reason": reason, "l0": l0, "grt": grt,
                         "key_same": KEYS[0] == base_key, "nreal": len(real)}))
"""


def run(case, base_key, base_file):
    d = os.path.join(ROOT, case)
    os.makedirs(d, exist_ok=True)
    p = subprocess.run([PY, "-c", CHILD, case, base_key, d, base_file],
                       env=ENV, capture_output=True, text=True, timeout=300)
    if p.returncode:
        print("FAIL", case, p.stderr[-1500:])
        sys.exit(1)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("REC "):
            return json.loads(line[4:])
    print("NO_REC", case, p.stdout[-1000:])
    sys.exit(1)


CODE_LINES = r"""
import json, os, sys
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[1]
import torch
from torch._inductor import codecache
KEYS, LINES = [], []
_orig = codecache.compiled_fx_graph_hash
def wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); LINES.append(lines); return key, lines
codecache.compiled_fx_graph_hash = wrap
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
def fn(inp): return (inp @ W).relu()
torch.compile(fn)(x).sum().item()
print("BASE", json.dumps({"key": KEYS[0], "lines": LINES[0]}))
"""
_d = os.path.join(ROOT, "base_lines")
os.makedirs(_d, exist_ok=True)
p = subprocess.run([PY, "-c", CODE_LINES, _d], env=ENV, capture_output=True, text=True, timeout=300)
if p.returncode:
    print("FAIL base_lines", p.stderr[-1500:]); sys.exit(1)
bj = json.loads([l for l in p.stdout.splitlines() if l.startswith("BASE ")][0][5:])
base_key, base_lines = bj["key"], bj["lines"]
base_file = os.path.join(ROOT, "base.json")
with open(base_file, "w") as f:
    json.dump(base_lines, f)

CASES = [
    "allow_bf16_reduce", "allow_fp16_reduce", "allow_tf32",
    "autocast_state", "default_dtype", "deterministic_algorithms",
    "deterministic_algorithms_warn_only", "grad_mode", "num_threads",
    "torch_function", "torch_function_all_disabled",
    "inference_mode", "disable_saved_tensors_hooks",
]
rows = [{"case": "NONE", "reason": "", "l0": "", "grt": "",
         "key_same": True, "nreal": 0}]
for c in CASES:
    rows.append(run(c, base_key, base_file))

print("CASE                                L0  GRT FX  REAL  L0_DIFF | GRT_DIFF | REASON")
for r in rows:
    c = r["case"]
    l0 = "Y" if r["l0"] else "-"
    grt = "Y" if r["grt"] else "-"
    fx = "Y" if not r["key_same"] else "-"
    print(f"{c:<35} {l0:<3} {grt:<4} {fx:<3} {r['nreal']:<5} {r['l0']} | {r['grt']} | {r['reason']}")

field_rows = [r for r in rows if r["case"] not in ("NONE", "inference_mode", "disable_saved_tensors_hooks")]
print("SUMMARY 11_FIELDS L0=%d GRT=%d FX=%d" %
      (sum(bool(r["l0"]) for r in field_rows),
       sum(bool(r["grt"]) for r in field_rows),
       sum(not r["key_same"] for r in field_rows)))
```

```text
CASE                                L0  GRT FX  REAL  L0_DIFF | GRT_DIFF | REASON
NONE                                -   -    -   0      |  | 
allow_bf16_reduce                   Y   Y    Y   1     allow_bf16_reduce | allow_bf16_reduce | allow_bf16_reduce
allow_fp16_reduce                   Y   Y    Y   1     allow_fp16_reduce | allow_fp16_reduce | allow_fp16_reduce
allow_tf32                          Y   Y    Y   1     allow_tf32 | allow_tf32 | allow_tf32
autocast_state                      Y   -    Y   1     autocast_state |  | autocast(cpu)_enabled
default_dtype                       Y   Y    Y   3     default_dtype | default_dtype | default_dtype
deterministic_algorithms            Y   Y    Y   2     deterministic_algorithms | deterministic_algorithms | deterministic_algorithms
deterministic_algorithms_warn_only  Y   Y    Y   2     deterministic_algorithms,deterministic_algorithms_warn_only | deterministic_algorithms,deterministic_algorithms_warn_only | deterministic_algorithms deterministic_algorithms_warn_only
grad_mode                           Y   Y    Y   2     grad_mode | is_grad_enabled | grad_mode
num_threads                         Y   Y    Y   1     num_threads | get_num_threads | num_threads
torch_function                      Y   -    -   0     torch_function |  | torch_function
torch_function_all_disabled         Y   -    -   0     torch_function,torch_function_all_disabled |  | torch_function
inference_mode                      Y   Y    Y   2     grad_mode | is_grad_enabled,is_inference_mode_enabled | grad_mode
disable_saved_tensors_hooks         -   Y    -   0      | saved_tensors_hooks | 
SUMMARY 11_FIELDS L0=11 GRT=8 FX=9
```

读这张表，把 11 个字段扰动单独拎出来：

| 三张表都变（8 项） | L0 + L1 变，GRT 不变（1 项） | 只有 L0 变（2 项） |
|---|---|---|
| `allow_bf16_reduce`、`allow_fp16_reduce`、`allow_tf32`、`default_dtype`、`deterministic_algorithms`、`deterministic_algorithms_warn_only`、`grad_mode`、`num_threads` | `autocast_state` | `torch_function`、`torch_function_all_disabled` |

以 `SUMMARY 11_FIELDS L0=11 GRT=8 FX=9` 为准：$8 + 1 + 2 = 11$。沿 11 字段轴，三张表严格嵌套：$11 \supset 9 \supset 8$。

再看最后两行「反向扰动」：

- `inference_mode`（`torch.inference_mode()`）：10 元组两格变（`is_grad_enabled`、`is_inference_mode_enabled`），11 字段的 `grad_mode` 也变，所以 `reason()` 只报 `grad_mode`，L1 换出和 `grad_mode` 完全相同的 key。
- `disable_saved_tensors_hooks`：10 元组的 `saved_tensors_hooks` 从 `True` 变 `False`，但 **11 字段 JSON 一字未动、`reason()` 为空、L1 key 不变**。这就是「不嵌套」的实证：图分区去重在一个 L0 与 L1 都不看的维度上更敏感。

另一处值得注意的耦合是 `deterministic_algorithms_warn_only`：调 `use_deterministic_algorithms(True, warn_only=True)` 会同时翻 `deterministic_algorithms` 和 `deterministic_algorithms_warn_only` 两个字段，所以 11 个 JSON 键实际上只有 10 个独立旋钮（072 期已发现）。矩阵里它的 `L0_DIFF` 和 `GRT_DIFF` 都是两段逗号列表，`reason()` 也是两个标签拼接。

### 3.3 659 行配料表：逐行归因，以及第 10 行的假信号

L1 的 `fx_key` 来自 `FxGraphCachePickler.get_key(details)`，而 `debug_lines()` 只是给人看的诊断文本（`codecache.py:930-960`）。两者有一个非常容易踩的坑：**诊断文本里有一行带 ASLR 地址**。

```python
"""3.3：659 行配料表逐行归因，并分离 ASLR 噪声行。"""
import json
import os
import re
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="attr073_")
ENV = {"PATH": os.environ["PATH"], "HOME": "/Users/morssi", "TMPDIR": "/tmp"}

CHILD = r"""
import json, os, sys
os.environ["TORCHINDUCTOR_CACHE_DIR"] = sys.argv[2]
import torch
from torch._inductor import codecache
KEYS, LINES = [], []
_orig = codecache.compiled_fx_graph_hash
def wrap(*a, **k):
    key, lines = _orig(*a, **k); KEYS.append(key); LINES.append(lines); return key, lines
codecache.compiled_fx_graph_hash = wrap
case = sys.argv[1]
if case == "allow_tf32":
    torch.backends.cuda.matmul.allow_tf32 = True
elif case == "torch_function":
    torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
x = torch.randn(8, 8)
def fn(inp): return (inp @ W).relu()
torch.compile(fn)(x).sum().item()
print("OUT", json.dumps({"key": KEYS[0], "lines": LINES[0]}))
"""


def run(case, tag):
    d = os.path.join(ROOT, tag)
    os.makedirs(d, exist_ok=True)
    p = subprocess.run([PY, "-c", CHILD, case, d], env=ENV, capture_output=True, text=True, timeout=300)
    if p.returncode:
        print("FAIL", case, p.stderr[-1500:]); sys.exit(1)
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][0][4:])


b0 = run("NONE", "b0")
b1 = run("NONE", "b1")
tf = run("allow_tf32", "tf")
tfn = run("torch_function", "tfn")

KEY = re.compile(r"^\[([a-z0-9]+)\]\s+([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?):")
print("LINES", len(b0["lines"]))
print("ASLR_LINE 10")
print("HASH_STABLE", KEY.match(b0["lines"][10]).group(1) == KEY.match(b1["lines"][10]).group(1))
print("TEXT_VARY", b0["lines"][10] != b1["lines"][10])
print("KEY_SAME_TWO_NONE", b0["key"] == b1["key"])

for name, d in [("allow_tf32", tf), ("torch_function", tfn)]:
    diff = [i for i in range(len(b0["lines"])) if b0["lines"][i] != d["lines"][i]]
    real = [i for i in diff if "fx_kwargs[get_decomp_fn]" not in b0["lines"][i]]
    attrs = [KEY.match(b0["lines"][i]).group(2) for i in real]
    print("CASE", name, "KEY_SAME", d["key"] == b0["key"],
          "RAW_DIFF", len(diff), "REAL_DIFF", real, "ATTRS", ",".join(attrs) or "-")
    for i in real:
        print("  PRE ", i, b0["lines"][i][:110].strip())
        print("  POST", i, d["lines"][i][:110].strip())
```

```text
LINES 659
ASLR_LINE 10
HASH_STABLE True
TEXT_VARY True
KEY_SAME_TWO_NONE True
CASE allow_tf32 KEY_SAME False RAW_DIFF 2 REAL_DIFF [20] ATTRS cuda_matmul_settings
  PRE  20 [pyawus3dzq5k52f53obyevhjmttghvob2hr5d7g4uml5s7av6wb] cuda_matmul_settings: ('none', True, True)
  POST 20 [advjbafu6vqrt75pa2wjacraohoqku4tdriteskwaj6n4nbpmua] cuda_matmul_settings: ('tf32', True, True)
CASE torch_function KEY_SAME True RAW_DIFF 1 REAL_DIFF [] ATTRS -
```

第 10 行 `fx_kwargs[get_decomp_fn]` 打印的是 `<function select_decomp_table at 0x...>`，每次进程启动地址都变，所以 `TEXT_VARY True`；但它的行首 hash `fdx5cz4ggwvfjsdb2mklcaxh377mbvtrurkqc6zegtwxcdkssoh` 每次都相同（`HASH_STABLE True`），两次完全相同的基线运行 `KEY_SAME_TWO_NONE True`。**原因**：`get_key()` 序列化的是真实函数对象（pickler 的 `dispatch_table` 把它还原成可哈希标识），而 `debug_lines()` 的 `get_str()` 只是 `str(obj)`，把内存地址带进了文本。

所以判定 L1 是否换 key，必须排除第 10 行再看真实差异：

- `allow_tf32`：`RAW_DIFF 2`、`REAL_DIFF [20]`，命中的属性只有 `cuda_matmul_settings`，值从 `('none', True, True)` 变成 `('tf32', True, True)`；
- `torch_function`：`RAW_DIFF 1`、`REAL_DIFF []`，全部是噪声行，`KEY_SAME True`。

矩阵里的 `REAL` 列就是用这条规则算的：`allow_tf32` 改 1 行、`default_dtype` 改 3 行（`example_inputs[0]`、`[1]` 与 `default_dtype`）、`grad_mode` 改 2 行（`gm` 图结构与 `fx_kwargs[is_inference]`）、`deterministic*` 改 2 行（`deterministic_algorithms_settings` 与 `inductor_config[deterministic]`）、`num_threads` 改 1 行（`cpp_runtime_thread_count`）、`torch_function*` 改 0 行。

### 3.4 四处口径差，逐个拆机制

```python
"""3.4：三张清单的字段映射与四处口径差的机制核验（单进程，无编译）。"""
import json
import os
import tempfile

os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="map073_")
import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.graph_region_tracker import get_global_state_key
from torch._inductor.codecache import FxGraphHashDetails

NAMES = ("is_grad_enabled", "is_inference_mode_enabled", "get_num_threads",
         "allow_fp16_reduce", "allow_bf16_reduce", "default_dtype",
         "deterministic_algorithms", "allow_tf32",
         "deterministic_algorithms_warn_only", "saved_tensors_hooks")
# 10 元组中 is_grad_enabled/get_num_threads 与 11 字段的 grad_mode/num_threads 是同一开关的别名
ALIAS = {"is_grad_enabled": "grad_mode", "get_num_threads": "num_threads"}

S = json.loads(GlobalStateGuard().__getstate__())
fields11 = set(S)
names10 = set(NAMES)
mapped10 = {ALIAS.get(n, n) for n in names10}
print("SIZE 11=%d 10=%d" % (len(fields11), len(names10)))
print("TUPLE_ONLY", ",".join(sorted(names10 - {k for k, v in ALIAS.items()} - fields11)))
print("FIELD_ONLY", ",".join(sorted(fields11 - mapped10)))
print("MAPPED", len(mapped10 & fields11))

# 机制 1：allow_tf32 不直接出现在配料表，而是通过 fp32_precision 进入 cuda_matmul_settings
x = torch.randn(4, 4)
def details():
    d = FxGraphHashDetails(None, (x,), {}, [])
    return d.cuda_matmul_settings, d.default_dtype
print("TF32_BASE", details(), "FP32_PREC", torch.backends.cuda.matmul.fp32_precision)
torch.backends.cuda.matmul.allow_tf32 = True
print("TF32_ON ", details(), "FP32_PREC", torch.backends.cuda.matmul.fp32_precision)
torch.backends.cuda.matmul.allow_tf32 = False

# 机制 2：reason() 的标签与 11 字段不是一一对应
g = GlobalStateGuard()
torch._C._set_torch_function_state(torch._C._TorchFunctionState.ALL_DISABLED)
cur = json.loads(GlobalStateGuard().__getstate__())
print("ALL_DISABLED FIELDS", ",".join(k for k in S if S[k] != cur[k]), "REASON", repr(g.reason()))
torch._C._set_torch_function_state(torch._C._TorchFunctionState.ENABLED)

# 机制 3：autocast 在 10 元组里没有位置，但 reason 会动态拼设备名
g = GlobalStateGuard()
k0 = get_global_state_key()
torch.set_autocast_enabled("cpu", True)
torch.set_autocast_dtype("cpu", torch.bfloat16)
print("AUTOCAST GRT_SAME", k0 == get_global_state_key(), "REASON", repr(g.reason()))
torch.set_autocast_enabled("cpu", False)

# 机制 4：10 元组的 saved_tensors_hooks 在 11 字段里没有位置
g = GlobalStateGuard()
s0 = json.loads(GlobalStateGuard().__getstate__())
ctx = torch.autograd.graph.disable_saved_tensors_hooks("no hooks")
ctx.__enter__()
print("HOOKS GRT_SAME", k0 == get_global_state_key(),
      "JSON_SAME", s0 == json.loads(GlobalStateGuard().__getstate__()),
      "REASON", repr(g.reason()))
ctx.__exit__(None, None, None)
```

```text
SIZE 11=11 10=10
TUPLE_ONLY is_inference_mode_enabled,saved_tensors_hooks
FIELD_ONLY autocast_state,torch_function,torch_function_all_disabled
MAPPED 8
TF32_BASE (('none', True, True), torch.float32) FP32_PREC none
TF32_ON  (('tf32', True, True), torch.float32) FP32_PREC tf32
ALL_DISABLED FIELDS torch_function,torch_function_all_disabled REASON 'torch_function '
AUTOCAST GRT_SAME True REASON 'autocast(cpu)_enabled '
HOOKS GRT_SAME False JSON_SAME True REASON ''
```

1. **集合关系**：`MAPPED 8`；`TUPLE_ONLY` 是 `is_inference_mode_enabled, saved_tensors_hooks`，`FIELD_ONLY` 是 `autocast_state, torch_function, torch_function_all_disabled`。两张表都不包含对方，是交叉关系而非子集关系。
2. **`allow_tf32` 为什么能进配料表**：`FxGraphHashDetails` 里根本没有 `allow_tf32` 这个属性（`codecache.py:1611-1615` 读的是 `fp32_precision` 与两个 reduced-precision 布尔）。实测 `allow_tf32 = True` 会把 `fp32_precision` 从 `'none'` 拨到 `'tf32'`，于是 `cuda_matmul_settings` 从 `('none', True, True)` 变成 `('tf32', True, True)`。按字段名去 grep 配料表会漏掉它，必须顺着 setter 的副作用找。
3. **reason 标签塌缩**：`ALL_DISABLED` 让 11 字段里 `torch_function` 与 `torch_function_all_disabled` 两项同时变化，但 `reason()` 只输出 `'torch_function '`——因为二进制里压根没有第二个标签。这也是 072 期「11 字段只有 10 个独立旋钮」之外的另一层「10 个旋钮只对应 9 个静态 reason 标签」。
4. **autocast 与 saved_tensors_hooks 的分道扬镳**：`autocast_state` 在 10 元组里没有位置（`AUTOCAST GRT_SAME True`），但会动态拼出 `autocast(cpu)_enabled ` 并让 L1 的 `gm` 多出 `convert_element_type`（072 期 3.3 已归因）；反过来 `disable_saved_tensors_hooks` 改了 10 元组（`HOOKS GRT_SAME False`），11 字段 JSON 却完全不变（`JSON_SAME True`，`REASON ''`）。

### 3.5 三张表的变化，分别兑现成什么缓存行为

清单差异不是纸面数字，最终要落到「L0 换不换卡、L1 要不要重新编译、磁盘多不多一份产物」。从同一份热盘快照拷贝出发：

```python
"""3.5：三张清单变化与 L0/L1 缓存行为的解耦实测。"""
import os
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="dec073_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)
ENV = {"PATH": os.environ["PATH"], "HOME": "/Users/morssi", "TMPDIR": "/tmp",
       "TORCHINDUCTOR_CACHE_DIR": BASE}

PRELUDE = r"""
import glob, os, torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.graph_region_tracker import get_global_state_key
from torch._dynamo.utils import counters
from torch._dynamo import eval_frame
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def ent(): return eval_frame._get_total_cache_entry_count(_f)
def ic():
    c = counters["inductor"]
    return int(c["fxgraph_cache_hit"]), int(c["fxgraph_cache_miss"])
def nkeys():
    return len({p.split("/")[-2] for p in glob.glob(os.environ["TORCHINDUCTOR_CACHE_DIR"] + "/fxgraph/*/*/*")})
def gf():
    return sum(len(v) for v in torch._dynamo.guard_failures.values())
"""


def run(code):
    p = subprocess.run([PY, "-c", code], env=ENV, capture_output=True, text=True, timeout=300)
    if p.returncode:
        print("FAIL", p.stderr[-2000:]); sys.exit(1)
    return p.stdout.strip()


print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
print("BASE ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
"""))

CASE = os.path.join(ROOT, "case")
shutil.copytree(BASE, CASE)
ENV["TORCHINDUCTOR_CACHE_DIR"] = CASE
print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
snap = GlobalStateGuard(); k0 = get_global_state_key()
torch._C._set_torch_function_state(torch._C._TorchFunctionState.SUBCLASSES_DISABLED)
fn(X)
print("TF       GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
torch._C._set_torch_function_state(torch._C._TorchFunctionState.ENABLED)
ctx = torch.autograd.graph.disable_saved_tensors_hooks("no hooks"); ctx.__enter__()
fn(X)
print("HOOKS    GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
ctx.__exit__(None, None, None)
torch.set_num_threads(2)
fn(X)
print("THREADS  GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
torch.set_num_threads(4)
fn(X)
print("RESTORE  GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
"""))
```

```text
BASE ENTRIES 1 L1 (0, 1) DISK_KEYS 1
TF       GUARD False GF 1 GRT False ENTRIES 2 L1 (2, 0) DISK_KEYS 1
HOOKS    GUARD True GF 1 GRT True ENTRIES 2 L1 (2, 0) DISK_KEYS 1
THREADS  GUARD False GF 3 GRT True ENTRIES 3 L1 (2, 1) DISK_KEYS 2
RESTORE  GUARD True GF 3 GRT False ENTRIES 3 L1 (2, 1) DISK_KEYS 2
```

四行对应四种典型状态：

- `TF`（`torch_function` 扰动）：`GUARD False`、`GF 1`、`ENTRIES 2`，但 `L1 (2, 0)`、`DISK_KEYS 1` —— L0 换了一张配方卡，L1 直接命中同一份磁盘产物。
- `HOOKS`（反向扰动）：`GUARD True`、`GF 1` 不变、`ENTRIES 2` 不变、`L1 (2, 0)` 不变，只有 `GRT True` —— **唯一变化的是图分区节点哈希**，L0 和 L1 完全无感。
- `THREADS`（`num_threads` 4→2）：`GUARD False`、`GF 3`（两张 L0 卡各失败一次）、`ENTRIES 3`、`L1 (2, 1)`、`DISK_KEYS 2` —— 三张表全变，L1 真 miss，落盘第二份产物。
- `RESTORE`（拨回 4）：`GUARD True`、`GF 3` 不再增长、`ENTRIES 3`、`DISK_KEYS 2` —— 命中原来的 L0 卡，不再查 L1，也没有第三份产物。

把 3.2 的矩阵和这张行为表并排读，就得到完整的因果链：**11 字段决定 L0 准入；8 个共同字段 + autocast 决定 L1 产物身份；10 元组在节点级额外盯住 `is_inference_mode_enabled` 与 `saved_tensors_hooks`。**

---

## 4. 围绕该领域展开

把三张清单放回整个编译栈，关联关系如下（已发期数在括号里标出）：

| 已发期 | 关联点 | 本期补上的那一块 |
|---|---|---|
| 067 编译缓存四层漏斗 | L0/L1/L2/L3 分层与短路命中 | L0 与 L1 之间还有一层「图分区去重」的状态口径 |
| 068 FX Graph Cache 配料表 | `fx_key`、659 行 `debug_lines`、静态/动态 guard | 把 659 行逐行归因到属性名，并识别出第 10 行 ASLR 噪声 |
| 070 编译上下文与 cache key | 2×2 对照证明 `reset()` 不换 key | 解释「为什么 `grad_mode`/`num_threads` 会换 key」的字段级来源 |
| 071 Dynamo 帧缓存 guard 树 | `RootGuardManager` 的 4 根叶子含 `GLOBAL_STATE` | 本期拆开 `GLOBAL_STATE` 那片叶子背后的 11 字段与 reason 标签 |
| 072 GlobalStateGuard 11 字段 | 11 扰动 × L0/L1 两道门、659 行配料表归因 | 补上第三张清单（10 元组）与两个反向扰动，证明「不嵌套」 |

**图分区去重（GraphRegionTracker）是什么？** 它是 Dynamo 在 `torch._dynamo.graph_region_tracker.py` 里维护的结构，用于把多次编译中「行为完全等价」的节点归为同一区域，从而复用分区结果。`_hash_node()`（`:241`）把 `get_global_state_key()` 作为哈希原料之一——这解释了为什么 `saved_tensors_hooks` 这种不进入 L1 配料表的开关，仍可能改变图分区的身份。**证据边界**：本期实测了 10 元组的值确实变化，以及 L0/L1 产物不变；「图分区复用结果因此不同」是**从源码用途推断的**，没有在本机直接打印 `GraphRegionTracker` 的命中计数。

**再往外一层**：L2 AOTAutograd Cache 与 L3 Inductor Code Cache 的 key 是否继承这三张清单？从 067 期的 counter 观察（`fx_graph_cache=False` 会让 `autograd_cache_bypass`）可知 L1 与 L2 是漏斗耦合的；但 L2 自身是否还有独立的状态字段，本期未逐字段测，标为**未验证**。这是下一期「11 字段对 L2 的影响」的切口。

**跨硬件迁移**：这三张清单里 `allow_tf32`、`allow_fp16_reduce`、`allow_bf16_reduce`、`cuda_matmul_settings` 都是 CUDA/cuBLAS 语义的进程开关（本机无 CUDA 也能拨布尔，但生成码影响要在 GPU 上才显现）；L0 的 `torch_function` 与 `autocast_state`、L1 的 `cpp_runtime_thread_count`、`default_dtype`、`inductor_config` 则是跨后端通用的编译条件。换到国产加速器或其他后端时，**「三道门各自裁清单」这个架构结论可迁移，具体字段名不可迁移**。

---

## 5. 什么时候该用 / 不该用

**该查这三张表的时候：**

- 写编译缓存诊断工具或自定义 compiler backend，需要回答「这个开关到底会不会让我重新编译」；
- benchmark 出现莫名其妙的冷启动或隐藏重编译（接 069 期），需要区分是 L0 换卡还是 L1 换 key；
- 给 `torch.compile` 包一层状态管理（如推理服务切 `no_grad`、动态切线程数），想提前知道哪些开关会复制产物。

**不该手工摸这三张表的时候：**

- 日常训练与推理：`GlobalStateGuard` 与 `FxGraphHashDetails` 都是内部实现，字段和标签会随版本变，业务代码应通过公开 API 切换状态，让框架自己处理失效；
- 判断「新开关加进 PyTorch 后要不要更新缓存 key」——那是 PyTorch 上游代码评审的职责，不是用户侧配置。

---

## 6. 常见坑

1. **拿 `debug_lines` 的文本 diff 当 key 变化判据**：第 10 行 `fx_kwargs[get_decomp_fn]` 带 ASLR 地址，任何两次进程运行都会报「有差异」，但 `fx_key` 完全相同（3.3 实测 `TEXT_VARY True` / `HASH_STABLE True` / `KEY_SAME_TWO_NONE True`）。要判 key，要么直接看 `compiled_fx_graph_hash()` 的返回值，要么排除该行。
2. **按字段名 grep 配料表**：`allow_tf32` 在配料表里不以原名出现，它经 `fp32_precision` 间接进入 `cuda_matmul_settings`（3.4 实测 `('none', True, True)` → `('tf32', True, True)`）。同理 `grad_mode` 在 L1 里体现为 `gm` 图入口与 `fx_kwargs[is_inference]`。
3. **把 `reason()` 当成 11 字段的逐项清单**：`torch_function_all_disabled` 没有独立标签，塌缩成 `'torch_function '`；`autocast_state` 动态拼出 `'autocast(cpu)_enabled '`；`inference_mode` 只报 `'grad_mode '`；所有标签带尾空格。要看精确字段差异，用 `__getstate__()` 的 JSON 比较，不要用 `reason()` 反推。
4. **同进程连测多个扰动**：11 个字段全是进程级状态，连测会互相污染，`guard_failures` 与 `counters` 也会叠加。正确做法是**每格独立进程 + 独立 `TORCHINDUCTOR_CACHE_DIR`**（且缓存目录必须在 `import torch` 前设好，见 067 期踩坑）。

---

## 7. 一句话总结

`torch.compile` 的全局状态不是一张表，而是三副按「各自会影响什么」裁出来的眼镜：**L0 用 11 字段守准入、L1 用 9 个有效字段定磁盘料号、图分区用 10 元组认节点身份**；沿 11 字段看是 $11 \supset 9 \supset 8$ 的嵌套，而 `saved_tensors_hooks` 这一项反向扰动证明三张表在完整状态空间里其实交叉而非包含。

---

## 8. 今日练习

`torch.autograd.graph.disable_saved_tensors_hooks("no hooks")` 会把 `get_global_state_key()` 的第 10 项从 `True` 拨到 `False`，但不动 `GlobalStateGuard` 的 11 个字段。预测：

1. 在已经热好的缓存上调用一次 `torch.compile`，L0 的 `guard_failures`、`ent()` 和 L1 的 `fxgraph_cache_hit/miss` 分别怎么变？
2. 磁盘 `fxgraph/` 下会不会多出一个 key？
3. 如果把 `torch.set_num_threads(2)` 与这个 hooks 扰动**同时**施加，答案又是什么？

<details>
<summary>今日练习 · 参考答案</summary>

```python
"""今日练习参考答案：hooks 扰动 vs hooks + num_threads 叠加。"""
import os
import shutil
import subprocess
import sys
import tempfile

PY = sys.executable
ROOT = tempfile.mkdtemp(prefix="ex073_")
BASE = os.path.join(ROOT, "base")
os.makedirs(BASE)
ENV = {"PATH": os.environ["PATH"], "HOME": "/Users/morssi", "TMPDIR": "/tmp",
       "TORCHINDUCTOR_CACHE_DIR": BASE}

PRELUDE = r"""
import glob, os, torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch._dynamo.graph_region_tracker import get_global_state_key
from torch._dynamo.utils import counters
from torch._dynamo import eval_frame
torch.manual_seed(0)
W = torch.nn.Parameter(torch.randn(8, 8))
X = torch.randn(8, 8)
def _f(inp): return (inp @ W).relu()
fn = torch.compile(_f)
def ent(): return eval_frame._get_total_cache_entry_count(_f)
def ic():
    c = counters["inductor"]
    return int(c["fxgraph_cache_hit"]), int(c["fxgraph_cache_miss"])
def nkeys():
    return len({p.split("/")[-2] for p in glob.glob(os.environ["TORCHINDUCTOR_CACHE_DIR"] + "/fxgraph/*/*/*")})
def gf():
    return sum(len(v) for v in torch._dynamo.guard_failures.values())
"""


def run(code):
    p = subprocess.run([PY, "-c", code], env=ENV, capture_output=True, text=True, timeout=300)
    if p.returncode:
        print("FAIL", p.stderr[-2000:]); sys.exit(1)
    return p.stdout.strip()


print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
print("BASE ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
"""))

CASE = os.path.join(ROOT, "case")
shutil.copytree(BASE, CASE)
ENV["TORCHINDUCTOR_CACHE_DIR"] = CASE
print(run("import os\n" + PRELUDE + """
fn(X); fn(X)
snap = GlobalStateGuard(); k0 = get_global_state_key()
ctx = torch.autograd.graph.disable_saved_tensors_hooks("no hooks"); ctx.__enter__()
fn(X)
print("HOOKS      GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
torch.set_num_threads(2)
fn(X)
print("HOOKS+THRD GUARD", snap.check(), "GF", gf(), "GRT", k0 != get_global_state_key(),
      "ENTRIES", ent(), "L1", ic(), "DISK_KEYS", nkeys())
"""))
```

```text
BASE ENTRIES 1 L1 (0, 1) DISK_KEYS 1
HOOKS      GUARD True GF 0 GRT True ENTRIES 1 L1 (1, 0) DISK_KEYS 1
HOOKS+THRD GUARD False GF 1 GRT True ENTRIES 2 L1 (1, 1) DISK_KEYS 2
```

`HOOKS` 行给出前两问的答案：`GUARD True`、`GF 0`、`ENTRIES 1`、`L1 (1, 0)` 一次命中、`DISK_KEYS 1` 不新增。也就是说：**10 元组变了（`GRT True`），但对 L0 与 L1 的缓存行为零影响**，它只改变 `GraphRegionTracker._hash_node()` 的哈希原料。

第三问对应 `HOOKS+THRD` 行：`GUARD False`、`GF 1`、`ENTRIES 2`、`L1 (1, 1)` 出现一次 miss、`DISK_KEYS 2`。因为 `num_threads` 同时在 11 字段、10 元组与 `FxGraphHashDetails.cpp_runtime_thread_count` 里，三道门全部触发；叠加的 hooks 扰动并不为它增加额外的 L1 key。

推论：**判断「要不要重新编译」看的是 L1 配料表，不是 10 元组，也不是 `reason()` 的字符串长度。**
</details>
