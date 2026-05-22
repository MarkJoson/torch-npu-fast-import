# torch-npu-fast-import 用户文档

`torch-npu-fast-import` 是一个面向 Ascend NPU 平台的 `torch_npu` 启动加速补丁包。
它把 `import torch` 的端到端时间从 **~5.1 秒** 降到 **~2.8 秒**（autoload 开启），
不改变任何对外 API，对应用代码透明。

本文档面向最终使用者，分为以下几节：

- [一、为什么 `import torch` 会慢](#一为什么-import-torch-会慢)
- [二、补丁的整体思路](#二补丁的整体思路)
- [三、十处具体改动](#三十处具体改动)
- [四、安装与使用](#四安装与使用)
- [五、运行原理（怎么"自动"打补丁的）](#五运行原理怎么自动打补丁的)
- [六、CLI 命令参考](#六cli-命令参考)
- [七、性能数据](#七性能数据)
- [八、局限性与注意事项](#八局限性与注意事项)
- [九、常见问题（FAQ）](#九常见问题faq)
- [十、卸载与回滚](#十卸载与回滚)

---

## 一、为什么 `import torch` 会慢

在 Ascend NPU 镜像上，`import torch` 不是 1 秒完事的：上游 PyTorch 的
**`torch.backends` 自动加载机制**（[RFC #122468][rfc122468]）会在 `import torch`
末尾遍历所有声明了 `torch.backends` entry_point 的 wheel，依次调用其 `_autoload`
回调。`torch_npu` 就是通过这个机制注册进来的。

[rfc122468]: https://github.com/pytorch/pytorch/issues/122468

`torch_npu:_autoload` 实际上等价于 `import torch_npu`，于是这条调用链会顺手把
**很多其实并不需要在启动时存在的重模块**串起来加载：

| 重模块 / 操作                                  | 单独耗时（冷启动） |
|----------------------------------------------|--------------------|
| `torch._dynamo`（连带 FSDP + inductor）       | ~600 ms            |
| `torch._inductor.codegen.common`              | ~300 ms            |
| `torch._inductor.cudagraph_trees`             | ~200 ms            |
| `torch._inductor.pattern_matcher`             | ~200 ms            |
| `torch.distributed.fsdp.sharded_grad_scaler` | ~150 ms            |
| `os.walk("/usr/local/Ascend")`（CANN 版本探测）| ~115 ms            |

把这些都从 import-time 临界路径上挪走，是这套补丁的全部目标。

> **结论先行**：99% 用户的训练 / 推理脚本根本不会走到 `torch._dynamo` /
> `torch._inductor` / `FSDP`，让它们在用户真的引用到时再加载即可——不影响功能，
> 只省启动时间。

---

## 二、补丁的整体思路

补丁分两类：

### 1. 真正的"懒加载"（lazy import）

把 `torch_npu` 模块里若干 **顶层 `import torch._dynamo` / `import torch._inductor`** 的
语句搬到函数体内部，并配合 [PEP 562 模块级 `__getattr__`][pep562] 与
`sys.meta_path` 上的 post-import hook，使得：

- `import torch_npu` 不再触发这些重模块的加载；
- 但只要用户真的 `import torch._dynamo`（直接或间接），相关的 patch 仍会自动应用。

[pep562]: https://peps.python.org/pep-0562/

### 2. 一次性的成本缓存

`get_cann_version()` 原本要 `os.walk` 整个 `/usr/local/Ascend`（约 8.9 GB、
55,000 个文件），每次启动都跑一次。补丁改为：

- 计算 `/usr/local/Ascend` 一级目录（深度 1）的 `(entries, mtime_ns)` 指纹；
- 把指纹和扫描结果缓存到 `~/.cache/torch_npu/cann_version.json`；
- 下次启动指纹未变就直接复用，不再 `os.walk`。

CANN 升级或重装会改变指纹，缓存自动失效，行为一致。

---

## 三、十处具体改动

| # | 文件                                            | 优化                                                                                                       | 砍掉的 import-time 代价                                       |
|---|-------------------------------------------------|------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------|
| 1 | `torch_npu/utils/collect_env.py`                | 给 `get_cann_version` 加 `~/.cache/torch_npu/cann_version.json` 指纹缓存                                   | ~115 ms 的 `os.walk` over `/usr/local/Ascend`                  |
| 2 | `torch_npu/__init__.py`                         | `from torch.distributed.fsdp import sharded_grad_scaler` 与 `_apply_fsdp_patch` 改成函数内部 lazy import   | `torch.distributed.fsdp` 链                                    |
| 3 | `torch_npu/dynamo/__init__.py`                  | backend 注册改成 `sys.meta_path` 在 `torch._dynamo` 首次加载时触发                                          | `torch._dynamo`（~600 ms，连带 FSDP + inductor）              |
| 4 | `torch_npu/dynamo/trace_rule.py`                | trace_rule patch 移到 `_patch_npu_trace_rules()` 内部，dynamo 加载时才执行                                  | `torch._dynamo.trace_rules`                                    |
| 5 | `torch_npu/utils/_dynamo.py`                    | dynamo variable 子类改成 factory 构造，meta_path 钩子触发                                                   | `torch._dynamo.variables.{torch,ctx_manager,...}`              |
| 6 | `torch_npu/utils/_dynamo_device.py`             | `NpuInterface` 改成 lazy factory + 模块级 `__getattr__` 兼容老用法                                         | `torch._dynamo.device_interface`                               |
| 7 | `torch_npu/utils/_inductor.py`                  | `NPUDeviceOpOverrides` 改成 lazy factory + 模块级 `__getattr__`，`_apply_decomp_and_rng_patches` 移到函数内 | `torch._inductor.codegen.common` + `torch._decomp.decompositions` |
| 8 | `torch_npu/utils/_graph_tree.py`                | `cudagraphify` patch 改成 meta_path 钩子，`TYPE_CHECKING` 守卫类型引用                                      | `torch._inductor.cudagraph_trees` + `torch._inductor.compile_fx` |
| 9 | `torch_npu/npu/deterministic.py`                | 内联 4 行 `forbid_in_graph` 等价物，去掉 `from torch._dynamo.decorators import forbid_in_graph`           | `torch._dynamo.decorators`                                     |
| 10 | `torch_npu/npu/npugraph_ex/__init__.py`        | pattern_matcher 引用挪到 `TYPE_CHECKING`；`_resolve_fwd_only` 调用时再解析；`from . import scope` 加 try/except  | `torch._inductor.pattern_matcher`                              |

**全部延迟动作仍然会执行**——只在用户真的 `import torch._dynamo` /
`import torch._inductor` / `import torch.distributed.fsdp` 时通过
`sys.meta_path` post-import hook 自动注入 patch。

**对外 API 完全保留**：
- `from torch_npu.utils._inductor import NPUDeviceOpOverrides` ✅
- `from torch_npu.utils._dynamo_device import NpuInterface` ✅

通过模块级 `__getattr__` 提供，按需构造类对象。

---

## 四、安装与使用

### 1. 安装

```bash
pip install torch_npu_fast_import-0.4.0-py3-none-any.whl
```

支持的 `torch_npu` 版本：

| `torch_npu` 版本 | 支持情况 |
|------------------|----------|
| 2.8.0 / 2.8.0.post4 | 支持（v0.3.0 起） |
| 2.9.0.post2 | 支持（v0.4.0 起） |
| 2.10.0 | 支持（v0.4.0 起） |
| 其他点版本 | sha256 不匹配会被跳过，可用 `--force` 强制（自担风险） |

> **未支持 v2.9.0 GA**：仅做了点版本 `v2.9.0.post2`。如有 v2.9.0 GA 需求请提 issue。

不需要重启 shell。

### 2. 第一次 `import torch`（自动 patch）

```bash
python -c "import torch"
```

第一次运行时，补丁会自动把 10 个 `torch_npu` 文件改成补丁版本（同时备份原文件
为 `xxx.torch_npu_fast_import.bak`）。

> **第一次的 `import torch` 是否提速取决于 entry_point 调用顺序。**
> 在我们测试的 `pip` 安装顺序下，本插件排在 `torch_npu:_autoload` 前面，
> 所以**连第一次** `import torch` 都已是 ~2.8 秒；最坏情况下第一次仍为
> ~5 秒，**第二次起永远是 ~2.8 秒**。

### 3. 验证已生效

```bash
torch-npu-fast-import status
```

期望输出（节选）：
```
torch_npu root: /usr/local/lib/python3.11/site-packages/torch_npu
file                         state    variant                    backup
__init__.py                  patched  v2.8.0.post4 (wheel)       yes
dynamo/__init__.py           patched  v2.8/v2.9.0.post2/v2.10.0  yes
...
```

`state` 列含义：
- `patched` — 已经是补丁版本
- `baseline` — 仍是 wheel 原版（已识别版本，可继续 apply）
- `unknown` — sha256 不匹配任何已知基线（可能你装的是别的 `torch_npu` 点版本）
- `missing` — 该文件不存在

`variant` 列显示匹配到的具体版本标签（如 `v2.8.0.post4 (wheel)` / `v2.9.0.post2` / `v2.10.0`），
以及对部分跨版本字节一致的文件标记为 `v2.8/v2.9/v2.10`。

### 4. 看效果

```bash
python -c "import time; t = time.perf_counter(); import torch; print(f'{(time.perf_counter()-t)*1000:.0f} ms')"
```

补丁前 ~5100 ms，补丁后 ~2800 ms。

### 5. 调试模式

观察补丁实际执行情况：

```bash
TORCH_NPU_FAST_IMPORT_VERBOSE=1 python -c "import torch"
```

会向 stderr 打印每个文件的 patch 结果。

临时禁用：

```bash
TORCH_NPU_FAST_IMPORT_DISABLE=1 python -c "import torch"
```

---

## 五、运行原理（怎么"自动"打补丁的）

### entry_point 触发链

```
python -c "import torch"
    │
    ├── ... (torch 模块本体加载)
    │
    └── torch._import_device_backends()      [torch/__init__.py 末尾]
         │
         ├── enumerate entry_points(group="torch.backends")
         │   ├─ EntryPoint("torch_npu_fast_import", "torch_npu_fast_import._torch_plugin:autoload")
         │   └─ EntryPoint("torch_npu",            "torch_npu:_autoload")
         │
         └── 顺序调用每个 entry_point
              │
              ├─►  我们的 autoload() 被调
              │       │
              │       ├── 找到 torch_npu 安装路径
              │       ├── 对 10 个目标文件做 sha256 检查
              │       ├── baseline 文件 → 写 .bak + 原子替换为 patched payload
              │       └── 已 patched / unknown → 跳过
              │
              └─►  torch_npu:_autoload() 被调
                      │
                      └── import torch_npu  （此时若已 patched，就走快路径）
```

> 这套机制和 `torch_npu` 自己挂上 PyTorch 的方式**完全相同**，没有用 `.pth`、
> 没有 `usercustomize`，不会拖慢任何**不**用 torch 的 Python 进程。

### sha256 双校验

补丁对每个文件维护一组 **PatchVariant**——每个 variant 描述一种已知的 `torch_npu`
点版本：

- **baseline_sha256**：该 variant 对应的"未补丁"文件 sha；
- **payload_name**：该 variant 应该使用的补丁 payload 文件；
- **patched_sha256**：补丁版本应有的 sha；写完之后会重新计算并核对。

apply 流程对每个文件：

1. 算出磁盘文件的 sha256；
2. 在该文件的 variant 列表里查找：
   - 命中某个 variant 的 `patched_sha256` → 已经打过补丁，跳过；
   - 命中某个 variant 的 `baseline_sha256` → 用对应 payload 覆盖；
   - 都不命中 → 标记为 `unknown`，**默认拒绝改动**——避免误改第三方 fork。

`apply --force` 可以对 `unknown` 强制覆盖（兜底用第一个 variant 的 payload）。
不同 `torch_npu` 点版本之间字节一致的文件（如 `dynamo/__init__.py`、
`utils/_dynamo_device.py` 等共 5 个）共用一个 variant。

### 原子写入与备份

```
原文件 a.py                              ─┐
                                          ├─→ shutil.copy2 →  a.py.torch_npu_fast_import.bak
                                          │
patched payload (来自 wheel 内 payloads)  │
    │                                     │
    ▼                                     │
write a.py.tmp.torch_npu_fast_import      │
    │                                     │
    ▼                                     │
os.replace(a.py.tmp..., a.py)             │
                                          │
若写完 sha 不对 → shutil.copy2(bak, a.py) ─┘  (回滚)
```

### 失败兜底

`autoload()` 顶层有 `try/except` 兜底——**任何失败都会被静默吞掉**，绝不让
`import torch` 因为补丁出错而崩溃。在 `TORCH_NPU_FAST_IMPORT_VERBOSE=1` 下能看到
详细错误。

---

## 六、CLI 命令参考

`pip install` 后会注册一个 `torch-npu-fast-import` 命令。

### `status`

显示当前 10 个文件的 patched/baseline/unknown 状态以及 `.bak` 是否存在。

```bash
torch-npu-fast-import status
```

### `apply [--dry-run] [--force]`

手动触发补丁（一般情况不需要，第一次 `import torch` 会自动跑）。

- `--dry-run`：只打印计划，不改文件。
- `--force`：连 sha 不识别的文件也强制覆盖（**慎用**，仅当你确定是兼容版本时）。

```bash
torch-npu-fast-import apply
torch-npu-fast-import apply --dry-run
torch-npu-fast-import apply --force
```

### `revert [--keep-backups]`

从 `.torch_npu_fast_import.bak` 恢复原文件，并删除 `.bak`。

- `--keep-backups`：保留 `.bak` 文件不删（用于反复测试）。

```bash
torch-npu-fast-import revert
```

### `verify-payloads`

自检 wheel 内打包的 payload 字节是否与 registry 里登记的 sha 一致（debug 用，
正常使用不需要）。

```bash
torch-npu-fast-import verify-payloads
```

---

## 七、性能数据

测试环境：Ascend NPU 镜像，Python 3.11，`torch==2.8.0`，`torch_npu==2.8.0.post4.dev20260309`。

### 内核：`time.perf_counter` 测 import torch

| 模式                                | Before | After  | 提升   |
|-------------------------------------|--------|--------|--------|
| autoload **on** （默认）            | ~5.1 s | ~2.8 s | -45%   |
| autoload **off** （`TORCH_DEVICE_BACKEND_AUTOLOAD=0`） | ~1.3 s | ~1.3 s | 持平   |

`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 能让 `torch_npu` 完全不被加载，本补丁也就
没有作用空间了——**这一栏的"持平"恰好证明所有提升都来自延迟掉的那部分**。

### 外部计时：`time python -c 'import torch'`

`time` 命令会把 atexit 阶段的 `_npu_shutdown_synchronize`（~1.1 s 的 NPU 同步）
一起算进去。本补丁**没有**改动 atexit 路径，因此用 `time` 测得的差值会被这
1.1 s 平摊掉，看起来不如 `time.perf_counter` 漂亮。请用 `time.perf_counter`
做基线对比。

```bash
# 推荐这样测：
python -c "import time; t = time.perf_counter(); import torch; print(f'{(time.perf_counter()-t)*1000:.0f} ms')"
```

---

## 八、局限性与注意事项

### 8.1 版本兼容

**严格匹配 sha256**：补丁只接受 registry 里登记的 baseline 版本。当前覆盖：

| `torch_npu` 版本    | 状态                                                      |
|---------------------|-----------------------------------------------------------|
| v2.8.0（git-tag）    | 全 10 个文件支持                                          |
| v2.8.0.post4（wheel）| 全 10 个文件支持（与 git-tag v2.8.0 在 9 个文件上字节一致）|
| v2.9.0.post2         | 全 10 个文件支持（v0.4.0 起）                             |
| v2.10.0              | 全 10 个文件支持（v0.4.0 起）                             |
| 其他点版本（如 v2.8.0.post6 / v2.9.0 GA） | sha 不匹配会被 `status` 标记为 `unknown`，默认跳过        |

跨版本对照（payload 复用情况）：

- 5 个文件在 v2.8 / v2.9.0.post2 / v2.10.0 之间字节一致——共用单个 payload；
- `npu/npugraph_ex/__init__.py` 在 v2.9.0.post2 与 v2.10.0 之间字节一致——共用一个 payload；
- `__init__.py` / `dynamo/trace_rule.py` / `utils/_dynamo.py` / `utils/_inductor.py` 每个版本一份 payload。

如果你的 `torch_npu` 是其他点版本，sha 不匹配就会被跳过：`status` 会显示 `unknown`。
这时有两条路：

1. **保守做法**：不打补丁。
2. **激进做法**：手工 diff 你的 `torch_npu` 与最近的支持版本，确认目标行没大改后用
   `torch-npu-fast-import apply --force`——但要承担如果上游加了新逻辑、被我们
   的 payload 覆盖掉的风险。强烈建议先 `--dry-run --force` 看看。

### 8.2 卸载不会自动回滚

`pip uninstall` **不会执行任何代码**——这是 PEP 427 wheel 规范，不是 bug。
所以**卸载顺序很重要**：

```bash
# ✓ 推荐
torch-npu-fast-import revert      # 先把 torch_npu 文件改回去
pip uninstall torch_npu_fast_import

# ✗ 不推荐（torch_npu 文件保持补丁状态，找不到 CLI 来 revert）
pip uninstall torch_npu_fast_import
```

如果忘记了，`.torch_npu_fast_import.bak` 文件还在，可以手工恢复（见 [§十](#十卸载与回滚)）。

### 8.3 第一次 import 不一定加速

`torch.backends` entry_point 的调用顺序由 `importlib.metadata.entry_points()`
返回的迭代顺序决定，而**该顺序在 PEP 标准中并未规定**。两种情况：

- 我们的 entry_point 排在 `torch_npu` **前面**（实测中常见）：第一次
  `import torch` 就已经 ~2.8 s——`torch_npu` 还没装载，磁盘文件先被改完，再
  装载就走 patched 版本。
- 我们排在 `torch_npu` **后面**：第一次 `import torch` 仍然是 ~5.1 s，因为
  此时 `torch_npu` 已经加载完了；但补丁仍会写入磁盘，**第二次起永远是 ~2.8 s**。

在生产环境里第一次启动慢通常无所谓，因为持续运行的服务只启动一次。

### 8.4 `torch_npu` 已加载时再装本补丁

如果你**先 `import torch`、再在同一 Python 进程内**装本补丁——补丁仍会写
磁盘文件，但**当前进程**里 `torch_npu` 已经在内存里，得**重启 Python** 才
生效。

### 8.5 多用户共享 site-packages

补丁会向 `torch_npu` 安装目录写文件。共享 site-packages 时（比如 `/usr/local`），
**第一个跑 `import torch` 的进程会得到加速 + 触发对所有用户的修改**。这
通常是想要的行为，但需要写权限。无写权限时补丁会静默跳过（`status` 看到
还是 `baseline`）。

### 8.6 不影响 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`

如果用户设了 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，torch 不会调用任何
`torch.backends` entry_point——本补丁的 `_torch_plugin.autoload` 也不会被调，
`torch_npu` 也不会被加载。这是用户主动选择的配置，本补丁不干预。

### 8.7 不影响 `torch_npu` 的功能

延迟加载是**纯重排**：所有 patch 仍然在第一次用到 `torch._dynamo` /
`torch._inductor` / `FSDP` 时按原顺序应用。如果你做的事情在补丁前能跑，补丁后
也一定能跑（如有反例请提 issue）。

### 8.8 `__pycache__` 处理

补丁会原地替换 `.py` 文件，但不主动删 `__pycache__/*.pyc`。Python 启动时会
按 `mtime` 自动判定 `.pyc` 失效并重编译——所以**不需要你手动删**。如果出现
异常行为想强制清理：`find /path/to/torch_npu -name __pycache__ -exec rm -rf {} +`。

---

## 九、常见问题（FAQ）

### Q1：装完后 `import torch` 还是没变快？

依次排查：

1. `torch-npu-fast-import status` 看 10 个文件的 state 是否都是 `patched`。
   - 全是 `baseline` → 第一次 `import torch` 没触发 entry_point。检查
     `python -c "from importlib.metadata import entry_points; print(list(entry_points(group='torch.backends')))"`，
     看有没有 `torch_npu_fast_import` 这一项。
   - 全是 `unknown` → 你的 `torch_npu` 版本不在我们的 baseline 列表里。
   - 部分 `patched` 部分别的 → `torch-npu-fast-import apply` 强制补一次。
2. 用 `time.perf_counter` 测，**不要用 `time` 命令**——后者把 atexit 的 1.1 s 也算进去，
   提升被吃掉了。
3. 第二次 `python -c 'import torch'` 是不是 ~2.8 s？如果是，那就是第一次顺序问题，正常。

### Q2：`status` 显示 `unknown`，能强制打补丁吗？

可以：`torch-npu-fast-import apply --force`。

但请先看 `git log` 或者用 `diff` 比较你的 `torch_npu` 和最接近的支持版本（v2.8.0 / v2.9.0.post2 / v2.10.0）的差异：
如果你的版本在我们改的那 10 个文件里有上游新加的逻辑，强制覆盖会把那些新逻辑丢失。
强烈建议先 dry-run：`torch-npu-fast-import apply --dry-run --force`。

### Q3：能不能不写磁盘文件，只在内存里 patch？

我们之前做过这个版本（v0.2.0，靠 `.pth` + `sys.meta_path` 拦截器）。结论是：

- 优点：`torch_npu` 磁盘原文件完全没动，`pip uninstall` 自动还原。
- 缺点：**每次 Python 启动都要跑拦截器**——即使你这次根本不用 torch。
  对纯脚本和命令行工具是无谓的开销。

权衡之后选了 entry_point 版（v0.3.0 起）：只在 `import torch` 时跑一次写盘，
之后每次都从已 patched 的磁盘文件加载，**零运行时开销**。如果你确实有理由
保持 `torch_npu` 文件原样，把 `TORCH_NPU_FAST_IMPORT_DISABLE=1` 写进环境
就好——什么都不会发生。

### Q4：能不能让 `pip uninstall` 自动 revert？

没有官方机制：`pip` 不允许 wheel 注册卸载钩子。我们考虑过几种 hack（比如让
`torch_npu/__init__.py` 自己探测我们是否还在），但都很脆弱，最终决定靠
README 提示用户先 `revert` 再 `uninstall`。如果忘了，`.bak` 文件还在原位，
手工 `mv` 回去就行（见 [§十](#十卸载与回滚)）。

### Q5：`torch-npu-fast-import` 命令找不到了？

要么 `pip install` 没成功，要么 `pip uninstall` 删掉了它。重新装一次：

```bash
pip install torch_npu_fast_import-0.4.0-py3-none-any.whl
```

或者你在 venv 里装的、shell 没激活那个 venv。

### Q6：和 ` torch.compile` / `torch.dynamo` 兼容吗？

完全兼容。第一次调用 `torch.compile()` 会触发 `import torch._dynamo`，我们的
post-import hook 就会在那时把 `torch_npu` 这边的 dynamo 注册逻辑跑起来——和不打
补丁的行为完全一致，只是把 register 的时机从 `import torch_npu` 推迟到了
`import torch._dynamo`。

### Q7：和 `torch.distributed` / `FSDP` 兼容吗？

兼容。逻辑同上：`from torch.distributed.fsdp import sharded_grad_scaler` 这条
导入语句被推迟到 `_apply_sharded_grad_scaler_patch()` 函数体内（这个函数本身
也是在用户**真的**用到 FSDP 时才被调用）。如果你的训练脚本根本不用 FSDP，
那就完全省下加载 FSDP 的时间。

### Q8：可以和容器一起 ship 吗？

可以，而且推荐这种方式：`Dockerfile` 里装 `torch_npu` 之后再装本 wheel，
然后**故意跑一次 `python -c "import torch"`** 让补丁落盘。这样镜像里就是
patched 版本，容器启动时 `import torch` 直接快。

```dockerfile
RUN pip install torch_npu==2.10.0    # 或 2.9.0.post2 / 2.8.0.post4
RUN pip install torch_npu_fast_import-0.4.0-py3-none-any.whl
RUN python -c "import torch"   # 触发 patch；镜像里持久化 patched 版本
```

---

## 十、卸载与回滚

### 10.1 标准卸载流程

```bash
torch-npu-fast-import revert         # ← 把 torch_npu 还原回 baseline
pip uninstall torch_npu_fast_import  # ← 卸载 wheel 本身
```

`revert` 会读取每个 `.torch_npu_fast_import.bak`、覆盖回原位置、然后删除
`.bak` 文件。完成之后 `torch_npu` 安装目录下不留任何本工具的痕迹。

### 10.2 已经 `pip uninstall` 但忘了 revert

`.bak` 文件还在 `torch_npu` 安装目录下，手工还原即可：

```bash
SITE=/usr/local/lib/python3.11/site-packages   # 改成你的实际路径
cd "$SITE/torch_npu"
find . -name '*.torch_npu_fast_import.bak' | while read bak; do
  mv -f "$bak" "${bak%.torch_npu_fast_import.bak}"
done
```

完成后再 `python -c "import torch"`，import 时间应该回到 ~5.1 s。

### 10.3 部分文件被人手工改过、不能从 `.bak` 直接恢复

小概率情况：你或同事在 `.bak` 还在的时候手工改了 `torch_npu` 某个文件，
现在想保留这个手工改动 + 同时去掉本工具的影响。处理方式：

1. 先 `torch-npu-fast-import status` 看哪些文件还是 `patched`。
2. 对这些文件，把 `.bak` 里的版本拿出来作为参考；
3. 手工合并你的改动到 `.bak` 版本，写回原位置；
4. 删除 `.bak`。

或者直接 `pip install --force-reinstall torch_npu==<原版本>`，让 pip 把整个
`torch_npu` 重新装一遍，所有文件回到 wheel 出厂状态。

---

## 附：快速速查表

```bash
# 安装
pip install torch_npu_fast_import-0.4.0-py3-none-any.whl

# 看状态
torch-npu-fast-import status

# 手动触发（一般不需要，第一次 import torch 会自动跑）
torch-npu-fast-import apply
torch-npu-fast-import apply --dry-run
torch-npu-fast-import apply --force

# 调试
TORCH_NPU_FAST_IMPORT_VERBOSE=1 python -c "import torch"
TORCH_NPU_FAST_IMPORT_DISABLE=1 python -c "import torch"

# 卸载
torch-npu-fast-import revert
pip uninstall torch_npu_fast_import
```

性能验证：

```bash
python -c "import time; t = time.perf_counter(); import torch; print(f'{(time.perf_counter()-t)*1000:.0f} ms')"
# 预期：补丁前 ~5100 ms；补丁后 ~2800 ms
```
