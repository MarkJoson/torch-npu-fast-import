# torch-npu-fast-import × torch_npu 2.9 / 2.10 兼容性报告

> 取样：v2.8.0.post4.dev20260309（开发机已装），v2.9.0、v2.9.0.post2、v2.10.0
> （均来自 mirrors.tools.huawei.com / PyPI 上的官方 manylinux2_28 wheel；与
> gitcode.com/Ascend/pytorch/releases 上挂的二进制是同一份）。
> 调查日期：2026-05-22。

## 结论先行

**v2.9.0.post2 与 v2.10.0 上的发布 wheel 与 v2.8.0.post4 是同一架构** ——
顶层 `torch_npu/__init__.py` 仍然是 320 行左右的单体文件，没有 `_init/` 子包；
`torch_npu/utils/_inductor.py`、`torch_npu/utils/_dynamo_device.py`、
`torch_npu/dynamo/__init__.py` 等都还有 v2.8 那批"顶层 `from torch._dynamo …`
/ `from torch._inductor …`"的拖慢导入。**v2.8 的补丁思路完全适用 v2.9 / v2.10**，
不需要新 hot-spot 的发明，只需要重新生成 payload 字节、扩 baseline sha256 列表。

> 之前从 gitee/master tree 看到的 `_init/{core,patches,registry}/` 子包结构是
> **下一代源码主线**，目前还没进入任何 PyPI 发布。本报告只覆盖发布出来的
> wheel；如果未来某次发布把 `_init/` reorg 推进出来，需要重新分析。

## 三、十个目标文件的 sha256 矩阵

短 sha256（前 12 字符），来自实际从 PyPI 下载并解压的 wheel：

| 文件                                  | v2.8.0.post4 | v2.9.0       | v2.9.0.post2 | v2.10.0      | 复用情况 |
|---------------------------------------|--------------|--------------|--------------|--------------|----------|
| `__init__.py`                         | d998daa95107 | 967690b75576 | 27f372506192 | 45ae8925ced1 | 4 个独立 baseline |
| `dynamo/__init__.py`                  | 736086688299 | 33526d5ffcb5 | 736086688299 | 736086688299 | 3/4 共享 v2.8 字节 |
| `dynamo/trace_rule.py`                | 9b202964b77a | 52e6b9ecc1c4 | 00f6b0aa9170 | 402252d176b2 | 4 个独立 |
| `npu/deterministic.py`                | b37842cb3643 | b37842cb3643 | b37842cb3643 | b37842cb3643 | 全部相同 |
| `npu/npugraph_ex/__init__.py`         | 8aac81d76050 | f112aac10409 | 7b10b6766c29 | 7b10b6766c29 | v9.0.post2 与 v10 共享 |
| `utils/_dynamo.py`                    | e16939cf175e | d5bdb53522e5 | b53f4f305b91 | f75727ca5f97 | 4 个独立 |
| `utils/_dynamo_device.py`             | 50db3d6c1c9e | 50db3d6c1c9e | 50db3d6c1c9e | 50db3d6c1c9e | 全部相同 |
| `utils/_graph_tree.py`                | 8ddd35839e40 | 681555c2c41e | 8ddd35839e40 | 8ddd35839e40 | 3/4 共享 v2.8 字节 |
| `utils/_inductor.py`                  | 1fc84e79bc1c | 0df1fd293b2d | 3bb85975144c | 6778ac4877ce | 4 个独立 |
| `utils/collect_env.py`                | 0bca464028c6 | 0bca464028c6 | 0bca464028c6 | 0bca464028c6 | 全部相同 |

**三类文件**：

1. **3 个完全字节一致**（适用 4 个版本，零成本支持）：
   `npu/deterministic.py`, `utils/_dynamo_device.py`, `utils/collect_env.py`
2. **2 个 v2.9.0.post2 / v2.10.0 与 v2.8 字节一致**（v2.9.0 这个特殊点版本除外，
   不打算支持 v2.9.0 GA）：`dynamo/__init__.py`, `utils/_graph_tree.py`
3. **5 个需要按版本生成新 payload**：`__init__.py`, `dynamo/trace_rule.py`,
   `npu/npugraph_ex/__init__.py`, `utils/_dynamo.py`, `utils/_inductor.py`

## 四、按优化点的兼容性决策

| # | 优化点 | v2.8 | v2.9.0.post2 | v2.10.0 | 备注 |
|---|--------|------|--------------|---------|------|
| 1 | `collect_env.cann_version` 加缓存 | ✅ | ✅ 字节相同，payload 复用 | ✅ 字节相同，payload 复用 | `os.walk("/usr/local/Ascend")` 仍未被上游修复 |
| 2 | `__init__.py` FSDP / `_apply_fsdp_patch` lazy | ✅ | ⚠ 需新 payload | ⚠ 需新 payload | 仍有顶层 `from torch.distributed.fsdp import sharded_grad_scaler` |
| 3 | `dynamo/__init__.py` 注册 lazy | ✅ | ✅ 字节相同，payload 复用 | ✅ 字节相同，payload 复用 | 顶层 `from torch._dynamo import register_backend` 仍在 |
| 4 | `dynamo/trace_rule.py` rule lazy | ✅ | ⚠ 需新 payload | ⚠ 需新 payload | 顶层 dynamo import 结构仍在 |
| 5 | `utils/_dynamo.py` variable subclass factory | ✅ | ⚠ 需新 payload | ⚠ 需新 payload | 上游加了一些新 variable，需重新比对 |
| 6 | `utils/_dynamo_device.py` `NpuInterface` lazy | ✅ | ✅ 字节相同，payload 复用 | ✅ 字节相同，payload 复用 | 已 frozen |
| 7 | `utils/_inductor.py` `NPUDeviceOpOverrides` lazy + decomp lazy | ✅ | ⚠ 需新 payload | ⚠ 需新 payload | v2.10 多了一个 `patch_rng_prims_device()` 扩展 |
| 8 | `utils/_graph_tree.py` cudagraphify lazy | ✅ | ✅ 字节相同，payload 复用 | ✅ 字节相同，payload 复用 | 已 frozen |
| 9 | `npu/deterministic.py` 内联 forbid_in_graph | ✅ | ✅ 字节相同，payload 复用 | ✅ 字节相同，payload 复用 | 已 frozen |
| 10 | `npu/npugraph_ex/__init__.py` pattern_matcher lazy | ✅ | ⚠ 需新 payload | ⚠ 需新 payload (字节同 v2.9.0.post2) | scope import 兜底逻辑仍要保留 |

## 五、新增 hot spot？

按 grep 排查 v2.10.0 对 `torch._dynamo` / `torch._inductor` / `torch.distributed` 的
顶层 import：未发现 v2.8 没有覆盖的新 import。

具体说：
- `torch_npu/utils/_afd_ops.py`（v2.10 新增模块）：导入了 `torch_npu._C` 但**没有**
  顶层 `import torch._dynamo` / `torch._inductor`，不在临界路径上。
- `torch_npu/utils/hif8_tensor.py`（v2.10 新增 `HiFloat8Tensor`）：纯 tensor subclass，
  无重型 import。
- `torch_npu/utils/patch_getenv.py`（v2.10 新增）：只 wrap `os.getenv`，亦无重型 import。

**结论**：v2.10 新加的模块都不需要新增优化目标，沿用现有 10 个补丁就够了。

## 六、变更摘要：从 v2.8 → v2.10

`__init__.py` 在 v2.10 上比 v2.8 多了什么、少了什么（这些必须保留进 v2.10
payload，否则会丢上游修复）：

| 行 | v2.8 → v2.10 | 含义 |
|----|--------------|------|
| 16 | **删** `os.environ["TORCH_WARM_POOL"] = "0"` | 上游不再禁用 warm pool |
| 74 | **加** `npu_patch_meta` 进 `from torch_npu.utils import …` 列表 | 新 API |
| 93 | **挪位置** `from torch_npu.dynamo import _patch_npu_trace_rules`（往前提了几行） | 重排 |
| 187 | **加** `npu_patch_meta()` 调用（在 `_apply_class_patches`） | 新初始化步骤 |
| 204 | **加** `torch.distributed.nn.functional._AllGatherBase.backward = torch_npu.distributed.nn.functional._allgather_base_backward_hccl` | 新 patch |
| 206 | **删** `torch.serialization.add_safe_globals([torch_npu.npu._format.Format])` | 上游已挪到别处 |
| 215-217 vs 300-302 | **挪位置** `_dynamo_register_interface_for_device()`（从 NpuSanitizer 后面挪到了前面） | 上游依赖顺序调整 |

**这些变更都和"懒加载"优化无关**，只是上游正常迭代。我们的 patch 思路不被任何
一条破坏，但 payload 字节当然要按 v2.10 的版本来生成（不能拿 v2.8 的 patched bytes
直接覆盖）。

## 七、推荐的工程动作

1. **接 v2.9.0.post2 / v2.10.0 的 baseline 与 patched payload**——按现有
   `PatchTarget` 数据结构扩 `baselines: Tuple[str, ...]`；payload 名按版本拆，例如
   `p_init_py_v28`、`p_init_py_v29p2`、`p_init_py_v210`。
2. **跳过 v2.9.0 GA**——这是 1 个月发了又被 post2 替换的过渡版，非长寿点版本，
   不值得维护。Status 上对它仍显示 `unknown`，让用户用 `--force` 自决。
3. **3 个完全相同字节的文件**复用单一 payload：复用现有的 `p_npu_deterministic_py`
   等，`baselines` 字段加一项即可（实际上已经是一个 sha256，无需扩展）。
4. **保留 v2.8 → v2.10 的语义新增项**——上面表格里 v2.10 加的两条
   （`npu_patch_meta()` 调用 + `_AllGatherBase.backward` patch）必须进入 v2.10
   的 `_apply_class_patches` payload 中，否则补丁会回退用户的功能。
