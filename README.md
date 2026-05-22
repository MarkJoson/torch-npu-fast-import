# torch-npu-fast-import

A drop-in patcher for `torch_npu` 2.8.0 that makes the first `import torch`
(which transitively imports `torch_npu` via PyTorch's `torch.backends`
entry-point autoload) noticeably faster on Ascend NPU machines.

## How it installs

The wheel registers itself as a `torch.backends` entry_point — same hook
torch_npu uses. The first time you run `import torch` after install, the
plugin patches ten files inside the installed `torch_npu` on disk and
returns. From then on, every `import torch` reads the already-patched
files directly — zero runtime overhead, no Python startup hook, no `.pth`.

```text
pip install torch_npu_fast_import-0.3.0-py3-none-any.whl
                       │
                       ▼
   first `import torch`         ──►  torch.backends autoload fires our entry_point
                                 ──►  we rewrite 10 torch_npu files on disk
                                 ──►  .bak files stashed alongside originals
                       │
                       ▼
   subsequent `import torch`    ──►  torch_npu loads from already-patched files
                                 ──►  ~45% faster, no per-process work
```

## What it patches

The patch rewrites ten files inside an already-installed `torch_npu` so the
autoload no longer eagerly pulls modules that cost hundreds of milliseconds.

| Optimisation                                        | What it removes from the import-time critical path                   |
|-----------------------------------------------------|-----------------------------------------------------------------------|
| Cache `get_cann_version` with a depth-1 fingerprint | ~115 ms `os.walk` of `/usr/local/Ascend` (~8.9 GB, ~55k files)         |
| Lazify `torch_npu/__init__.py` FSDP imports         | `torch.distributed.fsdp` chain                                        |
| Lazify `torch_npu/dynamo/__init__.py` backend reg   | `torch._dynamo` (transitively pulls FSDP + inductor, ~600 ms)         |
| Lazify `torch_npu/dynamo/trace_rule.py` rule patch  | `torch._dynamo.trace_rules` until dynamo is actually used             |
| Lazify `torch_npu/utils/_dynamo.py`                 | `torch._dynamo.variables.{torch,ctx_manager,...}`                     |
| Lazify `torch_npu/utils/_dynamo_device.py`          | `torch._dynamo.device_interface`                                      |
| Lazify `torch_npu/utils/_inductor.py`               | `torch._inductor.codegen.common`, `torch._decomp.decompositions`      |
| Lazify `torch_npu/utils/_graph_tree.py`             | `torch._inductor.cudagraph_trees`, `torch._inductor.compile_fx`       |
| Inline `forbid_in_graph` in `npu/deterministic.py`  | `torch._dynamo.decorators`                                            |
| Lazify `npu/npugraph_ex/__init__.py`                | `torch._inductor.pattern_matcher` (TYPE_CHECKING-only at import time) |

All deferred work still runs — it just runs the first time the consumer
actually loads `torch._dynamo` / `torch._inductor` / `torch.distributed.fsdp`,
via `sys.meta_path` post-import hooks installed inside the patched files.
Public surface (e.g. `from torch_npu.utils._inductor import NPUDeviceOpOverrides`,
`from torch_npu.utils._dynamo_device import NpuInterface`) is preserved through
module-level `__getattr__` shims.

## Measured impact (Ascend image, Python 3.11, torch 2.8.0)

| Mode                                      | Before | After  |
|-------------------------------------------|--------|--------|
| `import torch` (autoload on, inside-py)   | ~5.1 s | ~2.8 s |
| `import torch` (autoload off, inside-py)  | ~1.3 s | ~1.3 s |

Wall-clock from a fresh `python -c 'import torch'` includes an atexit
`_npu_shutdown_synchronize` (~1.1 s) that these patches don't touch. The
inside-Python `time.perf_counter` number is the right thing to compare against.

## CLI

```bash
torch-npu-fast-import status            # show patched / baseline / unknown state
torch-npu-fast-import apply             # manually patch (the entry_point does this for you)
torch-npu-fast-import apply --dry-run   # preview
torch-npu-fast-import revert            # restore originals from .bak files
torch-npu-fast-import verify-payloads   # self-check bundled payload hashes
```

## Environment toggles

| Env var                              | Effect                                                       |
|--------------------------------------|--------------------------------------------------------------|
| `TORCH_NPU_FAST_IMPORT_DISABLE=1`    | Skip patching at autoload time (no-op)                       |
| `TORCH_NPU_FAST_IMPORT_VERBOSE=1`    | Print per-file patch outcomes to stderr                       |

## Uninstalling

`pip` does not run code on uninstall, so the wheel can't auto-revert. Run
`torch-npu-fast-import revert` **before** `pip uninstall` to restore the
originals from `.bak`. If you forget, the `.torch_npu_fast_import.bak`
files remain on disk and you can move them back manually:

```bash
cd /path/to/site-packages/torch_npu
for bak in $(find . -name '*.torch_npu_fast_import.bak'); do
  mv -f "$bak" "${bak%.torch_npu_fast_import.bak}"
done
```

## Safety properties

- Each target file is identified by sha256. Already-patched files are
  skipped; baseline files are backed up before being overwritten.
- Files with an unrecognised hash are left alone (override with
  `apply --force`).
- Writes are atomic (`os.replace`) and roll back on post-write hash mismatch.
- The autoload path swallows all exceptions — a buggy patcher can never
  break `import torch`.

## Supported versions

Validated against `torch_npu==2.8.0.post4.dev20260309`. The registry accepts
both the v2.8.0 git-tag baseline and the wheel-as-shipped variant for
`__init__.py`. Other point releases should still work via `apply --force`
once you've diffed the targets.
