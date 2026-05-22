"""torch.backends entry_point handler.

Registered as a `torch.backends` entry_point so torch's autoload calls us
during `import torch`. On first run we write the patched payloads to the
installed torch_npu on disk (skipping any file already at the patched sha).
The next `import torch` (or any subsequent process) loads torch_npu's
__init__.py / dynamo / inductor helpers from the already-patched disk files,
no runtime overhead.

Failures are swallowed silently so a buggy patcher can never break torch.
Set TORCH_NPU_FAST_IMPORT_DISABLE=1 to skip patching.
Set TORCH_NPU_FAST_IMPORT_VERBOSE=1 to print what was patched.
"""

from __future__ import annotations

import hashlib
import importlib.resources as resources
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from .registry import BACKUP_SUFFIX, PATCH_TARGETS, PatchTarget


def _verbose() -> bool:
    return os.environ.get("TORCH_NPU_FAST_IMPORT_VERBOSE") == "1"


def _log(msg: str) -> None:
    if _verbose():
        print(f"[torch_npu_fast_import] {msg}", file=sys.stderr)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _payload_bytes(name: str) -> bytes:
    return resources.files("torch_npu_fast_import.payloads").joinpath(name).read_bytes()


def _find_torch_npu_root() -> Path | None:
    spec = importlib.util.find_spec("torch_npu")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent


def _atomic_write(target: Path, data: bytes) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp.torch_npu_fast_import")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def _apply_one(root: Path, t: PatchTarget) -> str:
    """Returns one of: 'patched', 'skipped-already', 'skipped-unknown',
    'skipped-missing', 'failed'."""
    path = root / t.relpath
    if not path.exists():
        return "skipped-missing"
    sha = _sha256(path)
    if sha == t.patched_sha256:
        return "skipped-already"
    if sha not in t.baselines:
        return "skipped-unknown"
    backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
    if not backup.exists():
        try:
            shutil.copy2(path, backup)
        except OSError:
            return "failed"
    payload = _payload_bytes(t.payload_name)
    try:
        _atomic_write(path, payload)
    except OSError:
        return "failed"
    new_sha = _sha256(path)
    if new_sha != t.patched_sha256:
        # Roll back from backup we just wrote.
        try:
            shutil.copy2(backup, path)
        except OSError:
            pass
        return "failed"
    return "patched"


def _apply_silent() -> None:
    if os.environ.get("TORCH_NPU_FAST_IMPORT_DISABLE") == "1":
        _log("disabled via env")
        return

    root = _find_torch_npu_root()
    if root is None:
        _log("torch_npu not found — nothing to patch")
        return

    if not os.access(root, os.W_OK):
        _log(f"torch_npu root {root} not writable — skipping (rerun once with write perms)")
        return

    counts: dict[str, int] = {}
    for t in PATCH_TARGETS:
        result = _apply_one(root, t)
        counts[result] = counts.get(result, 0) + 1
        if result not in ("skipped-already",):
            _log(f"{t.relpath}: {result}")

    if counts.get("patched", 0):
        _log(
            f"patched {counts['patched']} file(s); "
            f"already-patched={counts.get('skipped-already', 0)} "
            f"unknown-baseline={counts.get('skipped-unknown', 0)} "
            f"missing={counts.get('skipped-missing', 0)} "
            f"failed={counts.get('failed', 0)}. "
            f"Restart Python to pick up the patched files."
        )


def autoload() -> None:
    """torch.backends entry_point. Must never raise — torch wraps us in a
    RuntimeError that breaks `import torch`."""
    try:
        _apply_silent()
    except Exception as exc:  # pragma: no cover - defensive
        _log(f"unexpected error: {exc!r}")
