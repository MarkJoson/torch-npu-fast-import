"""Patcher: rewrite installed torch_npu files with the lazified payloads."""

from __future__ import annotations

import argparse
import hashlib
import importlib.resources as resources
import os
import shutil
import sys
import textwrap
from pathlib import Path

from .registry import BACKUP_SUFFIX, PATCH_TARGETS, PatchTarget, PatchVariant, find_variant_for


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _payload_bytes(name: str) -> bytes:
    return resources.files("torch_npu_fast_import.payloads").joinpath(name).read_bytes()


def _payload_sha256(name: str) -> str:
    return hashlib.sha256(_payload_bytes(name)).hexdigest()


def _find_torch_npu_root() -> Path:
    """Locate the torch_npu install dir without importing torch_npu (the import is slow
    and may even fail under partial installs)."""
    import importlib.util

    spec = importlib.util.find_spec("torch_npu")
    if spec is None or spec.origin is None:
        raise SystemExit(
            "torch_npu is not installed in this Python environment "
            f"(sys.executable={sys.executable})."
        )
    return Path(spec.origin).parent


def _classify(target: PatchTarget, path: Path) -> "tuple[str, PatchVariant | None]":
    """Return (state, variant) where state is one of: 'patched', 'baseline', 'unknown', 'missing'.

    `variant` is the PatchVariant whose baseline (or already-patched output) the file
    matched; `None` for missing/unknown.
    """
    if not path.exists():
        return "missing", None
    sha = _sha256(path)
    variant, kind = find_variant_for(target, sha)
    if kind == "patched":
        return "patched", variant
    if kind == "baseline":
        return "baseline", variant
    return "unknown", None


def _print_table(rows):
    if not rows:
        return
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))


def cmd_status(args) -> int:
    root = _find_torch_npu_root()
    print(f"torch_npu root: {root}")
    rows = [("file", "state", "variant", "backup")]
    for t in PATCH_TARGETS:
        path = root / t.relpath
        state, variant = _classify(t, path)
        backup = (path.with_suffix(path.suffix + BACKUP_SUFFIX)).exists()
        rows.append((t.relpath, state, variant.label if variant else "-", "yes" if backup else "no"))
    _print_table(rows)
    return 0


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp.torch_npu_fast_import")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def cmd_apply(args) -> int:
    root = _find_torch_npu_root()
    force = bool(args.force)
    dry_run = bool(args.dry_run)
    failures: list[str] = []
    summary: list[tuple[str, str]] = []

    for t in PATCH_TARGETS:
        path = root / t.relpath
        state, variant = _classify(t, path)

        if state == "missing":
            summary.append((t.relpath, "missing — skipped"))
            failures.append(t.relpath)
            continue

        if state == "patched":
            note = "already patched"
            if variant:
                note += f" ({variant.label})"
            summary.append((t.relpath, note))
            continue

        if state == "unknown" and not force:
            summary.append((t.relpath, "unknown sha256 — skipped (rerun with --force to overwrite)"))
            failures.append(t.relpath)
            continue

        # state == "baseline" or (force and state == "unknown")
        if state == "unknown":
            # No matched variant; with --force, fall back to the first variant's payload.
            variant = t.variants[0]
        backup_path = path.with_suffix(path.suffix + BACKUP_SUFFIX)
        if dry_run:
            note = f"would patch ({variant.label})"
            if state == "unknown":
                note += " — force overriding unknown baseline"
            summary.append((t.relpath, note))
            continue

        if not backup_path.exists():
            shutil.copy2(path, backup_path)
        payload = _payload_bytes(variant.payload_name)
        _atomic_write(path, payload)
        new_sha = _sha256(path)
        if new_sha != variant.patched_sha256:
            summary.append((t.relpath, f"FAILED post-write sha mismatch ({new_sha[:12]})"))
            failures.append(t.relpath)
            continue
        note = f"patched ({variant.label})"
        if state == "unknown":
            note += " — forced"
        summary.append((t.relpath, note))

    print(f"torch_npu root: {root}{'  [dry-run]' if dry_run else ''}")
    _print_table([("file", "result"), *summary])
    if failures:
        print(f"\n{len(failures)} file(s) need attention: {', '.join(failures)}")
        return 1
    print("\nDone. To revert: torch-npu-fast-import revert")
    return 0


def cmd_revert(args) -> int:
    root = _find_torch_npu_root()
    summary: list[tuple[str, str]] = []
    failures: list[str] = []

    for t in PATCH_TARGETS:
        path = root / t.relpath
        backup_path = path.with_suffix(path.suffix + BACKUP_SUFFIX)
        if not backup_path.exists():
            state, _variant = _classify(t, path)
            if state == "patched":
                summary.append((t.relpath, "no backup — cannot revert"))
                failures.append(t.relpath)
            else:
                summary.append((t.relpath, f"no backup; current={state}"))
            continue
        shutil.copy2(backup_path, path)
        if not args.keep_backups:
            backup_path.unlink()
        summary.append((t.relpath, "reverted"))

    print(f"torch_npu root: {root}")
    _print_table([("file", "result"), *summary])
    return 1 if failures else 0


def cmd_verify_payloads(args) -> int:
    """Self-check: every payload bundled in the wheel must hash to its variant's
    declared `patched_sha256`."""
    bad = []
    for t in PATCH_TARGETS:
        for v in t.variants:
            actual = _payload_sha256(v.payload_name)
            ok = actual == v.patched_sha256
            marker = "OK" if ok else "BAD"
            print(f"{marker}  {t.relpath:<40s}  [{v.label}]  {actual}")
            if not ok:
                bad.append((t.relpath, v.label, actual, v.patched_sha256))
    return 0 if not bad else 1


def cmd_docs(args) -> int:
    """Print the path to the bundled user guide, or its contents with --print."""
    guide = resources.files("torch_npu_fast_import").joinpath("USER_GUIDE.md")
    if args.print_:
        print(guide.read_text(encoding="utf-8"))
        return 0
    # Resolve to a real filesystem path when possible; fall back to printing
    # contents if the wheel is loaded from a zip.
    try:
        with resources.as_file(guide) as path:
            print(str(path))
        return 0
    except (FileNotFoundError, ModuleNotFoundError):
        print("USER_GUIDE.md not bundled in this install.")
        return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="torch-npu-fast-import",
        description=textwrap.dedent(
            """\
            Patch the installed torch_npu so `import torch` skips eagerly loading
            torch._dynamo / torch._inductor / torch.distributed.fsdp / a full
            os.walk over the CANN install dir.

            Trims initial `import torch` (autoload-on) from ~5.1 s to ~2.8 s on the
            measured Ascend image.
            """
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sp_apply = sub.add_parser("apply", help="patch the installed torch_npu in place")
    sp_apply.add_argument("--dry-run", action="store_true", help="show what would change")
    sp_apply.add_argument(
        "--force", action="store_true",
        help="overwrite files whose sha256 doesn't match a known baseline",
    )
    sp_apply.set_defaults(func=cmd_apply)

    sp_revert = sub.add_parser("revert", help="restore originals from .bak files")
    sp_revert.add_argument(
        "--keep-backups", action="store_true",
        help="don't delete the .bak files after revert",
    )
    sp_revert.set_defaults(func=cmd_revert)

    sp_status = sub.add_parser("status", help="show patched/baseline/unknown state")
    sp_status.set_defaults(func=cmd_status)

    sp_verify = sub.add_parser(
        "verify-payloads",
        help="check bundled payload hashes against the registry (debug aid)",
    )
    sp_verify.set_defaults(func=cmd_verify_payloads)

    sp_docs = sub.add_parser(
        "docs",
        help="show the path to the bundled USER_GUIDE.md (or print it with --print)",
    )
    sp_docs.add_argument(
        "--print", dest="print_", action="store_true",
        help="print the doc to stdout instead of just the path",
    )
    sp_docs.set_defaults(func=cmd_docs)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
