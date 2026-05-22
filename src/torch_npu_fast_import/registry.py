"""Per-target registry mapping torch_npu file paths to one or more accepted
(baseline, payload, patched) variants.

A single file (e.g. `__init__.py`) can ship in multiple bytes-different forms
across torch_npu point releases. Each form gets its own `PatchVariant` with:

- `label`: human-readable tag like "v2.8.0.post4-wheel" / "v2.10.0".
- `baseline_sha256`: sha256 of the upstream file we know how to patch.
- `payload_name`: bundled payload file written when this baseline is matched.
- `patched_sha256`: sha256 the file must hash to after the payload is written.

The patcher iterates targets, hashes the on-disk file, and looks up the
variant whose baseline matches; if the on-disk sha matches any variant's
`patched_sha256` the file is treated as already-patched.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class PatchVariant:
    label: str
    baseline_sha256: str
    payload_name: str
    patched_sha256: str


@dataclass(frozen=True)
class PatchTarget:
    relpath: str
    variants: Tuple[PatchVariant, ...]


# v2.8.0.post4 is the wheel-as-shipped variant; the v2.8.0 git-tag variant of
# `__init__.py` is byte-different (4 lines around npu_patch_meta) and is
# accepted as a separate baseline that maps to the same patched payload as
# the wheel form (since the wheel form is what we want on disk).
PATCH_TARGETS: Tuple[PatchTarget, ...] = (
    PatchTarget(
        relpath="__init__.py",
        variants=(
            PatchVariant(
                label="v2.8.0.post4 (wheel)",
                baseline_sha256="d998daa95107a3a52987d8e9ba4a07ce867fc0927342f70905a18e26426e4b1e",
                payload_name="p_init_py_v28",
                patched_sha256="57e31038c037a61a28fd1976dc1e71276cf6bf811c15fec6aa56baaf4642a764",
            ),
            PatchVariant(
                label="v2.8.0 (git-tag)",
                baseline_sha256="98afff96fb53ad31c085c18fe14b20d9942e1ae7506a0d5c89beef9a03fec339",
                payload_name="p_init_py_v28",
                patched_sha256="57e31038c037a61a28fd1976dc1e71276cf6bf811c15fec6aa56baaf4642a764",
            ),
            PatchVariant(
                label="v2.9.0.post2",
                baseline_sha256="27f372506192fe194032728d1d4b296202937ecc71de2d65215d33a64640371d",
                payload_name="p_init_py_v29p2",
                patched_sha256="95eedcc925371da58b66da9aad14225761194b1065b47bc55a259f4c52906ca3",
            ),
            PatchVariant(
                label="v2.10.0",
                baseline_sha256="45ae8925ced1953f5c1ed4224d28813b8145518792e66cadc1c3f6aaf33cfef1",
                payload_name="p_init_py_v210",
                patched_sha256="34ac940d1c7f87d9392527e3eed5f6d90549d97a52ba2163f3ee24b58c33cb4b",
            ),
        ),
    ),
    PatchTarget(
        relpath="dynamo/__init__.py",
        # v2.8.0.post4 == v2.9.0.post2 == v2.10.0 byte-identical, single payload covers all.
        variants=(
            PatchVariant(
                label="v2.8/v2.9.0.post2/v2.10.0",
                baseline_sha256="736086688299dd6b37702cffbdf170a6929dff7e34e5390c487f3e4cd098de27",
                payload_name="p_dynamo_init_py",
                patched_sha256="1251a1443b6cd3846ec128743ffafd9a496dae8b7bc06c2cc8ec3734ee5a1f1e",
            ),
        ),
    ),
    PatchTarget(
        relpath="dynamo/trace_rule.py",
        variants=(
            PatchVariant(
                label="v2.8.0.post4",
                baseline_sha256="9b202964b77a85ad74b4cfc42fffc660483ff9d455c20a75b206effdc85e1be3",
                payload_name="p_dynamo_trace_rule_py_v28",
                patched_sha256="8758aab03ebed7f4bcaa8948809b8b09db86595af63380555989d7a80fec5f8d",
            ),
            PatchVariant(
                label="v2.9.0.post2",
                baseline_sha256="00f6b0aa917038b05adb168add2dcbf843a382a8a2d59105497d9c69ea3965ad",
                payload_name="p_dynamo_trace_rule_py_v29p2",
                patched_sha256="414aabd5d35b87018fa27bec015eba6c7ff0be389d7a6412b25e17b1b0feaea5",
            ),
            PatchVariant(
                label="v2.10.0",
                baseline_sha256="402252d176b2a7c9524ba3f04755b8c46802c7d50c96f3aadc00143b90e475c6",
                payload_name="p_dynamo_trace_rule_py_v210",
                patched_sha256="c085eea4f7e4e8fcca3701c012acf30f0d4e9e2e3a4fc9ece2460cd85aab3d91",
            ),
        ),
    ),
    PatchTarget(
        relpath="npu/deterministic.py",
        # byte-identical across v2.8 / v2.9 / v2.10.
        variants=(
            PatchVariant(
                label="v2.8/v2.9/v2.10",
                baseline_sha256="b37842cb3643384617d6d5b58c830b549c221c2b5af8e04c550d1171f39520d2",
                payload_name="p_npu_deterministic_py",
                patched_sha256="125ffb6fbbeceecd4f22af1f7fa31c1c2a6026628bdcd68a0fc1f7d2a08c8504",
            ),
        ),
    ),
    PatchTarget(
        relpath="npu/npugraph_ex/__init__.py",
        variants=(
            PatchVariant(
                label="v2.8.0.post4",
                baseline_sha256="8aac81d76050d03c2e984830cd3e78a569d5d8186d20e1e11fa4d252b8b85d93",
                payload_name="p_npu_npugraph_ex_init_py_v28",
                patched_sha256="90f1dd16a6a1cbb0659b89da0af3a2e5e965aad6b67f5db43884c17ab9206e85",
            ),
            PatchVariant(
                label="v2.9.0.post2/v2.10.0",
                baseline_sha256="7b10b6766c29b220526ce24c9477c0708363ed4a2ba277ca0a1ee8bf9a9f8217",
                payload_name="p_npu_npugraph_ex_init_py_v29p2_v210",
                patched_sha256="b229fe028b54a854dcb6d864899c0d9db207976dfdd5b576aa1c0c610568b8cb",
            ),
        ),
    ),
    PatchTarget(
        relpath="utils/_dynamo.py",
        variants=(
            PatchVariant(
                label="v2.8.0.post4",
                baseline_sha256="e16939cf175ee3d35c80b0337072b6ffe34baacdbf568483ae63bd0e8fb59ffd",
                payload_name="p_utils_dynamo_py_v28",
                patched_sha256="2f65b97c1abed3d9554b8003cc915d9a302c97e7a27f859c4646ad97a713ccc9",
            ),
            PatchVariant(
                label="v2.9.0.post2",
                baseline_sha256="b53f4f305b91186a1d6810dceb651c9ba09be8f033ef6dc83a62596b3894e079",
                payload_name="p_utils_dynamo_py_v29p2",
                patched_sha256="38688fa60da277e714b79b661673ec6cabfb5aa32910940de0195c42f84be728",
            ),
            PatchVariant(
                label="v2.10.0",
                baseline_sha256="f75727ca5f972959f3a9f4d8a7a76a5b4baec8febf34347db2ccc70c6944c428",
                payload_name="p_utils_dynamo_py_v210",
                patched_sha256="cc596e6ac7f7223c3d93c685e09d636b08aefb5c6e8d2a6cbf1e3b05d639f657",
            ),
        ),
    ),
    PatchTarget(
        relpath="utils/_dynamo_device.py",
        # byte-identical across v2.8 / v2.9 / v2.10.
        variants=(
            PatchVariant(
                label="v2.8/v2.9/v2.10",
                baseline_sha256="50db3d6c1c9e701a7cd417ec3d35b12d91493ce714240277160235bd8c6f8ed3",
                payload_name="p_utils_dynamo_device_py",
                patched_sha256="ac84319e7b9442282959f75432404c6aab6fd26469d07ac394a138a0474ec993",
            ),
        ),
    ),
    PatchTarget(
        relpath="utils/_graph_tree.py",
        # v2.8 == v2.9.0.post2 == v2.10.0 byte-identical.
        variants=(
            PatchVariant(
                label="v2.8/v2.9.0.post2/v2.10.0",
                baseline_sha256="8ddd35839e4079af6dbe4a354ea5ae610c7d924b3322bd090f6a88d4a3b15ed6",
                payload_name="p_utils_graph_tree_py",
                patched_sha256="9dd820b75099a8c596fc2381f7664e0c473b571bcd6a11e5854f8c9a75d444de",
            ),
        ),
    ),
    PatchTarget(
        relpath="utils/_inductor.py",
        variants=(
            PatchVariant(
                label="v2.8.0.post4",
                baseline_sha256="1fc84e79bc1cf1a1f19c42b21ba442ed6f49d0ff53431a40c29826be11d9c918",
                payload_name="p_utils_inductor_py_v28",
                patched_sha256="eecaac00c5a817cf322dcacfff53bb016d35d5ebbec3c506c3ad2b7531833de2",
            ),
            PatchVariant(
                label="v2.9.0.post2",
                baseline_sha256="3bb85975144c40c943d6874a5d7ea0c5947bedd599f7775c6ba966a563e1d2b0",
                payload_name="p_utils_inductor_py_v29p2",
                patched_sha256="bc38cc7b8948309bbd1140d858b2e46f551f5e909669529ab477dc5f849c2049",
            ),
            PatchVariant(
                label="v2.10.0",
                baseline_sha256="6778ac4877ce2b0580852c14ae7613e60ae1b699332d1acade5d930b9efa9400",
                payload_name="p_utils_inductor_py_v210",
                patched_sha256="49db145266863aec590c4ee575e6bbc356e92e216adcf7dbc08faa4d00040b18",
            ),
        ),
    ),
    PatchTarget(
        relpath="utils/collect_env.py",
        # byte-identical across v2.8 / v2.9 / v2.10.
        variants=(
            PatchVariant(
                label="v2.8/v2.9/v2.10",
                baseline_sha256="0bca464028c6a9c6c1a0aa60e59ecb40ceb9465c04a48aea6feac86a6f086bab",
                payload_name="p_utils_collect_env_py",
                patched_sha256="4ed0ca54796ace1e000fed3096b989a4bed0137722b5ba1ff311e74a4193457c",
            ),
        ),
    ),
)


BACKUP_SUFFIX = ".torch_npu_fast_import.bak"


def find_variant_for(target: PatchTarget, sha256: str) -> "tuple[PatchVariant | None, str]":
    """Given a target and the on-disk sha256 of its file, return:

    - (variant, "baseline") if sha256 matches a known baseline (we know how to patch),
    - (variant, "patched")  if sha256 matches that variant's already-patched output,
    - (None,    "unknown")  otherwise.
    """
    for v in target.variants:
        if sha256 == v.patched_sha256:
            return v, "patched"
    for v in target.variants:
        if sha256 == v.baseline_sha256:
            return v, "baseline"
    return None, "unknown"
