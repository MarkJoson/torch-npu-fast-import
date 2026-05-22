"""torch_npu_fast_import — drop-in patcher that lazifies the torch_npu autoload chain.

The optimisation rewrites ten files in an already-installed torch_npu so that
`import torch` (which transitively imports torch_npu via PyTorch's
`torch.backends` entry-point autoload) avoids eagerly pulling torch._dynamo,
torch._inductor, torch.distributed.fsdp, and the ~115ms os.walk over the CANN
install directory.

Install the wheel, then run `torch-npu-fast-import apply` to patch the
installed torch_npu in place. `torch-npu-fast-import revert` restores the
originals from the per-file .torch_npu_fast_import.bak files.
"""

__version__ = "0.1.0"
