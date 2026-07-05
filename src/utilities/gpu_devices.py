import logging

import torch
from cuda.bindings import driver

log = logging.getLogger(__name__)


class TorchDeviceBuffer:
    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor.contiguous()

    @property
    def device_ptr(self) -> driver.CUdeviceptr:
        return driver.CUdeviceptr(self._tensor.data_ptr())

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    def zero(self) -> None:
        self._tensor.zero_()

    def __enter__(self) -> "TorchDeviceBuffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass  # PyTorch's caching allocator manages lifetime


class GPUResultValidator:
    def validate(
        self,
        result: torch.Tensor,
        reference: torch.Tensor,
        atol: float = 1e-2,
        rtol: float = 1e-2,
    ) -> bool:
        passed = bool(torch.allclose(result, reference, atol=atol, rtol=rtol))
        status = "\033[92mPASS\033[0m" if passed else "\033[91mFAIL\033[0m"
        log.debug(
            f"{status}: {result.numel()} elements compared "
            f"(atol={atol:.1e}, rtol={rtol:.1e})"
        )
        return passed
