from mlir.dialects import memref
from mlir.dialects.gpu import (
    GPUFuncOp,
)
from mlir.ir import (
    InsertionPoint,
    Location,
    Module,
)

from passes.mlir_passes import MlirModulePass


class AssumeMemrefAlignmentPass(MlirModulePass):
    def run_on_module(self, module: Module) -> None:
        gpu_func_op: GPUFuncOp = self.collect_matching_operations(
            module.operation, lambda op: isinstance(op, GPUFuncOp)
        )[0]  # Assume there's only one gpu.module

        with Location.unknown():
            with InsertionPoint.at_block_begin(gpu_func_op.regions[0].blocks[0]):
                for arg in gpu_func_op.regions[0].blocks[0].arguments:
                    memref.AssumeAlignmentOp(arg, alignment=16)
