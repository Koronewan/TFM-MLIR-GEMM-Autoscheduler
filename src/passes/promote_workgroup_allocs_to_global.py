from mlir.dialects import memref
from mlir.dialects.gpu import (
    GPUModuleOp,
)
from mlir.dialects.memref import AllocOp, DeallocOp
from mlir.ir import (
    InsertionPoint,
    Location,
    Module,
    Operation,
)

from passes.mlir_passes import MlirModulePass


class PromoteWorkgroupAllocsToGlobalsPass(MlirModulePass):
    def run_on_module(self, module: Module) -> None:
        gpu_module: Operation = self.collect_matching_operations(
            module.operation, lambda op: isinstance(op, GPUModuleOp)
        )[0]  # Assume there's only one gpu.module
        if not gpu_module:
            return

        memref_alloc_operations: list[Operation] = self.collect_matching_operations(
            gpu_module.operation, lambda op: isinstance(op, AllocOp)
        )

        for idx, op in enumerate(memref_alloc_operations):
            self._promote_shared_memory_allocs_to_globals(op, gpu_module, idx)

        memref_dealloc_operations: list[Operation] = self.collect_matching_operations(
            gpu_module.operation, lambda op: isinstance(op, DeallocOp)
        )

        self._erase_deallocs(memref_dealloc_operations)

        with Location.unknown():
            with InsertionPoint(gpu_module.regions[0].blocks[0]):
                for arg in gpu_module.regions[0].blocks[0].arguments:
                    memref.AssumeAlignmentOp(arg, alignment=16)

    def _promote_shared_memory_allocs_to_globals(
        self, op: Operation, gpu_module: Operation, idx: int
    ) -> None:
        with Location.unknown():
            # We insert the shared memory global at the start of the gpu.module
            with InsertionPoint.at_block_begin(gpu_module.regions[0].blocks[0]):
                memref.GlobalOp(
                    type_=op.results[0].type,
                    sym_name=f"__shared_mem_{idx}",
                    sym_visibility="private",
                    alignment=16,
                )

            # We create a memref.get_global at the original alloc site
            with InsertionPoint(op):
                memref_get_global_op = memref.GetGlobalOp(
                    name=f"__shared_mem_{idx}", result=op.results[0].type
                )

            # We replace all uses of the memref.alloc with the memref.get_global result
            op.results[0].replace_all_uses_with(memref_get_global_op.result)
            op.erase()

    def _erase_deallocs(self, dealloc_ops: list[Operation]) -> None:
        for dealloc in dealloc_ops:
            dealloc.erase()
