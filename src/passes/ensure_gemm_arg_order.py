from mlir.dialects.func import FuncOp
from mlir.dialects.gpu import (
    LaunchOp,
)
from mlir.ir import (
    Block,
    BlockArgument,
    IndexType,
    InsertionPoint,
    IntegerAttr,
    Location,
    Module,
    Operation,
)

from passes.mlir_passes import MlirModulePass


class EnsureGemmArgOrderPass(MlirModulePass):
    """
    This pass inserts dummy operations at the beginning of the GPU function to
    standardize the kernel signature.

    During the kernel outlining pass, the order of parameters in the generated
    gpu.module depends entirely on the order of their first appearance within
    the function body. In reinforcement learning environments where operation
    orders can be non-deterministic, this leads to inconsistent kernel interfaces.

    By inserting these dummy operations, we force a stable first-appearance
    sequence, ensuring that the gpu.module parameters (e.g., A, B, and C)
    maintain a consistent and predictable order.
    """

    def run_on_module(self, module: Module) -> None:
        launch_op: LaunchOp = self.collect_matching_operations(
            module.operation, lambda op: isinstance(op, LaunchOp)
        )[0]

        func_op: FuncOp = self.collect_matching_operations(
            module.operation, lambda op: isinstance(op, FuncOp)
        )[0]

        func_block: Block = func_op.regions[0].blocks[0]
        matrix_memrefs: list[BlockArgument] = [arg for arg in func_block.arguments][:3]

        self._insert_dummy_dim_ops(launch_op, matrix_memrefs)

    def _insert_dummy_dim_ops(self, launch_op: Operation, matrix_memrefs: list) -> None:
        body_block = launch_op.regions[0].blocks[0]
        anchor = list(body_block.operations)[0]
        with Location.unknown():
            with InsertionPoint(anchor):
                c0 = Operation.create(
                    "arith.constant",
                    results=[IndexType.get()],
                    attributes={"value": IntegerAttr.get(IndexType.get(), 0)},
                )
                for mv in matrix_memrefs:
                    Operation.create(
                        "memref.dim",
                        results=[IndexType.get()],
                        operands=[mv, c0.result],
                    )
