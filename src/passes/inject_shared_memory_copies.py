from mlir.dialects import bufferization, linalg
from mlir.ir import (
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    Location,
    Module,
    Operation,
)

from passes.mlir_passes import MlirModulePass


class InjectSharedMemoryCopiesPass(MlirModulePass):
    def run_on_module(self, module: Module) -> None:
        matmul_op = self._find_tagged_matmul(module.operation)
        if matmul_op is None:
            raise RuntimeError("InjectSharedMemoryCopiesPass: no matmul found")

        with Location.unknown():
            self._inject_copy_for_operand(matmul_op, operand_index=0)
            self._inject_copy_for_operand(matmul_op, operand_index=1)

    def _find_tagged_matmul(self, root: Operation) -> Operation | None:
        for op in self.walk_operations(root):
            if op.name == "linalg.matmul":
                return op
        return None

    def _inject_copy_for_operand(
        self, matmul_op: Operation, operand_index: int
    ) -> None:
        src_operand = matmul_op.operands[operand_index]
        tensor_type = src_operand.type

        memory_space = IntegerAttr.get(IntegerType.get_signless(64), 3)

        with InsertionPoint(matmul_op):
            alloc = bufferization.AllocTensorOp(
                tensor_type, [], memory_space=memory_space
            )
            copy_op = linalg.copy(src_operand, outs=[alloc.result])

            # linalg.copy add a cast attribute by default
            if "cast" in copy_op.owner.attributes:
                del copy_op.owner.attributes["cast"]

        matmul_op.operands[operand_index] = copy_op
