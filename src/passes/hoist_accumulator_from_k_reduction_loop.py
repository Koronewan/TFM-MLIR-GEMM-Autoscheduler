from mlir.dialects import scf
from mlir.dialects.memref import Value
from mlir.dialects.scf import ForOp
from mlir.ir import (
    Block,
    InsertionPoint,
    Location,
    Module,
    Operation,
)

from passes.mlir_passes import MlirModulePass


class HoistAccumulatorFromKReductionLoopPass(MlirModulePass):
    def run_on_module(self, module: Module) -> None:
        scf_for_operations: list[ForOp] = self.collect_matching_operations(
            module.operation, lambda op: isinstance(op, ForOp)
        )

        for k_reduction_loop in scf_for_operations:
            triples = self._find_triples_hoist_candidates(k_reduction_loop)
            if triples:
                self._hoist_accumulators(k_reduction_loop, triples)

    def _hoist_accumulators(self, k_reduction_loop: ForOp, triples) -> None:
        for c_read, _, _ in triples:
            c_read.move_before(k_reduction_loop)

        with Location.unknown():
            init_values = [c_read.result for c_read, _, _ in triples]

            with InsertionPoint(k_reduction_loop):
                new_for = scf.ForOp(
                    k_reduction_loop.operation.operands[0],
                    k_reduction_loop.operation.operands[1],
                    k_reduction_loop.operation.operands[2],
                    init_values,
                )

            new_body = new_for.body
            temp_yield_values = [new_body.arguments[1 + i] for i in range(len(triples))]
            with InsertionPoint.at_block_begin(new_body):
                yield_op = scf.YieldOp(temp_yield_values)

        old_body = k_reduction_loop.body
        old_induction_variable = old_body.arguments[0]
        new_induction_variable = new_body.arguments[0]
        old_induction_variable.replace_all_uses_with(new_induction_variable)

        write_ids = set(id(write) for _, _, write in triples)
        ops_to_move = []
        for op in list(old_body.operations):
            if not isinstance(op, scf.YieldOp) and id(op) not in write_ids:
                ops_to_move.append(op)

        for op in ops_to_move:
            op.move_before(yield_op)

        for i, (c_read, _, _) in enumerate(triples):
            block_arg = new_body.arguments[1 + i]
            c_read.result.replace_all_uses_with(block_arg)
            new_for.operation.operands[3 + i] = c_read.result

        for i, (_, compute, _) in enumerate(triples):
            yield_op.operands[i] = compute.result

        prev_op = new_for
        for i, (_, _, write) in enumerate(triples):
            write.operands[0] = new_for.results[i]
            write.move_after(prev_op)
            prev_op = write

        k_reduction_loop.erase()

    def _find_triples_hoist_candidates(self, k_reduction_loop: ForOp):
        accumulator_reads = self._find_hoist_candidates(
            self.collect_matching_operations(
                k_reduction_loop.operation, self._is_accumulator_read
            ),
            k_reduction_loop,
        )

        computes = self.collect_matching_operations(
            k_reduction_loop.operation, self._is_accumulator_compute
        )
        writes = self.collect_matching_operations(
            k_reduction_loop.operation, self._is_accumulator_write
        )

        return self._match_accumulator_pattern(accumulator_reads, computes, writes)

    def _match_accumulator_pattern(self, accumulator_reads, computes, writes):
        triples = []
        for accumulator_read in accumulator_reads:
            compute = self._find_accumulator_compute_chain(accumulator_read, computes)
            if compute is None:
                continue

            write = self._find_accumulator_write(compute, writes)
            if write is None:
                continue

            triples.append((accumulator_read, compute, write))
        return triples

    def _find_accumulator_compute_chain(self, accumulator_read, computes):
        current_accumulator = accumulator_read.result
        final_compute = None
        visited_compute_ids: set[int] = set()

        while True:
            next_compute = None
            for compute in computes:
                if id(compute) in visited_compute_ids:
                    continue
                if current_accumulator in list(compute.operands):
                    next_compute = compute
                    break

            if next_compute is None:
                return final_compute

            visited_compute_ids.add(id(next_compute))
            final_compute = next_compute
            current_accumulator = next_compute.result

    def _find_accumulator_write(self, compute, writes):
        for write in writes:
            if write.operands[0] == compute.result:
                return write
        return None

    def _is_accumulator_read(self, op: Operation) -> bool:
        return (
            op.name == "vector.transfer_read"
            and bool(op.results)
            and self._is_f32_vector(op.results[0])
        )

    def _is_accumulator_compute(self, op: Operation) -> bool:
        return op.name == "vector.contract" and bool(op.results)

    def _is_accumulator_write(self, op: Operation) -> bool:
        return (
            op.name == "vector.transfer_write"
            and bool(op.operands)
            and self._is_f32_vector(op.operands[0])
        )

    def _find_hoist_candidates(
        self, operations: list[Operation], k_reduction_loop_op: Operation
    ) -> list[Operation]:
        op_hoist_candidates: list[Operation] = []
        for operation in operations:
            operand_in_loop = any(
                self._operand_defined_inside_loop(operand, k_reduction_loop_op)
                for operand in operation.operands
            )
            if not operand_in_loop:
                op_hoist_candidates.append(operation)
        return op_hoist_candidates

    def _operand_defined_inside_loop(self, operand: Value, loop_op: Operation) -> bool:
        defining_op = operand.owner
        if isinstance(defining_op, Block):
            defining_op = defining_op.owner

        current_op = defining_op
        while current_op is not None:
            if current_op == loop_op:
                return True
            current_op = current_op.parent
        return False

    def _is_f32_vector(self, value: Value) -> bool:
        value_type = str(value.type)
        return value_type.startswith("vector<") and "xf32" in value_type
