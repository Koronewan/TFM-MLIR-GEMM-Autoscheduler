from mlir.dialects.transform import interpreter
from mlir.ir import Context, Module

from actions.schedule import Schedule
from passes.assume_memref_alignment import AssumeMemrefAlignmentPass
from passes.ensure_gemm_arg_order import EnsureGemmArgOrderPass
from passes.hoist_accumulator_from_k_reduction_loop import (
    HoistAccumulatorFromKReductionLoopPass,
)
from passes.inject_shared_memory_copies import InjectSharedMemoryCopiesPass
from passes.mlir_passes import BuiltinPipelinePass, MlirPassPipeline
from passes.pipeline_shared_memory_copies import PipelineSharedMemoryCopiesPass
from passes.promote_workgroup_allocs_to_global import (
    PromoteWorkgroupAllocsToGlobalsPass,
)
from utilities.config import Config


def generate_gemm_problem(m_size: int, n_size: int, k_size: int) -> str:
    return (
        f"func.func @main("
        f"%arg0: tensor<{m_size}x{k_size}xf16>, "
        f"%arg1: tensor<{k_size}x{n_size}xf16>, "
        f"%arg2: tensor<{m_size}x{n_size}xf32>) -> tensor<{m_size}x{n_size}xf32> {{ "
        f'%0 = linalg.matmul {{tag = "optimization_aim"}} '
        f"ins(%arg0, %arg1 : tensor<{m_size}x{k_size}xf16>, tensor<{k_size}x{n_size}xf16>) "
        f"outs(%arg2 : tensor<{m_size}x{n_size}xf32>) -> tensor<{m_size}x{n_size}xf32> "
        f"return %0 : tensor<{m_size}x{n_size}xf32> }}"
    )


def apply_transform_snippet(module: Module, transform_snippet: str) -> None:
    """Apply a transform dialect snippet to an in-memory MLIR module."""
    if not transform_snippet.strip():
        return

    transform_module = Module.parse(transform_snippet, module.context)
    interpreter.apply_named_sequence(
        module, transform_module.body.operations[0], transform_module
    )


class Planner:
    def plan(self, schedule: Schedule) -> str:
        gemm: str = generate_gemm_problem(
            schedule.problem_m_size,
            schedule.problem_n_size,
            schedule.problem_k_size,
        )

        with Context() as ctx:
            module = Module.parse(gemm, ctx)
            self._pre_gpu_transformations(schedule, module)

            MlirPassPipeline().add(
                BuiltinPipelinePass(
                    "one-shot-bufferize{bufferize-function-boundaries=true "
                    "function-boundary-type-conversion=identity-layout-map}, "
                    "fold-memref-alias-ops, expand-strided-metadata, canonicalize, cse"
                )
            ).run(module)

            self._post_gpu_transformations(schedule, module)
            self.finalize(module, schedule)

        return str(module)

    def _module_cleanup(self, module: Module) -> None:
        MlirPassPipeline().add(BuiltinPipelinePass("canonicalize, cse")).run(module)

    def _pre_gpu_transformations(self, schedule: Schedule, module: Module) -> None:
        self._pre_gpu_cta_mapping_transformations(schedule, module)
        self._pre_gpu_k_tiling_transformations(schedule, module)
        self._module_cleanup(module)
        self._pre_gpu_shared_memory_transformations(schedule, module)
        self._module_cleanup(module)
        self._pre_gpu_warp_mapping_transformations(schedule, module)
        self._module_cleanup(module)
        self._pre_gpu_tensor_core_mapping_transformations(schedule, module)

    def _pre_gpu_cta_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        grid_dims_x = schedule.problem_m_size // schedule.cta_m
        grid_dims_y = schedule.problem_n_size // schedule.cta_n

        transform_snippet: str = (
            f"module attributes {{transform.with_named_sequence}} {{"
            f"transform.named_sequence @__transform_main(%arg0: !transform.any_op{{transform.readonly}}) {{"
            f'%op = transform.structured.match attributes {{ tag = "optimization_aim" }} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            f"%tiled_op, %loop = transform.structured.tile_using_forall %op "
            f"num_threads [{grid_dims_x}, {grid_dims_y}] "
            f"(mapping = [#gpu.block<x>, #gpu.block<y>]) "
            f": (!transform.any_op) -> (!transform.any_op, !transform.any_op)\n"
            f"transform.yield }}}}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _pre_gpu_k_tiling_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        transform_snippet: str = (
            f"module attributes {{transform.with_named_sequence}} {{"
            f"transform.named_sequence @__transform_main(%arg0: !transform.any_op{{transform.readonly}}) {{"
            f'%op = transform.structured.match attributes {{ tag = "optimization_aim" }} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            f"%tiled_op, %loop_k = transform.structured.tile_using_for %op "
            f"tile_sizes [0, 0, {schedule.cta_k}] "
            f": (!transform.any_op) -> (!transform.any_op, !transform.any_op)\n"
            f"transform.yield }}}}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _pre_gpu_shared_memory_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        if schedule.use_shared_memory == 0:
            return

        InjectSharedMemoryCopiesPass().run_on_module(module)

        num_threads = schedule.warps_m * schedule.warps_n * 32

        transform_snippet: str = (
            f"module attributes {{transform.with_named_sequence}} {{"
            f"transform.named_sequence @__transform_main(%arg0: !transform.any_op{{transform.readonly}}) {{"
            f'%copy_ops = transform.structured.match ops {{["linalg.copy"]}} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            f"%gpu_copy_ops, %forall = transform.structured.gpu.map_copy_to_threads %copy_ops total_num_threads = {num_threads} desired_bit_alignment = 128: (!transform.any_op) -> (!transform.any_op, !transform.any_op)\n"
            f'transform.annotate %gpu_copy_ops "smem_copy_forall" : !transform.any_op\n'
            f"transform.yield }}}}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _pre_gpu_warp_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:

        transform_snippet: str = (
            f"module attributes {{transform.with_named_sequence}} {{"
            f"transform.named_sequence @__transform_main(%arg0: !transform.any_op{{transform.readonly}}) {{"
            f'%op = transform.structured.match attributes {{ tag = "optimization_aim" }} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            f"%tiled_op, %loop = transform.structured.tile_using_forall %op "
            f"num_threads [{schedule.warps_m}, {schedule.warps_n}] "
            f"(mapping = [#gpu.warp<x>, #gpu.warp<y>]) "
            f": (!transform.any_op) -> (!transform.any_op, !transform.any_op)\n"
            f"transform.yield }}}}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _pre_gpu_tensor_core_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:

        transform_snippet = (
            "module attributes {transform.with_named_sequence} {"
            "transform.named_sequence @__transform_main(%arg0: !transform.any_op{transform.readonly}) {"
            '%vec_target = transform.structured.match attributes { tag = "optimization_aim" } in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            "transform.structured.vectorize %vec_target : !transform.any_op\n"
            '%vec_func = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            "transform.apply_patterns to %vec_func {"
            "    transform.apply_patterns.vector.fold_arith_extension"
            "    transform.apply_patterns.vector.transfer_permutation_patterns"
            "    transform.apply_patterns.vector.cast_away_vector_leading_one_dim"
            "    transform.apply_patterns.vector.drop_unit_dims_with_shape_cast"
            "    transform.apply_patterns.vector.reduction_to_contract"
            "} : !transform.any_op\n"
            "transform.yield }}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _post_gpu_transformations(self, schedule: Schedule, module: Module) -> None:
        self._post_gpu_cta_mapping_transformations(schedule, module)
        self._post_gpu_shared_memory_transformations(schedule, module)
        self._post_gpu_warp_mapping_transformations(schedule, module)
        self._post_gpu_tensor_core_mapping_transformations(schedule, module)

    def _post_gpu_cta_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        transform_snippet: str = (
            "module attributes {transform.with_named_sequence} {"
            "transform.named_sequence @__transform_main(%arg0: !transform.any_op{transform.readonly}) {"
            '%func = transform.structured.match ops{["func.func"]} in %arg0 '
            ": (!transform.any_op) -> !transform.any_op\n"
            "%gpu_launch = transform.gpu.map_forall_to_blocks %func generate_gpu_launch "
            ": (!transform.any_op) -> !transform.any_op\n"
            "transform.yield }}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _post_gpu_shared_memory_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        if schedule.use_shared_memory == 0:
            return

        if schedule.use_shared_memory == 2:
            str_cp_async = (
                '%func = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
                "%newop = transform.nvgpu.create_async_groups %func {bypass_l1} : (!transform.any_op) -> !transform.any_op\n"
            )
        else:
            str_cp_async = ""

        transform_snippet: str = (
            "module attributes {transform.with_named_sequence} {\n"
            "transform.named_sequence @__transform_main(%arg0: !transform.any_op{transform.readonly}) {\n"
            '  %copies = transform.structured.match ops{["linalg.copy"]} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            "  transform.structured.vectorize %copies : !transform.any_op\n"
            "  %copy_foralls = transform.structured.match attributes { smem_copy_forall } in %arg0 : (!transform.any_op) -> !transform.any_op\n"
            "  transform.apply_patterns to %copy_foralls {\n"
            "      transform.apply_patterns.vector.transfer_to_scf {full_unroll = true}\n"
            "      transform.apply_patterns.vector.cast_away_vector_leading_one_dim\n"
            "      transform.apply_patterns.vector.drop_unit_dims_with_shape_cast\n"
            "      transform.apply_patterns.vector.transfer_permutation_patterns\n"
            "  } : !transform.any_op\n"
            f"{str_cp_async}"
            "  transform.yield\n"
            "}}\n"
        )

        apply_transform_snippet(module, transform_snippet)

    def _post_gpu_warp_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        transform_snippet: str = (
            f"module attributes {{transform.with_named_sequence}} {{"
            f"transform.named_sequence @__transform_main(%arg0: !transform.any_op{{transform.readonly}}) {{"
            f'%gpu_launch = transform.structured.match ops{{["gpu.launch"]}} in %arg0 '
            f": (!transform.any_op) -> !transform.any_op\n"
            f"%thread_mapping = transform.gpu.map_nested_forall_to_threads %gpu_launch "
            f"block_dims = [{schedule.warps_m * 32}, {schedule.warps_n}, 1] warp_size = 32 "
            f": (!transform.any_op) -> !transform.any_op\n"
            f"transform.yield }}}}"
        )

        apply_transform_snippet(module, transform_snippet)

    def _post_gpu_tensor_core_mapping_transformations(
        self, schedule: Schedule, module: Module
    ) -> None:
        transform_snippet = (
            "module attributes {transform.with_named_sequence} {"
            "transform.named_sequence @__transform_main(%arg0: !transform.any_op{transform.readonly}) {"
            '%gpu_func = transform.structured.match ops{["gpu.launch"]} in %arg0 : (!transform.any_op) -> !transform.any_op\n'
            "transform.apply_patterns to %gpu_func {\n"
            "    transform.apply_patterns.gpu.unroll_vectors_subgroup_mma [16, 16, 16]\n"
            "    transform.apply_patterns.gpu.gpu_rewrite_patterns\n"
            "    transform.apply_patterns.gpu.eliminate_barriers\n"
            "} : !transform.any_op \n"
            "transform.apply_conversion_patterns to %gpu_func {\n"
            "    transform.apply_conversion_patterns.gpu.gpu_wmma_to_nvvm\n"
            "    transform.apply_conversion_patterns.gpu.gpu_subgroup_reduce_to_nvvm\n"
            "    transform.apply_conversion_patterns.gpu.gpu_to_nvvm\n"
            "} with type_converter {\n"
            "    transform.apply_conversion_patterns.memref.memref_to_llvm_type_converter\n"
            '} {legal_dialects = ["llvm", "nvvm"], partial_conversion} : !transform.any_op \n'
            "transform.yield }}"
        )

        apply_transform_snippet(module, transform_snippet)

    def finalize(self, module: Module, schedule: Schedule) -> None:
        pipeline: MlirPassPipeline = MlirPassPipeline()
        pipeline.add(
            BuiltinPipelinePass("loop-invariant-code-motion, canonicalize, cse")
        )
        pipeline.add(BuiltinPipelinePass("canonicalize, cse"))
        pipeline.add(HoistAccumulatorFromKReductionLoopPass())
        pipeline.add(BuiltinPipelinePass("canonicalize, cse"))
        pipeline.add(
            BuiltinPipelinePass(
                "convert-linalg-to-loops, "
                "fold-memref-alias-ops, "
                "canonicalize, cse, "
                "convert-vector-to-gpu{use-nvgpu=false}, "
                "canonicalize, cse, gpu-launch-sink-index-computations"
            )
        )

        pipeline.add(EnsureGemmArgOrderPass())
        pipeline.add(BuiltinPipelinePass("gpu-kernel-outlining, canonicalize, cse"))
        pipeline.add(AssumeMemrefAlignmentPass())

        if schedule.use_shared_memory == 2:
            pipeline.add(PipelineSharedMemoryCopiesPass(depth=1, peel_epilogue=True))

        pipeline.add(PromoteWorkgroupAllocsToGlobalsPass())

        pipeline.add(BuiltinPipelinePass("convert-scf-to-cf, canonicalize, cse"))

        pipeline.add(
            BuiltinPipelinePass(
                f"nvvm-attach-target{{chip={Config.current().gpu.nvvm_chip} features={Config.current().gpu.nvvm_features} O=3}}, "
                f"gpu-lower-to-nvvm-pipeline{{opt-level=3 cubin-features={Config.current().gpu.nvvm_features} "
                f"cubin-chip={Config.current().gpu.nvvm_chip} kernel-bare-ptr-calling-convention cubin-format=isa}}"
            )
        )
        pipeline.run(module)
