from dataclasses import dataclass

from mlir.dialects.transform import interpreter
from mlir.ir import Module

from passes.mlir_passes import MlirModulePass


@dataclass(frozen=True)
class PipelineSharedMemoryCopiesOptions:
    depth: int = 2
    peel_epilogue: bool = False
    propagate_failures: bool = False


class PipelineSharedMemoryCopiesPass(MlirModulePass):
    def __init__(
        self,
        depth: int = 2,
        peel_epilogue: bool = False,
        propagate_failures: bool = False,
    ):
        if depth < 1:
            raise ValueError("Pipeline depth must be at least 1")
        self.options = PipelineSharedMemoryCopiesOptions(
            depth=depth,
            peel_epilogue=peel_epilogue,
            propagate_failures=propagate_failures,
        )

    def run_on_module(self, module: Module) -> None:
        if not self._module_has_scf_for(module):
            return

        transform_module = Module.parse(self.transform_snippet, module.context)
        interpreter.apply_named_sequence(
            module, transform_module.body.operations[0], transform_module
        )

    @property
    def transform_snippet(self) -> str:
        failure_mode = "propagate" if self.options.propagate_failures else "suppress"
        optional_attributes = [f"depth = {self.options.depth} : i64"]
        if self.options.peel_epilogue:
            optional_attributes.append("peel_epilogue")
        attribute_text = "{" + ", ".join(optional_attributes) + "}"

        return (
            "module attributes {transform.with_named_sequence} {\n"
            "  transform.named_sequence @__transform_main(%root: !transform.any_op{transform.readonly}) {\n"
            '    %loops = transform.structured.match ops{["scf.for"]} in %root : (!transform.any_op) -> !transform.any_op\n'
            "    %pipelined = transform.nvgpu.pipeline_shared_memory_copies "
            f"failures({failure_mode}) %loops {attribute_text} "
            ": (!transform.any_op) -> !transform.any_op\n"
            "    transform.yield\n"
            "  }\n"
            "}\n"
        )

    def _module_has_scf_for(self, module: Module) -> bool:
        return any(
            operation.name == "scf.for"
            for operation in self.walk_operations(module.operation)
        )
