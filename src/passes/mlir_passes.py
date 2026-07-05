from abc import ABC, abstractmethod
from typing import Callable, Generator

from mlir.ir import (
    Context,
    Module,
    Operation,
)
from mlir.passmanager import PassManager


class MlirPass:
    def apply(self, module: Module) -> None:
        self.run_on_module(module)

    def apply_from_string(self, mlir_module: str) -> str:
        with Context():
            module = Module.parse(mlir_module)
            self.run_on_module(module)
            return str(module)

    def run_on_module(self, module: Module) -> None:
        raise NotImplementedError

    @staticmethod
    def walk_operations(root_operation: Operation) -> Generator[Operation, None, None]:
        yield root_operation
        for region in root_operation.regions:
            for block in region.blocks:
                for nested_op in block.operations:
                    yield from MlirPass.walk_operations(nested_op)

    @staticmethod
    def collect_matching_operations(
        root_operation: Operation,
        predicate: Callable[[Operation], bool],
    ) -> list[Operation]:
        return [op for op in MlirPass.walk_operations(root_operation) if predicate(op)]


class MlirModulePass(MlirPass, ABC):
    @abstractmethod
    def run_on_module(self, module: Module) -> None: ...


class BuiltinPipelinePass(MlirPass):
    def __init__(self, pipeline_string: str):
        self.pipeline_string: str = pipeline_string

    def run_on_module(self, module: Module) -> None:
        PassManager.parse(f"builtin.module({self.pipeline_string})").run(
            module.operation
        )


class MlirPassPipeline:
    def __init__(self):
        self._passes: list[MlirPass] = []

    def add(self, mlir_pass: MlirPass) -> "MlirPassPipeline":
        self._passes.append(mlir_pass)
        return self

    def run(self, module: Module) -> None:
        for mlir_pass in self._passes:
            mlir_pass.apply(module)

    def run_from_string(self, mlir_module: str) -> str:
        with Context():
            module = Module.parse(mlir_module)
            self.run(module)
            return str(module)

    @property
    def passes(self) -> list[MlirPass]:
        return list(self._passes)
