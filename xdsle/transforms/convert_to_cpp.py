"""
Convert arith and func dialects to C++ code representation.

This module provides transformations to convert arith and func dialect operations
to C++ code that can be compiled and executed.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import arith, func, vector
from xdsl.dialects.builtin import (
    Float32Type,
    Float64Type,
    FloatAttr,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    StringAttr,
    VectorType,
    _FloatType,
)
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.printer import Printer
from xdsl.traits import IsolatedFromAbove


@dataclass(frozen=True)
class CppEmitterConfig:
    """Configuration for C++ code generation."""

    indent_size: int = 2
    namespace: str | None = None


class CppCodeBuilder(Printer):
    """Helper class to build C++ code strings."""

    def __init__(self, config: CppEmitterConfig = CppEmitterConfig()):
        self.config = config
        self.indent_level = 0
        self.lines: list[str] = []
        self.value_names: dict[SSAValue, str] = {}
        self.next_value_id = 0
        super().__init__()

    def indent(self) -> str:
        return " " * (self.indent_level * self.config.indent_size)

    def add_line(self, line: str = "") -> None:
        if line:
            self.lines.append(f"{self.indent()}{line}")
        else:
            self.lines.append("")

    def increase_indent(self) -> None:
        self.indent_level += 1

    def decrease_indent(self) -> None:
        self.indent_level -= 1

    def get_value_name(self, value: SSAValue) -> str:
        if value.name_hint:
            return self.get_ssa_name(value)
        else:
            return "var_" + self.get_ssa_name(value)

    def get_cpp_type(self, builtin_type: Attribute) -> str:
        """Convert xDSL type to C++ type."""
        if isinstance(builtin_type, VectorType):
            # Handle vector types by using our custom Vector class
            element_type = builtin_type.get_element_type()
            element_cpp_type = self.get_cpp_type(element_type)
            shape_dims = builtin_type.shape.data
            if len(shape_dims) == 1:
                return f"Vector<{element_cpp_type}, {shape_dims[0].data}>"
            else:
                # For multi-dimensional vectors, create nested Vector types
                shape_str = ", ".join(str(dim.data) for dim in shape_dims)
                return f"Vector<{element_cpp_type}, {shape_str}>"
        elif isinstance(builtin_type, IntegerType):
            prefix = "u" if builtin_type.unsigned else ""
            if builtin_type.bitwidth == 1:
                return "bool"
            else:
                return f"{prefix}int{builtin_type.bitwidth}_t"
        elif isinstance(builtin_type, _FloatType):
            if isinstance(builtin_type, Float32Type):
                return "float"
            elif isinstance(builtin_type, Float64Type):
                return "double"
            else:
                raise NotImplementedError(f"Unsupported float type: {builtin_type}")
        else:
            return "auto"

    def get_code(self) -> str:
        """Get the generated C++ code."""
        return "\n".join(self.lines)


class ArithToCppConverter:
    """Convert arith operations to C++ code using direct traversal."""

    def __init__(self, builder: CppCodeBuilder, converter: CppConverter):
        self.builder = builder
        self.converter = converter

    def convert_constant(self, op: arith.ConstantOp) -> None:
        """Convert arith.constant to C++ variable declaration."""
        var_name = self.builder.get_value_name(op.result)
        cpp_type = self.builder.get_cpp_type(op.result.type)

        if isinstance(op.value, IntegerAttr):
            value = op.value.value.data
            self.builder.add_line(f"constexpr {cpp_type} {var_name}{{{value}}};")
        elif isinstance(op.value, FloatAttr):
            value = op.value.value.data

            print("value: ", value, op.value.value.data)
            print(op.value.value.data.hex())
            print(type(op.value.value))
            print(type(op.value.value.data))
            self.builder.add_line(f"constexpr {cpp_type} {var_name}{{{value.hex()}}};")
        else:
            raise NotImplementedError(f"Unsupported constant type: {op.value}")

    def convert_arith_op(
        self,
        op: arith.SignlessIntegerBinaryOperation
        | arith.FloatingPointLikeBinaryOperation,
        operator: str,
    ) -> None:
        """Convert arith.addi, arith.muli, etc. to C++ operator."""
        lhs_name = self.builder.get_value_name(op.lhs)
        rhs_name = self.builder.get_value_name(op.rhs)
        result_name = self.builder.get_value_name(op.result)
        rhs_type = self.builder.get_cpp_type(op.rhs.type)
        cpp_type = self.builder.get_cpp_type(op.result.type)

        if isinstance(op, (arith.DivUIOp,)):
            self.builder.add_line(
                f"constexpr {cpp_type} {result_name} = {lhs_name} {operator} "
                f"static_cast<std::make_unsigned_t<{rhs_type}>>({rhs_name});"
            )
        else:
            self.builder.add_line(
                f"constexpr {cpp_type} {result_name} = {lhs_name} {operator} {rhs_name};"
            )

    def convert_cmpi(self, op: arith.CmpiOp) -> None:
        """Convert arith.cmpi to C++ comparison."""
        lhs_name = self.builder.get_value_name(op.lhs)
        rhs_name = self.builder.get_value_name(op.rhs)
        result_name = self.builder.get_value_name(op.result)

        # Map predicate to C++ operator
        predicate = op.predicate.value.data
        cmp_map = {
            0: "==",  # eq
            1: "!=",  # ne
            2: "<",  # slt
            3: "<=",  # sle
            4: ">",  # sgt
            5: ">=",  # sge
            6: "<",  # ult (using static_cast for unsigned comparison)
            7: "<=",  # ule
            8: ">",  # ugt
            9: ">=",  # uge
        }

        op_str = cmp_map.get(predicate, "==")
        if predicate >= 6:  # unsigned comparisons
            # For unsigned comparisons, we cast to unsigned types
            lhs_cpp_type = self.builder.get_cpp_type(op.lhs.type)
            self.builder.add_line(
                f"constexpr bool {result_name} = static_cast<std::make_unsigned_t<{lhs_cpp_type}>>({lhs_name})"
                f" {op_str} static_cast<std::make_unsigned_t<{lhs_cpp_type}>>({rhs_name});"
            )
        else:
            self.builder.add_line(
                f"constexpr bool {result_name} = {lhs_name} {op_str} {rhs_name};"
            )

    def convert_operation(self, op: Operation) -> None:
        """Dispatch operation to appropriate converter method."""
        if isinstance(op, arith.ConstantOp):
            self.convert_constant(op)
        elif isinstance(op, (arith.AddiOp, arith.AddfOp)):
            self.convert_arith_op(op, "+")
        elif isinstance(op, (arith.SubiOp, arith.SubfOp)):
            self.convert_arith_op(op, "-")
        elif isinstance(op, (arith.MuliOp, arith.MulfOp)):
            self.convert_arith_op(op, "*")
        elif isinstance(op, (arith.DivSIOp, arith.DivUIOp, arith.DivfOp)):
            self.convert_arith_op(op, "/")
        elif isinstance(op, arith.CmpiOp):
            self.convert_cmpi(op=op)
        else:
            raise NotImplementedError(f"Unsupported arith operation: {op}")


class FuncToCppConverter:
    """Convert func operations to C++ code using direct traversal."""

    def __init__(self, builder: CppCodeBuilder, converter: CppConverter):
        self.builder = builder
        self.converter = converter

    def convert_func(self, op: func.FuncOp) -> None:
        """Convert func.func to C++ function."""
        func_name = op.sym_name.data
        func_type = op.function_type
        return_types = func_type.outputs

        # Generate return type
        if len(return_types) == 0:
            return_type = "void"
        elif len(return_types) == 1:
            return_type = self.builder.get_cpp_type(next(iter(return_types)))
        else:
            return_type = (
                "std::tuple<"
                + ", ".join(self.builder.get_cpp_type(t) for t in return_types)
                + ">"
            )

        # Generate parameter list
        params: list[str] = []
        for i, arg in enumerate(op.body.blocks[0].args):
            arg_name = f"arg_{i}"
            self.builder.value_names[arg] = arg_name
            param_type = self.builder.get_cpp_type(arg.type)
            params.append(f"{param_type} {arg_name}")

        param_list = ", ".join(params)

        # Function declaration
        self.builder.add_line(f"{return_type} {func_name}({param_list}) {{")
        self.builder.increase_indent()

        # Process the function body using direct traversal
        for block in op.body.blocks:
            for nested_op in block.ops:
                self.converter.convert_operation(nested_op)

        self.builder.decrease_indent()
        self.builder.add_line("}")

    def convert_return(self, op: func.ReturnOp) -> None:
        """Convert func.return to C++ return statement."""
        operands = op.operands

        if len(operands) == 0:
            self.builder.add_line("return;")
        elif len(operands) == 1:
            value_name = self.builder.get_value_name(operands[0])
            self.builder.add_line(f"return {value_name};")
        else:
            # Multiple return values - return as tuple
            value_names = [self.builder.get_value_name(operand) for operand in operands]
            self.builder.add_line(f"return std::make_tuple({', '.join(value_names)});")

    def convert_operation(self, op: Operation) -> None:
        """Dispatch operation to appropriate converter method."""
        if isinstance(op, func.FuncOp):
            self.convert_func(op)
        elif isinstance(op, func.ReturnOp):
            self.convert_return(op)
        else:
            raise NotImplementedError(f"Unsupported func operation: {op}")


class VectorToCppConverter:
    """Convert vector operations to C++ code using direct traversal."""

    def __init__(self, builder: CppCodeBuilder, converter: CppConverter):
        self.builder = builder
        self.converter = converter

    def convert_broadcast(self, op: vector.BroadcastOp) -> None:
        """Convert vector.broadcast to C++ broadcast operation."""
        source_name = self.builder.get_value_name(op.source)
        result_name = self.builder.get_value_name(op.vector)
        result_type = self.builder.get_cpp_type(op.vector.type)

        # For broadcasting, we need to create a vector with the broadcasted value
        self.builder.add_line(
            f"constexpr {result_type} {result_name} = vector::broadcast<{result_type}>({source_name});"
        )

    def convert_extract_element(self, op: vector.ExtractElementOp) -> None:
        """Convert vector.extractelement to C++ element access."""
        vector_name = self.builder.get_value_name(op.vector)
        result_name = self.builder.get_value_name(op.result)
        result_type = self.builder.get_cpp_type(op.result.type)

        # Handle position - it might be a constant or a value
        if op.position is not None:
            position_name = self.builder.get_value_name(op.position)
        else:
            position_name = "0"  # Default to first element if no position

        self.builder.add_line(
            f"constexpr {result_type} {result_name} = {vector_name}[{position_name}];"
        )

    def convert_insert_element(self, op: vector.InsertElementOp) -> None:
        """Convert vector.insertelement to C++ element assignment."""
        dest_name = self.builder.get_value_name(op.dest)
        source_name = self.builder.get_value_name(op.source)
        result_name = self.builder.get_value_name(op.result)
        result_type = self.builder.get_cpp_type(op.result.type)

        # Handle position - it might be a constant or a value
        if op.position is not None:
            position_name = self.builder.get_value_name(op.position)
        else:
            position_name = "0"  # Default to first element if no position

        self.builder.add_line(
            f"constexpr {result_type} {result_name} = "
            f"{dest_name}.insertelement({source_name}, {position_name});"
        )

    def convert_vector_binary_op(self, op: Operation, operator: str) -> None:
        """Convert vector binary operations to C++ element-wise operations."""
        print("Converting vector binary operation:", op)
        lhs_name = self.builder.get_value_name(op.operands[0])
        rhs_name = self.builder.get_value_name(op.operands[1])
        result_name = self.builder.get_value_name(op.results[0])
        result_type = self.builder.get_cpp_type(op.results[0].type)

        self.builder.add_line(f"{result_type} {result_name};")
        self.builder.add_line(
            f"for (size_t i = 0; i < {result_type}::shape[0]; ++i) {{"
        )
        self.builder.increase_indent()
        self.builder.add_line(
            f"{result_name}[i] = {lhs_name}[i] {operator} {rhs_name}[i];"
        )
        self.builder.decrease_indent()
        self.builder.add_line("}")

    def convert_operation(self, op: Operation) -> None:
        if isinstance(op, vector.BroadcastOp):
            self.convert_broadcast(op)
        elif isinstance(op, vector.ExtractElementOp):
            self.convert_extract_element(op)
        elif isinstance(op, vector.InsertElementOp):
            self.convert_insert_element(op)
        else:
            raise NotImplementedError(f"Unsupported vector operation: {op}")


class CppConverter:
    """Convert arith and func operations to C++ code using direct traversal."""

    def __init__(self, builder: CppCodeBuilder):
        self.builder = builder
        self.arith_converter = ArithToCppConverter(builder, self)
        self.func_converter = FuncToCppConverter(builder, self)
        self.vector_converter = VectorToCppConverter(builder, self)

    def convert_operation(self, op: Operation) -> None:
        """Dispatch operation to appropriate converter method."""
        scope = bool(op.get_traits_of_type(IsolatedFromAbove))
        if scope:
            self.builder.enter_scope()
        # print(op)
        dialect_name = op.name.split(".")[0]
        if dialect_name == "arith":
            self.arith_converter.convert_operation(op)
        elif dialect_name == "func":
            self.func_converter.convert_operation(op)
        elif dialect_name == "vector":
            self.vector_converter.convert_operation(op)
        else:
            # # Skip unknown operations
            # self.builder.add_line(f"/* Unsupported operation: {op.name} */")
            raise NotImplementedError(f"Unsupported dialect: {dialect_name}, op: {op}")
        if op.attributes.get("cpp_attachment", None):
            assert isinstance(op.attributes["cpp_attachment"], StringAttr)
            self.builder.add_line(op.attributes["cpp_attachment"].data)
        if scope:
            self.builder.exit_scope()


@dataclass(frozen=True)
class ConvertToCpp(ModulePass):
    """
    Convert arith and func dialect operations to equivalent C++ code.

    This pass transforms operations from the arith and func dialects into
    C++ code that represents the same computation. The generated C++ code
    uses standard C++ types and operators.
    """

    name = "convert-to-cpp"
    config: CppEmitterConfig = CppEmitterConfig()

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        builder = CppCodeBuilder(self.config)
        converter = CppConverter(builder)

        # Add includes
        builder.add_line('#include "xte/util/type_traits.hpp"')
        builder.add_line('#include "static_checks.hpp"')
        builder.add_line('#include "dialects/vector.hpp"')
        builder.add_line("")

        # Add namespace
        if self.config.namespace:
            builder.add_line(f"namespace {self.config.namespace} {{")
            builder.increase_indent()
            builder.add_line("")

        # Process all operations in the module using direct traversal
        for module_op in op.body.blocks[0].ops:
            converter.convert_operation(module_op)

        # Close namespace
        if self.config.namespace:
            builder.decrease_indent()
            builder.add_line("}")
            builder.add_line("")

        # # Add main function if there's a function named 'main'
        # has_main = any(
        #     isinstance(module_op, func.FuncOp) and module_op.sym_name.data == "main"
        #     for module_op in op.body.blocks[0].ops
        # )

        # if has_main:
        #     builder.add_line("int main() {")
        #     builder.increase_indent()
        #     builder.add_line(f"{self.config.namespace}::main();")
        #     builder.add_line("return 0;")
        #     builder.decrease_indent()
        #     builder.add_line("}")

        # Store the generated code as an attribute on the module for testing
        generated_code = builder.get_code()
        op.attributes["generated_cpp"] = StringAttr(generated_code)


def get_convert_to_cpp():
    return ConvertToCpp
