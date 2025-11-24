"""
Tests for the arith and func to C++ conversion pass.

This module contains comprehensive tests for converting arith and func dialect
operations to equivalent C++ code.
"""

import os
import subprocess

import pytest
from xdsl.context import Context
from xdsl.dialects import arith, func
from xdsl.dialects.builtin import (
    FloatAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    f32,
    f64,
    i32,
    i64,
)
from xdsl.ir import Block, Operation, Region

from xdsle.transforms.convert_to_cpp import (
    ConvertToCpp,
    CppEmitterConfig,
)


class TestArithConversions:
    """Test conversion of arith dialect operations to C++."""

    # example float creation
    # f3 = FloatAttr(3.0, Float32Type())

    def test_basic(self):
        expect_code_list: dict[Operation, tuple[str, str]] = dict()

        c_i32_c33_x = arith.ConstantOp(IntegerAttr(33, i32))
        c_i32_c33_x.result.name_hint = "c_i32_c33_x"
        expect_code_list[c_i32_c33_x] = (
            "constexpr int32_t c_i32_c33_x{33};",
            "static_assert(c_i32_c33_x == 33);",
        )
        c_i32_cn3_x = arith.ConstantOp(IntegerAttr(-3, i32))
        c_i32_cn3_x.result.name_hint = "c_i32_cn3_x"
        expect_code_list[c_i32_cn3_x] = (
            "constexpr int32_t c_i32_cn3_x{-3};",
            "static_assert(c_i32_cn3_x == -3);",
        )
        c_i64_c44_x = arith.ConstantOp(IntegerAttr(44, i64))
        c_i64_c44_x.result.name_hint = "c_i64_c44_x"
        expect_code_list[c_i64_c44_x] = (
            "constexpr int64_t c_i64_c44_x{44};",
            "static_assert(c_i64_c44_x == 44);",
        )
        c_i32_addi_c33_c33_x = arith.AddiOp(c_i32_c33_x, c_i32_c33_x)
        c_i32_addi_c33_c33_x.result.name_hint = "c_i32_addi_c33_c33_x"
        expect_code_list[c_i32_addi_c33_c33_x] = (
            "constexpr int32_t c_i32_addi_c33_c33_x = c_i32_c33_x + c_i32_c33_x;",
            "static_assert(c_i32_addi_c33_c33_x == 66);",
        )
        c_i32_subi_c33_c33_x = arith.SubiOp(c_i32_c33_x, c_i32_c33_x)
        c_i32_subi_c33_c33_x.result.name_hint = "c_i32_subi_c33_c33_x"
        expect_code_list[c_i32_subi_c33_c33_x] = (
            "constexpr int32_t c_i32_subi_c33_c33_x = c_i32_c33_x - c_i32_c33_x;",
            "static_assert(c_i32_subi_c33_c33_x == 0);",
        )
        c_i32_muli_c33_c33_x = arith.MuliOp(c_i32_c33_x, c_i32_c33_x)
        c_i32_muli_c33_c33_x.result.name_hint = "c_i32_muli_c33_c33_x"
        expect_code_list[c_i32_muli_c33_c33_x] = (
            "constexpr int32_t c_i32_muli_c33_c33_x = c_i32_c33_x * c_i32_c33_x;",
            "static_assert(c_i32_muli_c33_c33_x == 1089);",
        )
        c_i32_divsi_c33_cn3_x = arith.DivSIOp(c_i32_c33_x, c_i32_cn3_x)
        c_i32_divsi_c33_cn3_x.result.name_hint = "c_i32_divsi_c33_cn3_x"
        expect_code_list[c_i32_divsi_c33_cn3_x] = (
            "constexpr int32_t c_i32_divsi_c33_cn3_x = c_i32_c33_x / c_i32_cn3_x;",
            "static_assert(c_i32_divsi_c33_cn3_x == -11);",
        )
        c_i32_divui_c33_cn3_x = arith.DivUIOp(c_i32_c33_x, c_i32_cn3_x)
        c_i32_divui_c33_cn3_x.result.name_hint = "c_i32_divui_c33_cn3_x"
        expect_code_list[c_i32_divui_c33_cn3_x] = (
            "constexpr int32_t c_i32_divui_c33_cn3_x = c_i32_c33_x / static_cast<std::make_unsigned_t<int32_t>>(c_i32_cn3_x);",
            "static_assert(c_i32_divui_c33_cn3_x == 0);",
        )

        # Adding float constants and operations
        c_f32_c11_x = arith.ConstantOp(FloatAttr(1.1, f32))
        c_f32_c11_x.result.name_hint = "c_f32_c11_x"
        expect_code_list[c_f32_c11_x] = (
            "constexpr float c_f32_c11_x{0x1.19999a0000000p+0};",
            "static_assert(c_f32_c11_x == 1.1f);",
        )
        c_f32_c22_x = arith.ConstantOp(FloatAttr(2.2, f32))
        c_f32_c22_x.result.name_hint = "c_f32_c22_x"
        expect_code_list[c_f32_c22_x] = (
            "constexpr float c_f32_c22_x{0x1.19999a0000000p+1};",
            "static_assert(c_f32_c22_x == 2.2f);",
        )
        c_f64_c33_x = arith.ConstantOp(FloatAttr(3.3, f64))
        c_f64_c33_x.result.name_hint = "c_f64_c33_x"
        expect_code_list[c_f64_c33_x] = (
            "constexpr double c_f64_c33_x{0x1.a666666666666p+1};",
            "static_assert(c_f64_c33_x == 3.3);",
        )
        c_f32_addf_c11_c22_x = arith.AddfOp(c_f32_c11_x, c_f32_c22_x)
        c_f32_addf_c11_c22_x.result.name_hint = "c_f32_addf_c11_c22_x"
        expect_code_list[c_f32_addf_c11_c22_x] = (
            "constexpr float c_f32_addf_c11_c22_x = c_f32_c11_x + c_f32_c22_x;",
            "static_assert(((c_f32_addf_c11_c22_x - 3.3f) < 1e-6f) && ((c_f32_addf_c11_c22_x - 3.3f) > -1e-6f));",
        )
        c_f32_subf_c11_c22_x = arith.SubfOp(c_f32_c11_x, c_f32_c22_x)
        c_f32_subf_c11_c22_x.result.name_hint = "c_f32_subf_c11_c22_x"
        expect_code_list[c_f32_subf_c11_c22_x] = (
            "constexpr float c_f32_subf_c11_c22_x = c_f32_c11_x - c_f32_c22_x;",
            "static_assert(((c_f32_subf_c11_c22_x - -1.1f) < 1e-6f) && ((c_f32_subf_c11_c22_x - -1.1f) > -1e-6f));",
        )
        c_f32_mulf_c11_c22_x = arith.MulfOp(c_f32_c11_x, c_f32_c22_x)
        c_f32_mulf_c11_c22_x.result.name_hint = "c_f32_mulf_c11_c22_x"
        expect_code_list[c_f32_mulf_c11_c22_x] = (
            "constexpr float c_f32_mulf_c11_c22_x = c_f32_c11_x * c_f32_c22_x;",
            "static_assert(((c_f32_mulf_c11_c22_x - 2.42f) < 1e-6f) && ((c_f32_mulf_c11_c22_x - 2.42f) > -1e-6f));",
        )
        c_f32_divf_c11_c22_x = arith.DivfOp(c_f32_c11_x, c_f32_c22_x)
        c_f32_divf_c11_c22_x.result.name_hint = "c_f32_divf_c11_c22_x"
        expect_code_list[c_f32_divf_c11_c22_x] = (
            "constexpr float c_f32_divf_c11_c22_x = c_f32_c11_x / c_f32_c22_x;",
            "static_assert(((c_f32_divf_c11_c22_x - 0.5f) < 1e-6f) && ((c_f32_divf_c11_c22_x - 0.5f) > -1e-6f));",
        )

        for op, (_, expected_assert) in expect_code_list.items():
            op.attributes["cpp_attachment"] = StringAttr(expected_assert)

        func_ret_0 = arith.ConstantOp(IntegerAttr(0, i32))
        func_ret = func.ReturnOp(func_ret_0)

        ctx = Context()

        block = Block(arg_types=[])
        block.add_ops(list(expect_code_list.keys()) + [func_ret_0, func_ret])
        func_op = func.FuncOp.from_region("main", [], [i32], Region([block]))
        module = ModuleOp([func_op])

        print(module)

        config = CppEmitterConfig(namespace=None)
        pass_ = ConvertToCpp(config)
        pass_.apply(ctx, module)

        generated_cpp_attr = module.attributes["generated_cpp"]
        assert isinstance(generated_cpp_attr, StringAttr)
        generated_code: str = generated_cpp_attr.data

        print(generated_code)
        for op, (expected_decl, _) in expect_code_list.items():
            print("expected_decl: ", expected_decl)
            assert expected_decl in generated_code, (
                f'Declaration for "{expected_decl}" not found.\nop={op}'
            )

        # Generate and compile the C++ code
        current_file_path = os.path.dirname(os.path.abspath(__file__))
        build_dir = os.path.join(
            current_file_path, "..", "..", "build", "test", "generate"
        )
        os.makedirs(build_dir, exist_ok=True)

        # Create the C++ file
        cpp_file_path = os.path.join(build_dir, "test_basic_main.cpp")
        with open(cpp_file_path, "w") as f:
            f.write(generated_code)

        # Compile the C++ code
        include_path = os.path.join(current_file_path, "..", "..", "include")
        executable_path = os.path.join(build_dir, "test_basic_main.out")

        compile_command = [
            "g++",
            "-std=c++17",
            "-I",
            include_path,
            "-o",
            executable_path,
            cpp_file_path,
        ]

        try:
            result = subprocess.run(
                compile_command, capture_output=True, text=True, check=True
            )
            assert result.returncode == 0, (
                f"Compilation returned non-zero exit code: {result.returncode}"
            )
            print(f"Compilation successful. Executable created at: {executable_path}")
        except subprocess.CalledProcessError as e:
            pytest.fail(f"Compilation failed with error:\n{e.stderr}")

        try:
            run_result = subprocess.run(
                [executable_path], capture_output=True, text=True, check=True
            )
            assert run_result.returncode == 0, (
                f"Executable returned non-zero exit code: {run_result.returncode}"
            )
            print("Execution successful. Return code is 0.")
        except subprocess.CalledProcessError as e:
            pytest.fail(f"Execution failed with error:\n{e.stderr}")
