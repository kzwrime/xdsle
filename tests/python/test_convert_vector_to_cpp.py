#!/usr/bin/env python3

"""
Test script for vector dialect lowering to C++.
"""

import os
import subprocess

import pytest
from xdsl.context import Context
from xdsl.dialects import arith, func, vector
from xdsl.dialects.builtin import (
    FloatAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    VectorType,
    f32,
    i32,
)
from xdsl.ir import Block, Operation, Region

from xdsle.transforms.convert_to_cpp import ConvertToCpp, CppEmitterConfig


def test_basic():
    expect_code_list: dict[Operation, tuple[str, str]] = dict()

    # Create vector type
    vec_type_4 = VectorType(f32, [4])

    # Create a constant
    const_2 = arith.ConstantOp(FloatAttr(2.0, f32))
    const_2.result.name_hint = "const_float_val2"
    expect_code_list[const_2] = (
        "constexpr float const_float_val2{0x1.0000000000000p+1};",
        "static_assert(is_close(const_float_val2, 2.0f));",
    )

    # Broadcast scalar to vector
    broadcast = vector.BroadcastOp(const_2.result, vec_type_4)
    broadcast.vector.name_hint = "broadcast_vec"
    expect_code_list[broadcast] = (
        "constexpr Vector<float, 4> broadcast_vec = vector::broadcast<Vector<float, 4>>(const_float_val2);",
        "static_assert(is_close(broadcast_vec[0], 2.0f)); "
        "static_assert(is_close(broadcast_vec[1], 2.0f)); "
        "static_assert(is_close(broadcast_vec[2], 2.0f)); "
        "static_assert(is_close(broadcast_vec[3], 2.0f));",
    )

    # Create index constant
    index_v0 = arith.ConstantOp(IntegerAttr(0, i32))
    index_v0.result.name_hint = "index_v0"
    expect_code_list[index_v0] = (
        "constexpr int32_t index_v0{0};",
        "static_assert(index_v0 == 0);",
    )

    # Create a vector for extract element operation
    vec_for_extract = vector.BroadcastOp(const_2.result, vec_type_4)
    vec_for_extract.vector.name_hint = "vec_for_extract"
    expect_code_list[vec_for_extract] = (
        "constexpr Vector<float, 4> vec_for_extract = vector::broadcast<Vector<float, 4>>(const_float_val2);",
        "static_assert(is_close(vec_for_extract[0], 2.0f)); "
        "static_assert(is_close(vec_for_extract[1], 2.0f)); "
        "static_assert(is_close(vec_for_extract[2], 2.0f)); "
        "static_assert(is_close(vec_for_extract[3], 2.0f));",
    )

    # Extract element from vector
    extract_elem = vector.ExtractElementOp(vec_for_extract, index_v0)
    extract_elem.result.name_hint = "extracted_elem"
    expect_code_list[extract_elem] = (
        "constexpr float extracted_elem = vec_for_extract[index_v0];",
        "static_assert(is_close(extracted_elem, 2.0f));",
    )

    # Create a vector for insert element operation
    vec_for_insert = vector.BroadcastOp(const_2, vec_type_4)
    vec_for_insert.vector.name_hint = "vec_for_insert"
    expect_code_list[vec_for_insert] = (
        "constexpr Vector<float, 4> vec_for_insert = vector::broadcast<Vector<float, 4>>(const_float_val2);",
        (
            "static_assert(is_close(vec_for_insert[0], 2.0f)); "
            "static_assert(is_close(vec_for_insert[1], 2.0f)); "
            "static_assert(is_close(vec_for_insert[2], 2.0f)); "
            "static_assert(is_close(vec_for_insert[3], 2.0f));"
        ),
    )

    # Insert new element into vector
    insert_elem = vector.InsertElementOp(extract_elem, vec_for_insert, index_v0)
    insert_elem.result.name_hint = "result_vec"
    expect_code_list[insert_elem] = (
        "constexpr Vector<float, 4> result_vec = vec_for_insert.insertelement(extracted_elem, index_v0);",
        "static_assert(is_close(result_vec[0], 2.0f));",
    )

    # Add expected assertions to operations
    for op, (_, expected_assert) in expect_code_list.items():
        op.attributes["cpp_attachment"] = StringAttr(expected_assert)

    # Create function return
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
    build_dir = os.path.join(current_file_path, "..", "..", "build", "test", "generate")
    os.makedirs(build_dir, exist_ok=True)

    # Create the C++ file
    cpp_file_path = os.path.join(build_dir, "test_vector_basic_main.cpp")
    with open(cpp_file_path, "w") as f:
        f.write(generated_code)

    # Compile the C++ code
    include_path = os.path.join(current_file_path, "..", "..", "include")
    executable_path = os.path.join(build_dir, "test_vector_basic_main.out")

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
