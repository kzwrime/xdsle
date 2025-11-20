# 查找 GoogleTest 包
find_package(GTest REQUIRED)

# 如果找不到，尝试使用 pkg-config（Linux/macOS）
if(NOT GTest_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GTEST REQUIRED gtest)
    pkg_check_modules(GTEST_MAIN REQUIRED gtest_main)
endif()

# 如果还是找不到，提供明确的提示
if(NOT GTest_FOUND AND NOT GTEST_FOUND)
    message(FATAL_ERROR "GoogleTest not found! Please install googletest")
endif()

# 创建测试可执行文件
add_executable(xdsle_tests
    c++/dialects/test_memref.cpp
    c++/dialects/test_vector.cpp
)

# 链接库
if(GTest_FOUND)
    # 使用 find_package 找到的情况
    target_link_libraries(xdsle_tests 
        # xdsle
        GTest::gtest
        GTest::gtest_main
    )
elseif(GTEST_FOUND)
    # 使用 pkg-config 找到的情况
    target_link_libraries(xdsle_tests 
        # xdsle
        ${GTEST_LIBRARIES}
        ${GTEST_MAIN_LIBRARIES}
    )
    target_include_directories(xdsle_tests PRIVATE ${GTEST_INCLUDE_DIRS})
endif()

# 添加编译定义（如果需要）
target_compile_definitions(xdsle_tests PRIVATE GTEST_HAS_PTHREAD=1)

# 设置测试属性
set_target_properties(xdsle_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests
)

# 注册测试
if(GTest_FOUND)
    # 使用现代 GTest 集成
    include(GoogleTest)
    gtest_discover_tests(xdsle_tests
        EXTRA_ARGS --gtest_output=xml:${CMAKE_BINARY_DIR}/test_results.xml
    )
else()
    # 传统方式添加测试
    add_test(NAME xdsle_tests COMMAND xdsle_tests)
endif()

# 添加测试目标以便于运行
add_custom_target(run_tests
    COMMAND ${CMAKE_BINARY_DIR}/tests/xdsle_tests
    DEPENDS xdsle_tests
    COMMENT "Running unit tests..."
)
