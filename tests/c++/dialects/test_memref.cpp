#include <array>
#include <gtest/gtest.h>
#include <vector>

#include "dialects/memref.hpp"
#include "xte/layout.hpp"
#include "xte/util/print.hpp"

using namespace xte;

// Test fixture for Memref tests
class MemrefTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Set up common test data
    int_data_1d = { 1, 2, 3, 4, 5 };
    int_data_2d = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    float_data_1d = { 1.0f, 2.0f, 3.0f, 4.0f };
  }

  std::vector<int> int_data_1d;
  std::vector<int> int_data_2d;
  std::vector<float> float_data_1d;
};

// Test basic memref construction
TEST_F(MemrefTest, BasicConstructionDynamicShape) {
  using Shape = xte::tuple<int>;
  using Layout = xte::Layout<Shape>;

  int shapes[] = { 4, 3 };
  auto shape = make_shape(shapes[0], shapes[1]);
  auto memref = make_memref(shape, int_data_2d.data());

  printf("Shape: ");
  xte::println(memref.shape);
  printf("StridedLayout.stride: ");
  xte::println(memref.layout.stride);
  printf("StridedLayout.offset: ");
  xte::println(memref.layout.offset);

  // Test basic access to shape and layout
  EXPECT_EQ(xte::get<0>(memref.shape), shapes[0]);
  EXPECT_EQ(xte::get<1>(memref.shape), shapes[1]);
  EXPECT_EQ(xte::get<0>(memref.layout.stride), shapes[1]);

  static_assert(xte::get<1>(memref.layout.stride) == 1, "stride[-1] should be constexpr 1");
}

// Test basic memref construction
TEST_F(MemrefTest, BasicConstructionStaticShape) {
  using Shape = xte::tuple<int>;
  using Layout = xte::Layout<Shape>;

  constexpr int shape_0 = 4;
  constexpr int shape_1 = 3;
  auto shape = make_shape(Int<shape_0>{}, Int<shape_1>{});
  auto memref = make_memref(shape, int_data_2d.data());

  printf("Shape: ");
  xte::println(memref.shape);
  printf("StridedLayout.stride: ");
  xte::println(memref.layout.stride);
  printf("StridedLayout.offset: ");
  xte::println(memref.layout.offset);

  static_assert(xte::get<0>(memref.shape) == shape_0, "shape[0] should be constexpr 4");
  static_assert(xte::get<1>(memref.shape) == shape_1, "shape[1] should be constexpr 3");
  static_assert(xte::get<0>(memref.layout.stride) == shape_1, "stride[0] should be constexpr 3");
  static_assert(xte::get<1>(memref.layout.stride) == 1, "stride[-1] should be constexpr 1");
}

// Test operator[] with single coordinate - dynamic shape version
TEST_F(MemrefTest, OperatorBracketSingleCoordinateDynamicShapeDynamicCoord) {
  using Shape = xte::tuple<int>;
  using Layout = xte::Layout<Shape>;

  int shape_val = 5;
  auto shape = make_shape(shape_val);
  auto memref = make_memref(shape, int_data_1d.data());

  // Test indexing with various coordinate types
  auto coord0 = make_coord(0);
  auto coord2 = make_coord(2);
  auto coord4 = make_coord(4);

  EXPECT_EQ(memref[coord0], 1);
  EXPECT_EQ(memref[coord2], 3);
  EXPECT_EQ(memref[coord4], 5);

  // Test with integer coordinate
  EXPECT_EQ(memref[1], 2);
  EXPECT_EQ(memref[3], 4);

  // Test basic access to shape and layout
  EXPECT_EQ(xte::get<0>(memref.shape), shape_val);
  EXPECT_EQ(xte::get<0>(memref.layout.stride), 1);
}

// TEST_F(MemrefTest, OperatorBracketSingleCoordinateDynamicShapeStaticCoord) {

// Test operator() with multiple coordinates
TEST_F(MemrefTest, OperatorParenthesesMultipleDynamicCoordinatesDynamicShape) {
  using Shape = xte::tuple<int, int>;
  using Layout = xte::Layout<Shape>;

  int int_data_2d[3][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } };

  auto shape = make_shape(3, 4);
  auto layout = make_layout(shape);
  auto memref = make_memref(shape, &int_data_2d[0][0]);

  // Test with individual coordinates
  EXPECT_EQ(memref(0, 0), int_data_2d[0][0]);
  EXPECT_EQ(memref(0, 1), int_data_2d[0][1]);
  EXPECT_EQ(memref(0, 2), int_data_2d[0][2]);
  EXPECT_EQ(memref(0, 3), int_data_2d[0][3]);

  EXPECT_EQ(memref(1, 0), int_data_2d[1][0]);
  EXPECT_EQ(memref(1, 1), int_data_2d[1][1]);
  EXPECT_EQ(memref(1, 2), int_data_2d[1][2]);
  EXPECT_EQ(memref(1, 3), int_data_2d[1][3]);

  EXPECT_EQ(memref(2, 0), int_data_2d[2][0]);
  EXPECT_EQ(memref(2, 1), int_data_2d[2][1]);
  EXPECT_EQ(memref(2, 2), int_data_2d[2][2]);
  EXPECT_EQ(memref(2, 3), int_data_2d[2][3]);

  // Test with coordinate tuple
  auto coord = make_coord(1, 2);
  EXPECT_EQ(memref(coord), int_data_2d[1][2]);

  auto coord2 = make_coord(2, 3);
  EXPECT_EQ(memref(coord2), int_data_2d[2][3]);
}

TEST_F(MemrefTest, OperatorParenthesesMultipleStaticCoordinatesDynamicShape) {
  using Shape = xte::tuple<int, int>;
  using Layout = xte::Layout<Shape>;

  int int_data_2d[3][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } };

  auto shape = make_shape(3, 4);
  auto layout = make_layout(shape);
  auto memref = make_memref(shape, &int_data_2d[0][0]);

  // Test with individual coordinates - all static indices
  EXPECT_EQ(memref(Int<0>{}, Int<0>{}), int_data_2d[0][0]);
  EXPECT_EQ(memref(Int<0>{}, Int<1>{}), int_data_2d[0][1]);
  EXPECT_EQ(memref(Int<0>{}, Int<2>{}), int_data_2d[0][2]);
  EXPECT_EQ(memref(Int<0>{}, Int<3>{}), int_data_2d[0][3]);

  EXPECT_EQ(memref(Int<1>{}, Int<0>{}), int_data_2d[1][0]);
  EXPECT_EQ(memref(Int<1>{}, Int<1>{}), int_data_2d[1][1]);
  EXPECT_EQ(memref(Int<1>{}, Int<2>{}), int_data_2d[1][2]);
  EXPECT_EQ(memref(Int<1>{}, Int<3>{}), int_data_2d[1][3]);

  EXPECT_EQ(memref(Int<2>{}, Int<0>{}), int_data_2d[2][0]);
  EXPECT_EQ(memref(Int<2>{}, Int<1>{}), int_data_2d[2][1]);
  EXPECT_EQ(memref(Int<2>{}, Int<2>{}), int_data_2d[2][2]);
  EXPECT_EQ(memref(Int<2>{}, Int<3>{}), int_data_2d[2][3]);

  // Test with coordinate tuple - all static indices
  auto coord = make_coord(Int<1>{}, Int<2>{});
  EXPECT_EQ(memref(coord), int_data_2d[1][2]);

  auto coord2 = make_coord(Int<2>{}, Int<3>{});
  EXPECT_EQ(memref(coord2), int_data_2d[2][3]);
}

TEST_F(MemrefTest, OperatorParenthesesMultipleDynamicCoordinatesStaticShape) {
  using Shape = xte::tuple<int, int>;
  using Layout = xte::Layout<Shape>;

  int int_data_2d[3][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } };

  auto shape = make_shape(Int<3>{}, Int<4>{});
  auto layout = make_layout(shape);
  auto memref = make_memref(shape, &int_data_2d[0][0]);

  // Test with individual coordinates
  EXPECT_EQ(memref(0, 0), int_data_2d[0][0]);
  EXPECT_EQ(memref(0, 1), int_data_2d[0][1]);
  EXPECT_EQ(memref(0, 2), int_data_2d[0][2]);
  EXPECT_EQ(memref(0, 3), int_data_2d[0][3]);

  EXPECT_EQ(memref(1, 0), int_data_2d[1][0]);
  EXPECT_EQ(memref(1, 1), int_data_2d[1][1]);
  EXPECT_EQ(memref(1, 2), int_data_2d[1][2]);
  EXPECT_EQ(memref(1, 3), int_data_2d[1][3]);

  EXPECT_EQ(memref(2, 0), int_data_2d[2][0]);
  EXPECT_EQ(memref(2, 1), int_data_2d[2][1]);
  EXPECT_EQ(memref(2, 2), int_data_2d[2][2]);
  EXPECT_EQ(memref(2, 3), int_data_2d[2][3]);

  // Test with coordinate tuple
  auto coord = make_coord(1, 2);
  EXPECT_EQ(memref(coord), int_data_2d[1][2]);

  auto coord2 = make_coord(2, 3);
  EXPECT_EQ(memref(coord2), int_data_2d[2][3]);
}

TEST_F(MemrefTest, OperatorParenthesesMultipleStaticCoordinatesStaticShape) {
  using Shape = xte::tuple<int, int>;
  using Layout = xte::Layout<Shape>;

  int int_data_2d[3][4] = { { 1, 2, 3, 4 }, { 5, 6, 7, 8 }, { 9, 10, 11, 12 } };

  auto shape = make_shape(Int<3>{}, Int<4>{});
  auto memref = make_memref(shape, &int_data_2d[0][0]);

  // Test with individual coordinates
  EXPECT_EQ(memref(Int<0>{}, Int<0>{}), int_data_2d[0][0]);
  EXPECT_EQ(memref(Int<0>{}, Int<1>{}), int_data_2d[0][1]);
  EXPECT_EQ(memref(Int<0>{}, Int<2>{}), int_data_2d[0][2]);
  EXPECT_EQ(memref(Int<0>{}, Int<3>{}), int_data_2d[0][3]);

  EXPECT_EQ(memref(Int<1>{}, Int<0>{}), int_data_2d[1][0]);
  EXPECT_EQ(memref(Int<1>{}, Int<1>{}), int_data_2d[1][1]);
  EXPECT_EQ(memref(Int<1>{}, Int<2>{}), int_data_2d[1][2]);
  EXPECT_EQ(memref(Int<1>{}, Int<3>{}), int_data_2d[1][3]);

  EXPECT_EQ(memref(Int<2>{}, Int<0>{}), int_data_2d[2][0]);
  EXPECT_EQ(memref(Int<2>{}, Int<1>{}), int_data_2d[2][1]);
  EXPECT_EQ(memref(Int<2>{}, Int<2>{}), int_data_2d[2][2]);
  EXPECT_EQ(memref(Int<2>{}, Int<3>{}), int_data_2d[2][3]);

  // Test with coordinate tuple
  constexpr auto coord = make_coord(Int<1>{}, Int<2>{});
  EXPECT_EQ(memref(coord), int_data_2d[1][2]);

  constexpr auto coord2 = make_coord(Int<2>{}, Int<3>{});
  EXPECT_EQ(memref(coord2), int_data_2d[2][3]);
}

// // Test const versions of operators
// TEST_F(MemrefTest, ConstOperators) {
//     using Shape = xte::tuple<int>;
//     using Layout = xte::Layout<Shape>;

//     auto shape = make_shape(4);
//     auto layout = make_layout(shape);
//     const Memref<Shape, int, Layout, int> memref{shape, layout, int_data_1d.data()};

//     // Test const operator[]
//     EXPECT_EQ(memref[0], 1);
//     EXPECT_EQ(memref[2], 3);

//     // Test const operator()
//     auto coord = make_coord(1);
//     EXPECT_EQ(memref(coord), 2);
//     EXPECT_EQ(memref(1), 2);
// }

// // Test dim() functionality
// TEST_F(MemrefTest, DimFunctionality) {
//     using Shape1D = xte::tuple<int>;
//     using Shape2D = xte::tuple<int, int>;
//     using Layout1D = xte::Layout<Shape1D>;
//     using Layout2D = xte::Layout<Shape2D>;

//     // 1D case
//     auto shape1d = make_shape(5);
//     auto layout1d = make_layout(shape1d);
//     Memref<Shape1D, int, Layout1D, int> memref1d{shape1d, layout1d, int_data_1d.data()};

//     auto coord1d = make_coord(0);
//     EXPECT_EQ(memref1d.dim(coord1d), 5);

//     // 2D case
//     auto shape2d = make_shape(3, 4);
//     auto layout2d = make_layout(shape2d);
//     Memref<Shape2D, int, Layout2D, int> memref2d{shape2d, layout2d, int_data_2d.data()};

//     auto coord0 = make_coord(0);
//     auto coord1 = make_coord(1);
//     EXPECT_EQ(memref2d.dim(coord0), 3);
//     EXPECT_EQ(memref2d.dim(coord1), 4);
// }

// // Test with different data types
// TEST_F(MemrefTest, DifferentDataTypes) {
//     using Shape = xte::tuple<int>;
//     using Layout = xte::Layout<Shape>;

//     auto shape = make_shape(4);
//     auto layout = make_layout(shape);
//     Memref<Shape, float, Layout, int> memref{shape, layout, float_data_1d.data()};

//     auto coord = make_coord(2);
//     EXPECT_FLOAT_EQ(memref[coord], 3.0f);
//     EXPECT_FLOAT_EQ(memref(coord), 3.0f);
// }

// // Test with array data
// TEST_F(MemrefTest, ArrayData) {
//     using Shape = xte::tuple<int, int>;
//     using Layout = xte::Layout<Shape>;

//     std::array<int, 12> array_data = {
//         1, 2, 3, 4,
//         5, 6, 7, 8,
//         9, 10, 11, 12
//     };

//     auto shape = make_shape(3, 4);
//     auto layout = make_layout(shape);
//     Memref<Shape, int, Layout, int> memref{shape, layout, array_data.data()};

//     EXPECT_EQ(memref(1, 2), 7);
//     EXPECT_EQ(memref(2, 3), 12);

//     auto coord = make_coord(0, 1);
//     EXPECT_EQ(memref(coord), 2);
// }

// // Test boundary conditions
// TEST_F(MemrefTest, BoundaryConditions) {
//     using Shape = xte::tuple<int>;
//     using Layout = xte::Layout<Shape>;

//     auto shape = make_shape(3);
//     auto layout = make_layout(shape);
//     Memref<Shape, int, Layout, int> memref{shape, layout, int_data_1d.data()};

//     // Test accessing first and last elements
//     EXPECT_EQ(memref[0], 1);
//     EXPECT_EQ(memref[2], 3);

//     auto first_coord = make_coord(0);
//     auto last_coord = make_coord(2);
//     EXPECT_EQ(memref(first_coord), 1);
//     EXPECT_EQ(memref(last_coord), 3);

//     EXPECT_EQ(memref(first_coord), 1);
//     EXPECT_EQ(memref(last_coord), 3);
// }

// // Test 2D memref access patterns
// TEST_F(MemrefTest, AccessPatterns2D) {
//     using Shape = xte::tuple<int, int>;
//     using Layout = xte::Layout<Shape>;

//     auto shape = make_shape(3, 4);
//     auto layout = make_layout(shape);
//     Memref<Shape, int, Layout, int> memref{shape, layout, int_data_2d.data()};

//     // Test row-major access
//     for (int i = 0; i < 3; ++i) {
//         for (int j = 0; j < 4; ++j) {
//             int expected = i * 4 + j + 1;
//             EXPECT_EQ(memref(i, j), expected) << "Failed at (" << i << "," << j << ")";
//         }
//     }

//     // Test with coordinate objects
//     auto coord = make_coord(1, 1);
//     EXPECT_EQ(memref(coord), 6);

//     auto coord2 = make_coord(2, 0);
//     EXPECT_EQ(memref(coord2), 9);
// }
