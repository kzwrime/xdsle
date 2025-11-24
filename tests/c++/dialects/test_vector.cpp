#include <gtest/gtest.h>

#include "dialects/vector.hpp"
#include "xte/config.hpp"

// Instantiate static checks template functions in struct CompileTimeChecks
// to ensure they're compiled

// Static assertions for compile-time checks
template <typename T, size_t... Dims>
void VectorStaticChecks() {
  // Basic properties
  static_assert(
      Vector<T, Dims...>::rank == sizeof...(Dims), "Rank should match number of dimensions");
  static_assert(
      Vector<T, Dims...>::size() == (Dims * ...), "Size should match product of dimensions");

  // Shape checks
  constexpr auto shape = Vector<T, Dims...>::get_shape();
  static_assert(shape.size() == sizeof...(Dims), "Shape should have correct number of dimensions");
}

template <>
void VectorStaticChecks<int, 2, 3, 4>() {
  // Specific checks for 2x3x4 vector
  static_assert(Vector<int, 2, 3, 4>::rank == 3, "Rank should be 3");
  static_assert(Vector<int, 2, 3, 4>::size() == 24, "Size should be 24");
  static_assert(Vector<int, 2, 3, 4>::shape[0] == 2, "First dimension should be 2");
  static_assert(Vector<int, 2, 3, 4>::shape[1] == 3, "Second dimension should be 3");
  static_assert(Vector<int, 2, 3, 4>::shape[2] == 4, "Third dimension should be 4");
}

template <>
void VectorStaticChecks<int, 5>() {
  // Specific checks for 1D vector of size 5
  static_assert(Vector<int, 5>::rank == 1, "Rank should be 1");
  static_assert(Vector<int, 5>::size() == 5, "Size should be 5");
  static_assert(Vector<int, 5>::shape[0] == 5, "Dimension should be 5");
}

// Compile-time test for 1D vector indexing
void Vector1DIndexingStaticChecks() {
  constexpr Vector<int, 4> vec1d{};

  // These should compile and pass if operator() works correctly
  static_assert(vec1d.size() == 4, "1D vector should have size 4");
}

// Compile-time test for multi-dimensional vector indexing
void VectorMultiDIndexingStaticChecks() {
  constexpr Vector<int, 2, 3> vec2d{};

  // These should compile and pass if operator() works correctly
  static_assert(vec2d.size() == 6, "2D vector should have size 6");
  static_assert(vec2d.rank == 2, "2D vector should have rank 2");
}

// Test compile-time brace initialization with static_assert on values
void VectorBraceInitStaticChecks() {
  // Test 1D vector brace initialization
  constexpr Vector<int, 3> vec1d{ 1, 2, 3 };
  static_assert(vec1d.size() == 3, "1D vector should have size 3");
  static_assert(vec1d(0) == 1, "First element should be 1");
  static_assert(vec1d(1) == 2, "Second element should be 2");
  static_assert(vec1d(2) == 3, "Third element should be 3");
  static_assert(vec1d[0] == 1, "First element via [] should be 1");
  static_assert(vec1d[1] == 2, "Second element via [] should be 2");
  static_assert(vec1d[2] == 3, "Third element via [] should be 3");

  // Test 2D vector brace initialization
  constexpr Vector<int, 2, 2> vec2d{
    10, 20, 30, 40
  }; // Row-major: (0,0)=10, (0,1)=20, (1,0)=30, (1,1)=40
  static_assert(vec2d.size() == 4, "2D vector should have size 4");
  static_assert(vec2d(0, 0) == 10, "Element (0,0) should be 10");
  static_assert(vec2d(0, 1) == 20, "Element (0,1) should be 20");
  static_assert(vec2d(1, 0) == 30, "Element (1,0) should be 30");
  static_assert(vec2d(1, 1) == 40, "Element (1,1) should be 40");
  static_assert(vec2d[0] == 10, "Element [0] should be 10");
  static_assert(vec2d[1] == 20, "Element [1] should be 20");
  static_assert(vec2d[2] == 30, "Element [2] should be 30");
  static_assert(vec2d[3] == 40, "Element [3] should be 40");

  // Test 3D vector brace initialization
  constexpr Vector<int, 2, 2, 2> vec3d{ 1, 2, 3, 4, 5, 6, 7, 8 };
  static_assert(vec3d.size() == 8, "3D vector should have size 8");
  static_assert(vec3d(0, 0, 0) == 1, "Element (0,0,0) should be 1");
  static_assert(vec3d(0, 0, 1) == 2, "Element (0,0,1) should be 2");
  static_assert(vec3d(0, 1, 0) == 3, "Element (0,1,0) should be 3");
  static_assert(vec3d(0, 1, 1) == 4, "Element (0,1,1) should be 4");
  static_assert(vec3d(1, 0, 0) == 5, "Element (1,0,0) should be 5");
  static_assert(vec3d(1, 0, 1) == 6, "Element (1,0,1) should be 6");
  static_assert(vec3d(1, 1, 0) == 7, "Element (1,1,0) should be 7");
  static_assert(vec3d(1, 1, 1) == 8, "Element (1,1,1) should be 8");

  // Test front() and back() with brace initialization
  static_assert(vec1d.front() == 1, "Front should be 1");
  static_assert(vec1d.back() == 3, "Back should be 3");
  static_assert(vec2d.front() == 10, "2D front should be 10");
  static_assert(vec2d.back() == 40, "2D back should be 40");
  static_assert(vec3d.front() == 1, "3D front should be 1");
  static_assert(vec3d.back() == 8, "3D back should be 8");
}

// Test compile-time brace initialization with static_assert on values
void VectorFillStaticChecks() {
  // Test 1D vector brace initialization
  constexpr Vector<int, 3> vec1d{ 1, 2, 3 };
  static_assert(vec1d.size() == 3, "1D vector should have size 3");
  static_assert(vec1d(0) == 1, "First element should be 1");
  static_assert(vec1d(1) == 2, "Second element should be 2");
  static_assert(vec1d(2) == 3, "Third element should be 3");
  static_assert(vec1d[0] == 1, "First element via [] should be 1");
  static_assert(vec1d[1] == 2, "Second element via [] should be 2");
  static_assert(vec1d[2] == 3, "Third element via [] should be 3");

  // Test 2D vector brace initialization
  constexpr Vector<int, 2, 2> vec2d{ 10, 20, 30, 40 };
  static_assert(vec2d.size() == 4, "2D vector should have size 4");
  static_assert(vec2d(0, 0) == 10, "Element (0,0) should be 10");
  static_assert(vec2d(0, 1) == 20, "Element (0,1) should be 20");
  static_assert(vec2d(1, 0) == 30, "Element (1,0) should be 30");
  static_assert(vec2d(1, 1) == 40, "Element (1,1) should be 40");
  static_assert(vec2d[0] == 10, "Element [0] should be 10");
  static_assert(vec2d[1] == 20, "Element [1] should be 20");
  static_assert(vec2d[2] == 30, "Element [2] should be 30");
  static_assert(vec2d[3] == 40, "Element [3] should be 40");

  // Test 3D vector brace initialization
  constexpr Vector<int, 2, 2, 2> vec3d{ 1, 2, 3, 4, 5, 6, 7, 8 };
  static_assert(vec3d.size() == 8, "3D vector should have size 8");
  static_assert(vec3d(0, 0, 0) == 1, "Element (0,0,0) should be 1");
  static_assert(vec3d(0, 0, 1) == 2, "Element (0,0,1) should be 2");
  static_assert(vec3d(0, 1, 0) == 3, "Element (0,1,0) should be 3");
  static_assert(vec3d(0, 1, 1) == 4, "Element (0,1,1) should be 4");
  static_assert(vec3d(1, 0, 0) == 5, "Element (1,0,0) should be 5");
  static_assert(vec3d(1, 0, 1) == 6, "Element (1,0,1) should be 6");
  static_assert(vec3d(1, 1, 0) == 7, "Element (1,1,0) should be 7");
  static_assert(vec3d(1, 1, 1) == 8, "Element (1,1,1) should be 8");

  // Test front() and back() with brace initialization
  static_assert(vec1d.front() == 1, "Front should be 1");
  static_assert(vec1d.back() == 3, "Back should be 3");
  static_assert(vec2d.front() == 10, "2D front should be 10");
  static_assert(vec2d.back() == 40, "2D back should be 40");
  static_assert(vec3d.front() == 1, "3D front should be 1");
  static_assert(vec3d.back() == 8, "3D back should be 8");
}

void Vector1DBroadcastStaticChecks() {
  {
    constexpr auto vec = vector::broadcast<int, 4>(4);
    static_assert(vec[0] == 4);
    static_assert(vec[1] == 4);
    static_assert(vec[2] == 4);
    static_assert(vec[3] == 4);
  }
  {
    constexpr auto vec = vector::broadcast<Vector<int, 4>>(4);
    static_assert(vec[0] == 4);
    static_assert(vec[1] == 4);
    static_assert(vec[2] == 4);
    static_assert(vec[3] == 4);
  }
}

void Vector2DBroadcastStaticChecks() {
  {
    constexpr auto vec = vector::broadcast<int, 2, 2>(4);
    static_assert(vec(0, 0) == 4);
    static_assert(vec(0, 1) == 4);
    static_assert(vec(1, 0) == 4);
    static_assert(vec(1, 1) == 4);
  }
  {
    constexpr auto vec = vector::broadcast<Vector<int, 2, 2>>(4);
    static_assert(vec(0, 0) == 4);
    static_assert(vec(0, 1) == 4);
    static_assert(vec(1, 0) == 4);
    static_assert(vec(1, 1) == 4);
  }
}

void InsertElementStaticChecks() {
  {
    constexpr Vector<int, 2> vec1{ 4, 8 };
    constexpr auto vec2 = vec1.insertelement(3, 0);
    static_assert(vec2[0] == 3);
    static_assert(vec2[1] == 8);
  }
}

void InsertElement2DStaticChecks() {
  {
    constexpr Vector<int, 2, 2> vec1{ 4, 8, 12, 16 };
    constexpr auto vec2 = vec1.insertelement(3, 0, 0);
    constexpr auto vec3 = vec2.insertelement(4, 0, 1);
    constexpr auto vec4 = vec3.insertelement(5, 1, 0);
    static_assert(vec4(0, 0) == 3);
    static_assert(vec4(0, 1) == 4);
    static_assert(vec4(1, 0) == 5);
    static_assert(vec4(1, 1) == 16);
  }
}

// Instantiate static checks to ensure they're compiled
static void CompileTimeChecks() {
  VectorStaticChecks<int, 2, 3, 4>();
  VectorStaticChecks<int, 5>();
}

class VectorTest : public ::testing::Test {
protected:
  void SetUp() override {
  }

  void TearDown() override {
  }
};

// Test 1D vector basic functionality
TEST_F(VectorTest, Vector1DBasicOperations) {
  Vector<int, 5> vec1d;

  // Test size and rank
  EXPECT_EQ(vec1d.size(), 5);
  EXPECT_EQ(vec1d.rank, 1);

  // Test shape
  auto shape = vec1d.get_shape();
  EXPECT_EQ(shape[0], 5);
}

// Test 2D vector basic functionality
TEST_F(VectorTest, Vector2DBasicOperations) {
  Vector<int, 3, 4> vec2d;

  // Test size and rank
  EXPECT_EQ(vec2d.size(), 12);
  EXPECT_EQ(vec2d.rank, 2);

  // Test shape
  auto shape = vec2d.get_shape();
  EXPECT_EQ(shape[0], 3);
  EXPECT_EQ(shape[1], 4);
}

// Test 3D vector basic functionality
TEST_F(VectorTest, Vector3DBasicOperations) {
  Vector<int, 2, 3, 4> vec3d;

  // Test size and rank
  EXPECT_EQ(vec3d.size(), 24);
  EXPECT_EQ(vec3d.rank, 3);

  // Test shape
  auto shape = vec3d.get_shape();
  EXPECT_EQ(shape[0], 2);
  EXPECT_EQ(shape[1], 3);
  EXPECT_EQ(shape[2], 4);
}

// Test 1D vector indexing with operator()
TEST_F(VectorTest, Vector1DIndexing) {
  Vector<int, 4> vec1d;

  // Initialize with known values
  for (size_t i = 0; i < vec1d.size(); ++i) {
    vec1d[i] = static_cast<int>(i * 10);
  }

  // Test operator() indexing
  EXPECT_EQ(vec1d(0), 0);
  EXPECT_EQ(vec1d(1), 10);
  EXPECT_EQ(vec1d(2), 20);
  EXPECT_EQ(vec1d(3), 30);
}

// Test 2D vector indexing with operator()
TEST_F(VectorTest, Vector2DIndexing) {
  Vector<int, 2, 3> vec2d;

  // Initialize with known values
  for (size_t i = 0; i < vec2d.size(); ++i) {
    vec2d[i] = static_cast<int>(i);
  }

  // Test operator() indexing (row-major order)
  EXPECT_EQ(vec2d(0, 0), 0); // index 0
  EXPECT_EQ(vec2d(0, 1), 1); // index 1
  EXPECT_EQ(vec2d(0, 2), 2); // index 2
  EXPECT_EQ(vec2d(1, 0), 3); // index 3
  EXPECT_EQ(vec2d(1, 1), 4); // index 4
  EXPECT_EQ(vec2d(1, 2), 5); // index 5
}

// Test 3D vector indexing with operator()
TEST_F(VectorTest, Vector3DIndexing) {
  Vector<int, 2, 2, 2> vec3d;

  // Initialize with known values
  for (size_t i = 0; i < vec3d.size(); ++i) {
    vec3d[i] = static_cast<int>(i);
  }

  // Test operator() indexing (row-major order)
  EXPECT_EQ(vec3d(0, 0, 0), 0); // index 0
  EXPECT_EQ(vec3d(0, 0, 1), 1); // index 1
  EXPECT_EQ(vec3d(0, 1, 0), 2); // index 2
  EXPECT_EQ(vec3d(0, 1, 1), 3); // index 3
  EXPECT_EQ(vec3d(1, 0, 0), 4); // index 4
  EXPECT_EQ(vec3d(1, 0, 1), 5); // index 5
  EXPECT_EQ(vec3d(1, 1, 0), 6); // index 6
  EXPECT_EQ(vec3d(1, 1, 1), 7); // index 7
}

// Test vector iterator functionality
TEST_F(VectorTest, VectorIterators) {
  Vector<int, 5> vec1d;

  // Initialize with known values
  for (size_t i = 0; i < vec1d.size(); ++i) {
    vec1d[i] = static_cast<int>(i * 2);
  }

  // Test iterator traversal
  int expected = 0;
  for (auto it = vec1d.begin(); it != vec1d.end(); ++it) {
    EXPECT_EQ(*it, expected);
    expected += 2;
  }

  // Test range-based for loop
  expected = 0;
  for (const auto &val : vec1d) {
    EXPECT_EQ(val, expected);
    expected += 2;
  }
}

// Test vector fill operation
TEST_F(VectorTest, VectorFill) {
  Vector<int, 3, 3> vec2d;

  vec2d.fill(42);

  for (size_t i = 0; i < vec2d.size(); ++i) {
    EXPECT_EQ(vec2d[i], 42);
  }
}

// Test vector front and back operations
TEST_F(VectorTest, VectorFrontBack) {
  Vector<int, 5> vec1d;

  for (size_t i = 0; i < vec1d.size(); ++i) {
    vec1d[i] = static_cast<int>(i + 1);
  }

  EXPECT_EQ(vec1d.front(), 1);
  EXPECT_EQ(vec1d.back(), 5);
}

// Test vector data() method
TEST_F(VectorTest, VectorData) {
  Vector<int, 4> vec1d;

  for (size_t i = 0; i < vec1d.size(); ++i) {
    vec1d[i] = static_cast<int>(i * 3);
  }

  int *data = vec1d.data();
  const int *const_data = static_cast<const Vector<int, 4> &>(vec1d).data();

  EXPECT_EQ(data[0], 0);
  EXPECT_EQ(data[1], 3);
  EXPECT_EQ(data[2], 6);
  EXPECT_EQ(data[3], 9);

  EXPECT_EQ(const_data[2], 6);
}

// Test vector empty check
TEST_F(VectorTest, VectorEmpty) {
  Vector<int, 5> vec1d;
  Vector<int, 2, 3> vec2d;

  EXPECT_FALSE(vec1d.empty());
  EXPECT_FALSE(vec2d.empty());
}

// Test const vector operations
TEST_F(VectorTest, ConstVectorOperations) {
  const Vector<int, 3> vec1d = { 1, 2, 3 };

  EXPECT_EQ(vec1d.size(), 3);
  EXPECT_EQ(vec1d[0], 1);
  EXPECT_EQ(vec1d[1], 2);
  EXPECT_EQ(vec1d[2], 3);
  EXPECT_EQ(vec1d.front(), 1);
  EXPECT_EQ(vec1d.back(), 3);
}

// Test compile-time computed indexing
TEST_F(VectorTest, CompileTimeIndexing) {
  constexpr Vector<int, 2, 2> vec2d = {}; // Zero-initialized

  // These should use compile-time evaluation
  static_assert(vec2d.size() == 4, "Compile-time size check");

  // Runtime checks (since we can't static_assert on values from uninitialized constexpr)
  EXPECT_EQ(vec2d(0, 0), 0);
  EXPECT_EQ(vec2d(0, 1), 0);
  EXPECT_EQ(vec2d(1, 0), 0);
  EXPECT_EQ(vec2d(1, 1), 0);
}
