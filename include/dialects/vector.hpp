#pragma once

#include "xte/container/array.hpp"

template <typename T, size_t... Dims>
class Vector {
public:
  using element_type = T;
  using reference = element_type &;
  using const_reference = const element_type &;
  using size_type = size_t;
  using pointer = element_type *;
  using const_pointer = const element_type *;
  using iterator = element_type *;
  using const_iterator = const element_type *;

  using Shape = xte::array<size_type, sizeof...(Dims)>;

  static constexpr Shape shape = { Dims... };
  static constexpr size_type rank = sizeof...(Dims);

  element_type __elems_[(Dims * ...)];

  // Size
  static constexpr size_type size() {
    return (Dims * ...);
  }

  // Get shape
  static constexpr Shape get_shape() {
    return shape;
  }

  // N-dimensional indexing operator
  template <class... Coords>
  XTE_HOST_DEVICE constexpr reference operator()(Coords... coords) {
    static_assert(
        sizeof...(Coords) == sizeof...(Dims), "Number of coordinates must match tensor rank");
    // Calculate linear index from multi-dimensional coordinates
    size_type index = 0;
    size_type multiplier = 1;
    size_type coords_array[] = { static_cast<size_type>(coords)... };
    size_type dims_array[] = { Dims... };

    // Row-major order calculation
    for (int i = sizeof...(Dims) - 1; i >= 0; --i) {
      index += coords_array[i] * multiplier;
      multiplier *= dims_array[i];
    }

    return __elems_[index];
  }

  // N-dimensional indexing operator (const version)
  template <class... Coords>
  XTE_HOST_DEVICE constexpr const_reference operator()(Coords... coords) const {
    static_assert(
        sizeof...(Coords) == sizeof...(Dims), "Number of coordinates must match tensor rank");
    // Calculate linear index from multi-dimensional coordinates
    size_type index = 0;
    size_type multiplier = 1;
    size_type coords_array[] = { static_cast<size_type>(coords)... };
    size_type dims_array[] = { Dims... };

    // Row-major order calculation
    for (int i = sizeof...(Dims) - 1; i >= 0; --i) {
      index += coords_array[i] * multiplier;
      multiplier *= dims_array[i];
    }

    return __elems_[index];
  }

  XTE_HOST_DEVICE constexpr reference operator[](size_type pos) {
    return begin()[pos];
  }

  XTE_HOST_DEVICE constexpr const_reference operator[](size_type pos) const {
    return begin()[pos];
  }

  XTE_HOST_DEVICE constexpr reference front() {
    return *begin();
  }

  XTE_HOST_DEVICE constexpr const_reference front() const {
    return *begin();
  }

  XTE_HOST_DEVICE constexpr reference back() {
    // return *rbegin();
    return operator[](size() - 1);
  }

  XTE_HOST_DEVICE constexpr const_reference back() const {
    // return *rbegin();
    return operator[](size() - 1);
  }

  XTE_HOST_DEVICE constexpr T *data() {
    return __elems_;
  }

  XTE_HOST_DEVICE constexpr T const *data() const {
    return __elems_;
  }

  XTE_HOST_DEVICE constexpr iterator begin() {
    return data();
  }

  XTE_HOST_DEVICE constexpr const_iterator begin() const {
    return data();
  }

  XTE_HOST_DEVICE constexpr const_iterator cbegin() {
    return begin();
  }

  XTE_HOST_DEVICE constexpr const_iterator cbegin() const {
    return begin();
  }

  XTE_HOST_DEVICE constexpr iterator end() {
    return data() + size();
  }

  XTE_HOST_DEVICE constexpr const_iterator end() const {
    return data() + size();
  }

  XTE_HOST_DEVICE constexpr const_iterator cend() {
    return end();
  }

  XTE_HOST_DEVICE constexpr const_iterator cend() const {
    return end();
  }

  XTE_HOST_DEVICE constexpr bool empty() const {
    return size() == 0;
  }

  XTE_HOST_DEVICE constexpr size_type max_size() const {
    return size();
  }

  XTE_HOST_DEVICE constexpr void fill(const T &value) {
    for (auto &e : *this) {
      e = value;
    }
  }

  XTE_HOST_DEVICE constexpr void clear() {
    fill(T(0));
  }

  XTE_HOST_DEVICE constexpr void swap(Vector &other) {
    using XTE_STL_NAMESPACE::swap;
    for (size_type i = 0; i < size(); ++i) {
      swap((*this)[i], other[i]);
    }
  }

  // -----------------------------------------------

  template <class... Coords>
  XTE_HOST_DEVICE constexpr auto insertelement(const T value, Coords... coords) const {
    Vector<T, Dims...> result = *this;
    result(coords...) = value;
    return result;
  }
};

// Specialization for 1D vectors to make them more intuitive
template <typename T, size_t Dim>
class Vector<T, Dim> {
public:
  using element_type = T;
  using reference = element_type &;
  using const_reference = const element_type &;
  using size_type = size_t;
  using pointer = element_type *;
  using const_pointer = const element_type *;
  using iterator = element_type *;
  using const_iterator = const element_type *;

  using Shape = xte::array<size_t, 1>;

  static constexpr Shape shape = { Dim };
  static constexpr size_t rank = 1;

  element_type __elems_[Dim];

  // Size
  static constexpr size_t size() {
    return Dim;
  }

  // Get shape
  static constexpr Shape get_shape() {
    return shape;
  }

  // 1D indexing operator (single coordinate)
  template <class Coord>
  XTE_HOST_DEVICE constexpr reference operator()(Coord coord) {
    return __elems_[static_cast<size_type>(coord)];
  }

  // 1D indexing operator (single coordinate, const version)
  template <class Coord>
  XTE_HOST_DEVICE constexpr const_reference operator()(Coord coord) const {
    return __elems_[static_cast<size_type>(coord)];
  }

  XTE_HOST_DEVICE constexpr reference operator[](size_type pos) {
    return begin()[pos];
  }

  XTE_HOST_DEVICE constexpr const_reference operator[](size_type pos) const {
    return begin()[pos];
  }

  XTE_HOST_DEVICE constexpr reference front() {
    return *begin();
  }

  XTE_HOST_DEVICE constexpr const_reference front() const {
    return *begin();
  }

  XTE_HOST_DEVICE constexpr reference back() {
    // return *rbegin();
    return operator[](size() - 1);
  }

  XTE_HOST_DEVICE constexpr const_reference back() const {
    // return *rbegin();
    return operator[](size() - 1);
  }

  XTE_HOST_DEVICE constexpr T *data() {
    return __elems_;
  }

  XTE_HOST_DEVICE constexpr T const *data() const {
    return __elems_;
  }

  XTE_HOST_DEVICE constexpr iterator begin() {
    return data();
  }

  XTE_HOST_DEVICE constexpr const_iterator begin() const {
    return data();
  }

  XTE_HOST_DEVICE constexpr const_iterator cbegin() {
    return begin();
  }

  XTE_HOST_DEVICE constexpr const_iterator cbegin() const {
    return begin();
  }

  XTE_HOST_DEVICE constexpr iterator end() {
    return data() + size();
  }

  XTE_HOST_DEVICE constexpr const_iterator end() const {
    return data() + size();
  }

  XTE_HOST_DEVICE constexpr const_iterator cend() {
    return end();
  }

  XTE_HOST_DEVICE constexpr const_iterator cend() const {
    return end();
  }

  XTE_HOST_DEVICE constexpr bool empty() const {
    return size() == 0;
  }

  XTE_HOST_DEVICE constexpr size_type max_size() const {
    return size();
  }

  XTE_HOST_DEVICE constexpr void fill(const T &value) {
    for (auto &e : *this) {
      e = value;
    }
  }

  XTE_HOST_DEVICE constexpr void clear() {
    fill(T(0));
  }

  XTE_HOST_DEVICE constexpr void swap(Vector &other) {
    using XTE_STL_NAMESPACE::swap;
    for (size_type i = 0; i < size(); ++i) {
      swap((*this)[i], other[i]);
    }
  }

  // -----------------------------------------------

  template <class Coord>
  XTE_HOST_DEVICE constexpr auto insertelement(const T value, Coord coord) const {
    Vector<T, Dim> result = *this;
    result[coord] = value;
    return result;
  }
};

template <typename T, size_t... Dims>
XTE_HOST_DEVICE constexpr auto
operator+(Vector<T, Dims...> const &lhs, Vector<T, Dims...> const &rhs) {
  using vectorType = Vector<T, Dims...>;
  vectorType result;
  for (typename vectorType::size_type i = 0; i < result.size; ++i) {
    result[i] = static_cast<T>(lhs[i] + rhs[i]);
  }
  return result;
}

template <typename T>
struct is_vector {
  template <typename U, size_t Dims>
  static constexpr std::true_type test(Vector<U, Dims> *);

  template <typename U, size_t... Dims>
  static constexpr std::true_type test(Vector<U, Dims...> *);

  static constexpr std::false_type test(...);

  static constexpr bool value = decltype(test(std::declval<T *>()))::value;
};

template <typename T>
inline constexpr bool is_vector_v = is_vector<T>::value;

namespace vector {

template <class T, size_t... Dims>
XTE_HOST_DEVICE constexpr auto broadcast(T value) {
  Vector<T, Dims...> result{};
  result.fill(value);
  return result;
}

template <class VectorType, __XTE_REQUIRES(is_vector<VectorType>::value)>
XTE_HOST_DEVICE constexpr auto broadcast(const typename VectorType::element_type value) {
  VectorType result{};
  result.fill(value);
  return result;
}

} // namespace vector
