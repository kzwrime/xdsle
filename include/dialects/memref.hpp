#pragma once

#include "xte/config.hpp"
#include "xte/layout.hpp"
#include "xte/stride.hpp"

// template <class Layout_>
// struct DefaultStridedLayout {

//   using Layout = Layout_; // xte layout

//   Layout layout;

//   XTE_HOST_DEVICE constexpr DefaultStridedLayout(Layout const &layout) : layout(layout) {
//     printf("[DEBUG] %s:%d, Create DefaultStridedLayout\n", __FILE__, __LINE__);
//   }

//   template <class Coord>
//   XTE_HOST_DEVICE constexpr decltype(auto) operator()(Coord const &coord) {
//     return layout(coord);
//   }
// };

template <class Stride_, class Offset_ = xte::Int<0>>
struct StridedLayout {
  using Stride = Stride_;
  using Offset = Offset_;

  Stride stride;
  Offset offset;

  XTE_HOST_DEVICE constexpr StridedLayout(Stride stride) : stride(stride), offset(Offset{}) {
    printf("[DEBUG] %s:%d, Create StridedLayout(", __FILE__, __LINE__);
    xte::print(stride);
    printf(", ");
    xte::print(offset);
    printf(")\n");
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(Coord const &coord) {
    return offset + xte::fold_first(xte::transform(coord, stride, xte::multiplies{}), xte::plus{});
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) map(Coord const &coord) {
    return offset + xte::fold_first(xte::transform(coord, stride, xte::multiplies{}), xte::plus{});
  }
};

template <class Shape_, class Element_, class Layout_, int memory_space_ = 0>
struct Memref {
  using Shape = Shape_;
  using Element = Element_;
  using Layout = Layout_; // Memref layout

  static constexpr int memory_space = memory_space_;

  Shape shape;
  Layout layout;
  Element *data;

  XTE_HOST_DEVICE constexpr Memref() {
    printf("[DEBUG] %s:%d, Create Memref: ", __FILE__, __LINE__);
    // print(*this);
    // printf("\n");
  }

  XTE_HOST_DEVICE constexpr Memref(Shape const &shape, Layout const &layout, Element *const &data)
      : shape(shape), layout(layout), data(data) {
    printf("[DEBUG] %s:%d, Create Memref: \n", __FILE__, __LINE__);
    // print(*this);
    // printf("\n");
  }

  //
  // Indexing op() and op[]
  //

  // Index into this tensor like an array by computing the offset via layout()
  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) operator[](Coord const &coord) {
    if constexpr (xte::is_integral<Coord>::value) {
      return data[layout.map(xte::make_coord(coord))];
    } else {
      return data[layout.map(coord)];
    }
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) operator[](Coord const &coord) const {
    if constexpr (xte::is_integral<Coord>::value) {
      return data[layout.map(xte::make_coord(coord))];
    } else {
      return data[layout.map(coord)];
    }
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(Coord const &coord) {
    if constexpr (xte::is_integral<Coord>::value) {
      return data[layout.map(xte::make_coord(coord))];
    } else {
      // if constexpr (has_underscore<Coord>::value) {
      //   auto const &[sliced_layout, offset] = slice_and_offset(coord, layout());
      //   return make_tensor(data() + offset, sliced_layout);
      // } else {
      return data[layout.map(coord)];
      // }
    }

    XTE_GCC_UNREACHABLE;
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(Coord const &coord) const {
    if constexpr (xte::is_integral<Coord>::value) {
      return data[layout.map(xte::make_coord(coord))];
    } else {
      // if constexpr (has_underscore<Coord>::value) {
      //   auto const &[sliced_layout, offset] = slice_and_offset(coord, layout());
      //   return make_tensor(data() + offset, sliced_layout);
      // } else {
      return data[layout()(coord)];
      // }
    }

    XTE_GCC_UNREACHABLE;
  }

  // op: memref.load
  // operation ::= `memref.load` $memref `[` $indices `]` attr-dict `:` type($memref)
  // e.g. %0 = memref.load %A[%a, %b] : memref<8x?xi32, #layout, memspace0>

  // op: memref.store
  // operation ::= `memref.store` $value `,` $memref `[` $indices `]` attr-dict `:` type($memref)
  // e.g. memref.store %val, %A[%a, %b] : memref<8x?xi32, #layout, memspace0>

  // op() convenience function for multi-dimensional coordinates
  template <class Coord0, class Coord1, class... Coords>
  XTE_HOST_DEVICE constexpr decltype(auto)
  operator()(Coord0 const &c0, Coord1 const &c1, Coords const &...cs) {
    return operator()(xte::make_coord(c0, c1, cs...));
  }

  template <class Coord0, class Coord1, class... Coords>
  XTE_HOST_DEVICE constexpr decltype(auto)
  operator()(Coord0 const &c0, Coord1 const &c1, Coords const &...cs) const {
    return operator()(xte::make_coord(c0, c1, cs...));
  }

  template <class Coord>
  XTE_HOST_DEVICE constexpr decltype(auto) dim(Coord const &coord) {
    return shape(coord);
  }
};

template <class Shape, class Element>
XTE_HOST_DEVICE constexpr auto make_memref(Shape shape, Element *data) {
  auto stride = make_layout(shape, xte::GenRowMajor{}).stride();
  return Memref(shape, StridedLayout(stride), data);
}
