/***************************************************************************************************
 * Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

#include <xte/config.hpp>

// #include <xte/numeric/complex.hpp>
#include <xte/numeric/math.hpp>
#include <xte/util/type_traits.hpp>

/** C++14 <functional> extensions */

namespace xte {

/**************/
/** Identity **/
/**************/

struct identity {
  template <class T>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {
    return static_cast<T &&>(arg);
  }
};

template <class R>
struct constant_fn {
  template <class... T>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&...) const {
    return r_;
  }
  R r_;
};

/***********/
/** Unary **/
/***********/

#define XTE_LEFT_UNARY_OP(NAME, OP)                                                                \
  struct NAME {                                                                                    \
    template <class T>                                                                             \
    XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {                           \
      return OP static_cast<T &&>(arg);                                                            \
    }                                                                                              \
  }
#define XTE_RIGHT_UNARY_OP(NAME, OP)                                                               \
  struct NAME {                                                                                    \
    template <class T>                                                                             \
    XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {                           \
      return static_cast<T &&>(arg) OP;                                                            \
    }                                                                                              \
  }
#define XTE_NAMED_UNARY_OP(NAME, OP)                                                               \
  struct NAME {                                                                                    \
    template <class T>                                                                             \
    XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {                           \
      return OP(static_cast<T &&>(arg));                                                           \
    }                                                                                              \
  }

XTE_LEFT_UNARY_OP(unary_plus, +);
XTE_LEFT_UNARY_OP(negate, -);
XTE_LEFT_UNARY_OP(bit_not, ~);
XTE_LEFT_UNARY_OP(logical_not, !);
XTE_LEFT_UNARY_OP(dereference, *);
XTE_LEFT_UNARY_OP(address_of, &);
XTE_LEFT_UNARY_OP(pre_increment, ++);
XTE_LEFT_UNARY_OP(pre_decrement, --);

XTE_RIGHT_UNARY_OP(post_increment, ++);
XTE_RIGHT_UNARY_OP(post_decrement, --);

XTE_NAMED_UNARY_OP(abs_fn, abs);
// XTE_NAMED_UNARY_OP(conjugate, xte::conj);

#undef XTE_LEFT_UNARY_OP
#undef XTE_RIGHT_UNARY_OP
#undef XTE_NAMED_UNARY_OP

template <int Shift_>
struct shift_right_const {
  static constexpr int Shift = Shift_;

  template <class T>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {
    return static_cast<T &&>(arg) >> Shift;
  }
};

template <int Shift_>
struct shift_left_const {
  static constexpr int Shift = Shift_;

  template <class T>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) const {
    return static_cast<T &&>(arg) << Shift;
  }
};

/************/
/** Binary **/
/************/

#define XTE_BINARY_OP(NAME, OP)                                                                    \
  struct NAME {                                                                                    \
    template <class T, class U>                                                                    \
    XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&lhs, U &&rhs) const {                  \
      return static_cast<T &&>(lhs) OP static_cast<U &&>(rhs);                                     \
    }                                                                                              \
  }
#define XTE_NAMED_BINARY_OP(NAME, OP)                                                              \
  struct NAME {                                                                                    \
    template <class T, class U>                                                                    \
    XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&lhs, U &&rhs) const {                  \
      return OP(static_cast<T &&>(lhs), static_cast<U &&>(rhs));                                   \
    }                                                                                              \
  }

XTE_BINARY_OP(plus, +);
XTE_BINARY_OP(minus, -);
XTE_BINARY_OP(multiplies, *);
XTE_BINARY_OP(divides, /);
XTE_BINARY_OP(modulus, %);

XTE_BINARY_OP(plus_assign, +=);
XTE_BINARY_OP(minus_assign, -=);
XTE_BINARY_OP(multiplies_assign, *=);
XTE_BINARY_OP(divides_assign, /=);
XTE_BINARY_OP(modulus_assign, %=);

XTE_BINARY_OP(bit_and, &);
XTE_BINARY_OP(bit_or, |);
XTE_BINARY_OP(bit_xor, ^);
XTE_BINARY_OP(left_shift, <<);
XTE_BINARY_OP(right_shift, >>);

XTE_BINARY_OP(bit_and_assign, &=);
XTE_BINARY_OP(bit_or_assign, |=);
XTE_BINARY_OP(bit_xor_assign, ^=);
XTE_BINARY_OP(left_shift_assign, <<=);
XTE_BINARY_OP(right_shift_assign, >>=);

XTE_BINARY_OP(logical_and, &&);
XTE_BINARY_OP(logical_or, ||);

XTE_BINARY_OP(equal_to, ==);
XTE_BINARY_OP(not_equal_to, !=);
XTE_BINARY_OP(greater, >);
XTE_BINARY_OP(less, <);
XTE_BINARY_OP(greater_equal, >=);
XTE_BINARY_OP(less_equal, <=);

XTE_NAMED_BINARY_OP(max_fn, xte::max);
XTE_NAMED_BINARY_OP(min_fn, xte::min);

#undef XTE_BINARY_OP
#undef XTE_NAMED_BINARY_OP

/**********/
/** Fold **/
/**********/

#define XTE_FOLD_OP(NAME, OP)                                                                      \
  struct NAME##_unary_rfold {                                                                      \
    template <class... T>                                                                          \
    XTE_HOST_DEVICE constexpr auto operator()(T &&...t) const {                                    \
      return (t OP...);                                                                            \
    }                                                                                              \
  };                                                                                               \
  struct NAME##_unary_lfold {                                                                      \
    template <class... T>                                                                          \
    XTE_HOST_DEVICE constexpr auto operator()(T &&...t) const {                                    \
      return (... OP t);                                                                           \
    }                                                                                              \
  };                                                                                               \
  struct NAME##_binary_rfold {                                                                     \
    template <class U, class... T>                                                                 \
    XTE_HOST_DEVICE constexpr auto operator()(U &&u, T &&...t) const {                             \
      return (t OP... OP u);                                                                       \
    }                                                                                              \
  };                                                                                               \
  struct NAME##_binary_lfold {                                                                     \
    template <class U, class... T>                                                                 \
    XTE_HOST_DEVICE constexpr auto operator()(U &&u, T &&...t) const {                             \
      return (u OP... OP t);                                                                       \
    }                                                                                              \
  }

XTE_FOLD_OP(plus, +);
XTE_FOLD_OP(minus, -);
XTE_FOLD_OP(multiplies, *);
XTE_FOLD_OP(divides, /);
XTE_FOLD_OP(modulus, %);

XTE_FOLD_OP(plus_assign, +=);
XTE_FOLD_OP(minus_assign, -=);
XTE_FOLD_OP(multiplies_assign, *=);
XTE_FOLD_OP(divides_assign, /=);
XTE_FOLD_OP(modulus_assign, %=);

XTE_FOLD_OP(bit_and, &);
XTE_FOLD_OP(bit_or, |);
XTE_FOLD_OP(bit_xor, ^);
XTE_FOLD_OP(left_shift, <<);
XTE_FOLD_OP(right_shift, >>);

XTE_FOLD_OP(bit_and_assign, &=);
XTE_FOLD_OP(bit_or_assign, |=);
XTE_FOLD_OP(bit_xor_assign, ^=);
XTE_FOLD_OP(left_shift_assign, <<=);
XTE_FOLD_OP(right_shift_assign, >>=);

XTE_FOLD_OP(logical_and, &&);
XTE_FOLD_OP(logical_or, ||);

XTE_FOLD_OP(equal_to, ==);
XTE_FOLD_OP(not_equal_to, !=);
XTE_FOLD_OP(greater, >);
XTE_FOLD_OP(less, <);
XTE_FOLD_OP(greater_equal, >=);
XTE_FOLD_OP(less_equal, <=);

#undef XTE_FOLD_OP

/**********/
/** Meta **/
/**********/

template <class Fn, class Arg>
struct bound_fn {

  template <class T>
  XTE_HOST_DEVICE constexpr decltype(auto) operator()(T &&arg) {
    return fn_(arg_, static_cast<T &&>(arg));
  }

  Fn fn_;
  Arg arg_;
};

template <class Fn, class Arg>
XTE_HOST_DEVICE constexpr auto bind(Fn const &fn, Arg const &arg) {
  return bound_fn<Fn, Arg>{ fn, arg };
}

} // end namespace xte
