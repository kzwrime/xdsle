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

#include <xte/algorithm/prefer.hpp>
#include <xte/config.hpp>

#include <xte/util/type_traits.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdouble-promotion"

//
// CUDA compatible print and printf
//

namespace xte {

XTE_HOST_DEVICE
int num_digits(int x) {
  return (
      x < 10
          ? 1
          : (x < 100
                 ? 2
                 : (x < 1000 ? 3
                             : (x < 10000
                                    ? 4
                                    : (x < 100000
                                           ? 5
                                           : (x < 1000000
                                                  ? 6
                                                  : (x < 10000000
                                                         ? 7
                                                         : (x < 100000000
                                                                ? 8
                                                                : (x < 1000000000 ? 9 : 10)))))))));
}

//
// print dispatcher
//

XTE_HOST_DEVICE
void print(char c) {
  printf("%c", c);
}

XTE_HOST_DEVICE
void print(signed char a) {
  printf("%d", static_cast<int>(a));
}

XTE_HOST_DEVICE
void print(unsigned char a) {
  printf("%u", static_cast<unsigned int>(a));
}

XTE_HOST_DEVICE
void print(short a) {
  printf("%hd", a);
}

XTE_HOST_DEVICE
void print(unsigned short a) {
  printf("%hu", a);
}

XTE_HOST_DEVICE
void print(int a) {
  printf("%d", a);
}

XTE_HOST_DEVICE
void print(unsigned int a) {
  printf("%u", a);
}

XTE_HOST_DEVICE
void print(long a) {
  printf("%ld", a);
}

XTE_HOST_DEVICE
void print(unsigned long a) {
  printf("%lu", a);
}

XTE_HOST_DEVICE
void print(long long a) {
  printf("%lld", a);
}

XTE_HOST_DEVICE
void print(unsigned long long a) {
  printf("%llu", a);
}

XTE_HOST_DEVICE
void print(float a) {
  printf("%f", a);
}

XTE_HOST_DEVICE
void print(double a) {
  printf("%f", a);
}

XTE_HOST_DEVICE
void println(char c) {
  printf("%c\n", c);
}

XTE_HOST_DEVICE
void println(signed char a) {
  printf("%d\n", static_cast<int>(a));
}

XTE_HOST_DEVICE
void println(unsigned char a) {
  printf("%u\n", static_cast<unsigned int>(a));
}

XTE_HOST_DEVICE
void println(short a) {
  printf("%hd\n", a);
}

XTE_HOST_DEVICE
void println(unsigned short a) {
  printf("%hu\n", a);
}

XTE_HOST_DEVICE
void println(int a) {
  printf("%d\n", a);
}

XTE_HOST_DEVICE
void println(unsigned int a) {
  printf("%u\n", a);
}

XTE_HOST_DEVICE
void println(long a) {
  printf("%ld\n", a);
}

XTE_HOST_DEVICE
void println(unsigned long a) {
  printf("%lu\n", a);
}

XTE_HOST_DEVICE
void println(long long a) {
  printf("%lld\n", a);
}

XTE_HOST_DEVICE
void println(unsigned long long a) {
  printf("%llu\n", a);
}

XTE_HOST_DEVICE
void println(float a) {
  printf("%f\n", a);
}

XTE_HOST_DEVICE
void println(double a) {
  printf("%f\n", a);
}

template <class... T>
XTE_HOST_DEVICE void print(char const *format, T const &...t) {
  printf(format, t...);
}

XTE_HOST_DEVICE
void print(char const *format) {
  printf("%s", format);
}

#ifdef XTE_ENABLE_AVX2

template <class T, __XTE_REQUIRES(getVectorTypeInfo<T>::vector_type == VectorTypeEnum::AVX)>
XTE_HOST_DEVICE void print(T x) {
  using vec_type_info = getVectorTypeInfo<T>;
  using element_type = typename vec_type_info::element_type;
  element_type values[vec_type_info::size];
  for (int i = 0; i < vec_type_info::size; i++) {
    values[i] = reinterpret_cast<element_type *>(&x)[i];
  }

  printf("(");
  XTE_UNROLL
  for (int i = 0; i < vec_type_info::size; i++) {
    print(values[i]);
    if (i != vec_type_info::size - 1) {
      print(", ");
    }
  }
  printf(")");
}

#endif

//
// pretty printing
//

XTE_HOST_DEVICE void pretty_print(bool const &v) {
  printf("%*d", 3, int(v));
}

XTE_HOST_DEVICE void pretty_print(int32_t const &v) {
  printf("%*d", 5, v);
}

XTE_HOST_DEVICE void pretty_print(uint32_t const &v) {
  printf("%*d", 5, v);
}

XTE_HOST_DEVICE void pretty_print(int64_t const &v) {
  printf("%*lld", 5, static_cast<long long>(v));
}

XTE_HOST_DEVICE void pretty_print(uint64_t const &v) {
  printf("%*llu", 5, static_cast<unsigned long long>(v));
}

// XTE_HOST_DEVICE void pretty_print(half_t const &v) {
//   printf("%*.2f", 8, float(v));
// }

XTE_HOST_DEVICE void pretty_print(float const &v) {
  printf("%*.2e", 10, v);
}

XTE_HOST_DEVICE void pretty_print(double const &v) {
  printf("%*.3e", 11, v);
}

} // end namespace xte
#pragma GCC diagnostic pop
