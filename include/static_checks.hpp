#pragma once

#include "xte/config.hpp"

template <typename T>
constexpr bool is_close(T a, T b) {
  return std::abs(a - b) <=
         std::numeric_limits<T>::epsilon() * std::max(T{ 1 }, std::max(std::abs(a), std::abs(b)));
}
