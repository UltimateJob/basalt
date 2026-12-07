#include <iostream>

#include "basalt/version.hpp"

int main() {
  std::cout << "basalt " << basalt::kVersion << '\n';
  return 0;
}