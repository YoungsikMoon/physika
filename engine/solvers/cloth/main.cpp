// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "core/vsim.h"
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
int wmain(int argc, wchar_t **argv) {
  _setmode(_fileno(stdout), _O_BINARY);
#else
int main(int argc, char **argv) {
#endif
  try {
    if (argc != 3 && argc != 6) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    physika::cloth::solve(input, argv[2], argc == 6 ? argv[3] : std::filesystem::path{},
                          argc == 6 ? std::stoul(argv[4]) : UINT32_MAX,
                          argc == 6 ? std::stoul(argv[5]) : 1, nullptr);
  } catch (const physika::core::Error &e) {
    std::cerr << "ERROR " << physika::core::vsim::error_json(e) << "\n";
    return e.code == "gpu.absent" ? 77 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
