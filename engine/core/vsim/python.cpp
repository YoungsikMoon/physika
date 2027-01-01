// SPDX-License-Identifier: MIT OR Apache-2.0
#include "json.h"
#include "export/mist.h"
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API void physika_digest(const void *data, size_t size,
                        physika::core::Hash *out) noexcept {
  *out = physika::core::hash({data, size});
}

API int physika_shape_valid(const void *data, size_t size) noexcept {
  try {
    physika::core::decode_shape({data, size});
    return 1;
  } catch (...) {
    return 0;
  }
}

namespace physika::core::vsim {
std::string finish_scene(const std::filesystem::path &);
std::string scan(const std::filesystem::path &, bool);
}

// Return owned UTF-8 across the boundary, including on Windows where
// Python and the native library can use different allocators.
template <class Fn> static char *result(Fn fn) noexcept {
  try {
    auto text = fn();
    auto p = new char[text.size() + 1];
    return std::strcpy(p, text.c_str());
  } catch (const std::exception &e) {
    auto p = new (std::nothrow) char[std::strlen(e.what()) + 2];
    if (p) {
      p[0] = '!';
      std::strcpy(p + 1, e.what());
    }
    return p;
  } catch (...) {
    return nullptr;
  }
}
API char *physika_scene_index(const char *path) noexcept {
  return result([&] {
    return physika::core::vsim::finish_scene(std::filesystem::u8path(path));
  });
}

API char *physika_scan(const char *path, int fingerprints) noexcept {
  return result([&] {
    try {
      return physika::core::vsim::scan(std::filesystem::u8path(path), fingerprints != 0);
    } catch (const physika::core::Error &e) {
      // Only a positive format diagnosis permits pruning a stopped take.
      if (e.code != "vsim.invalid") throw;
      return std::string("?") + e.what();
    }
  });
}

// A column read needs only locations. Avoid materializing one Python
// dictionary per birth in a frame that carries the full initial lineage.
API char *physika_columns(const char *data, size_t size) noexcept {
  using namespace physika::core::vsim;
  return result([&] {
    Json doc({data, size});
    Output out;
    auto row = out.obj();
    for (auto key : {"tick", "tables", "grids"})
      out.put(row, key, doc.root()[key]);
    return out.dump(row);
  });
}

API char *physika_liquid_mist_grid(const char *path,double h,const double *rows,size_t count,
                                    double x,double y,double z,unsigned velocityBytes) noexcept {
  return result([&] {
    physika::vdb::mist(std::filesystem::u8path(path),h,rows,count,{x,y,z},velocityBytes);
    return std::string{};
  });
}

API void physika_free(char *p) noexcept { delete[] p; }
