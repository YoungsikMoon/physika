// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/device.h"
#include <filesystem>
#include <iosfwd>

namespace physika::cloth {
// A tick starts a frame. UINT32_MAX reports completed work within a frame or setup.
using Progress = void (*)(uint32_t tick);
using Path = std::filesystem::path;
std::string solve(std::istream &, const Path &, const Path &, uint32_t, uint32_t, gpu::Session *, Progress = nullptr);
}
