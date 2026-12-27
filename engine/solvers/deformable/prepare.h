// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/device.h"

namespace physika::deformable {
enum class Preparation { sheet, contact, idle };
void warm(gpu::Device &, Preparation);
} // namespace physika::deformable
