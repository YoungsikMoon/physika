// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <map>
#include "physika.h"
#include <string>
#include <string_view>
#include <filesystem>
#include <functional>

// Private CLI metadata. Simulation, I/O and sampling use the public ABI.
namespace physika::gpu { struct Session; }
namespace physika::cli {
int replay(vs_world &, uint32_t threads, gpu::Session *, std::string_view manifest,
           std::string_view scene, std::string_view checkpoint, int64_t tick,
           const vs_callbacks &, vs_error *);
void use_session(vs_world &, gpu::Session *);
void budget_output(vs_world &, uint64_t bytes);
void prepare_export(vs_world &, std::string_view module);
uint64_t disk_left(const vs_world &);
void charge_output(vs_world &, uint64_t bytes);
void copy_prefix(vs_world &, const std::filesystem::path &, const std::filesystem::path &, int64_t);
bool host_sampled(const vs_world &);
bool can_go_on(const vs_world &);
// Called before each block of a frame, with its bytes.
void before_frames(vs_world &, std::function<void(uint64_t)>);
// The checkpoints that vs_save has written and that are still there, with their
// bytes. Forget one when its files go. Its bytes come back if they are free.
const std::map<int64_t, uint64_t> &checkpoints(const vs_world &);
void retire_checkpoint(vs_world &, int64_t tick, bool freed);
bool between_frames(const vs_world &);
int64_t last_tick(const vs_world &);
std::map<std::string,double> metrics(const vs_world &);
std::string diagnostics(const vs_world &);
}
