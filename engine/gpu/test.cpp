// SPDX-License-Identifier: MIT OR Apache-2.0
#include "backend.h"
#include "timing.h"
#include <limits>
#include "increment.h"
#include <iostream>
#include <future>
using namespace physika::gpu;
void check(bool ok) {
  if (!ok) throw std::runtime_error("GPU test failed");
}
template <class F>
void rejects(F f) {
  try {
    f();
  } catch (const physika::core::Error&) {
    return;
  }
  check(false);
}
void test(Device& d, Value host) {
  Kernel k{"increment", embedded::increment, {1, 1, 1}, 1};
  auto conflict = k;
  ++conflict.bindings;
  rejects([&] { d.warm_group({k, conflict}); });
  d.warm_group({k, k});
  d.warm(k);
  rejects([&] {
    auto bad = k;
    bad.bindings++;
    d.warm(bad);
  });
  rejects([&] { d.cost({4, Memory::device, 128}); });
  auto in = d.allocate({16, Memory::upload}), out = d.allocate({16, Memory::readback}),
       buf = d.allocate({16, Memory::device, VS_VERTEX | VS_STORAGE | VS_INDEX | VS_TRANSFER_SRC});
  check(!buf->mapped() && in->mapped() && out->mapped());
  for (int i = 0; i < 4; i++) static_cast<unsigned*>(in->mapped())[i] = i;
  auto& e = d.executor();
  auto p = buf->view();
  Dispatch inc{"increment", {4, 1, 1}, {p}};
  Chunks c{{"upload", 4, {Copy{in->view(), p}, Barrier{}}},
           {"inc", 4, {inc, Barrier{}}},
           {"read", 4, {Copy{p, out->view()}}}};
  rejects([&] {
    auto bad = c;
    bad[1].units = 0;
    e.run(bad, 0, 0, {});
  });
  rejects([&] {
    auto bad = inc;
    bad.bindings[0].bytes++;
    e.run({{"bad", 1, {bad}}}, 0, 0, {});
  });
  rejects([&] {
    auto bad = inc;
    bad.groups = {65535, 65535, 2};
    e.run({{"bad", 1, {bad}}}, 0, 0, {});
  });
  rejects([&] { e.run({{"bad", 1, {Copy{p, p}}}}, 0, 0, {}); });
  check(!d.completed());
  size_t calls = 0;
  auto r = e.run(c, 0, host, [&](Progress x) { return x.submitted == ++calls; });
  check(!r.cancelled && calls == 3);
  d.wait(r.signal);
  for (int i = 0; i < 4; i++) check(static_cast<unsigned*>(out->mapped())[i] == i + 1);
  auto samples = e.collect();
  check(samples.size() == 3 && samples[1].kind == "inc" && samples[1].nanoseconds > 0 &&
        e.collect().empty());
  std::cout << d.limits().device << " " << d.limits().driver << " increment " << samples[1].nanoseconds
            << " ns" << std::endl;
  auto cancel = [](Progress) { return false; };
  auto a = e.run(Chunks(300, c[1]), r.signal, 0, cancel);
  check(a.cancelled && a.submitted <= batch_limit && a.submitted > 0 && d.completed() == a.signal);
  auto b = e.run({c[2]}, a.signal, 0, cancel);
  check(b.cancelled && b.submitted == 1 && d.completed() == b.signal);
  check(static_cast<unsigned*>(out->mapped())[0] == 1 + a.submitted);
  check(e.collect().size() == 1 + a.submitted);
  // Reuse both slots repeatedly and drain through a partial timeline wait.
  auto many = e.run(Chunks(3 * batch_limit + 1, c[1]), b.signal, 0, {});
  d.wait(many.signal - 1);
  auto early = e.collect();
  auto final = e.run({c[2]}, many.signal, 0, {});
  d.wait(final.signal);
  check(early.size() + e.collect().size() == many.submitted + 1);
  check(static_cast<unsigned*>(out->mapped())[0] == 1 + a.submitted + many.submitted);
  // Dependent dispatches in a single chunk must observe one another,
  // including across transfers that split a serial compute encoder.
  Chunk chain{"chain", 4, {inc, Barrier{}, inc, Barrier{}, Copy{p, out->view()},
                           Barrier{}, inc, Barrier{}, inc, Barrier{}}};
  auto linked = e.run({chain}, final.signal, 0, {});
  d.wait(linked.signal);
  auto before = 1 + a.submitted + many.submitted;
  check(static_cast<unsigned*>(out->mapped())[0] == before + 2);
  auto read = e.run({c[2]}, linked.signal, 0, {});
  d.wait(read.signal);
  check(static_cast<unsigned*>(out->mapped())[0] == before + 4 && e.collect().size() == 2);
  // Scale a measured chunk beyond the budget. Its compute / copy /
  // compute sequence still has one receipt and one timing sample.
  chain.units = UINT32_MAX;
  auto split = e.run({chain}, read.signal, 0, {});
  d.wait(split.signal);
  check(split.signal == read.signal + 1 && e.collect().size() == 1);
  check(static_cast<unsigned*>(out->mapped())[0] == before + 6);
  auto verify = e.run({c[2]}, split.signal, 0, {});
  d.wait(verify.signal);
  check(static_cast<unsigned*>(out->mapped())[0] == before + 8 && e.collect().size() == 1);
  // Independent slices of different widths share a timestamp only after
  // calibration, and only while both fit the live submission budget.
  auto x = d.allocate({8, Memory::upload}), y = d.allocate({4, Memory::upload});
  static_cast<unsigned*>(x->mapped())[0] = static_cast<unsigned*>(x->mapped())[1] = 0;
  *static_cast<unsigned*>(y->mapped()) = 0;
  Chunks pair{{"pair", 1, {Dispatch{"increment", {2, 1, 1}, {x->view()}}}},
              {"pair", 1, {Dispatch{"increment", {1, 1, 1}, {y->view()}}, Barrier{}}}};
  auto& backend = static_cast<Backend&>(d);
  double budget = backend.budget_ns;
  auto measure = [&] {
    auto receipt = e.run(pair, d.completed(), 0, {});
    d.wait(receipt.signal);
    check(receipt.submitted == 2);
    return e.collect();
  };
  pair[0].independent = pair[1].independent = true;
  check(measure().size() == 2);
  backend.budget_ns = 1e12;
  pair[0].independent = pair[1].independent = false;
  check(measure().size() == 2); // Same labels alone do not imply independence.
  pair[0].independent = pair[1].independent = true;
  // One dispatch may account for the entire interval. A later pair
  // separated by barriers still needs the full standalone budget.
  const auto standalone = backend.predicted_ns(pair.front());
  auto joined = measure();
  check(joined.size() == 1 && joined.front().units == 2 && joined.front().nanoseconds > 0);
  check(backend.predicted_ns(pair.front()) == std::max(standalone, double(joined.front().nanoseconds)));
  backend.budget_ns = 1;
  check(measure().size() == 2);
  // A very cheap cold slice must not conceal later expensive work
  // even when every subsequent sample is joined.
  backend.budget_ns = 1e12;
  for (auto& c : pair) { c.kind = "cheap"; c.units = UINT32_MAX / 2; }
  check(measure().size() == 2);
  for (auto& c : pair) c.units = 1;
  auto expensive = measure();
  check(expensive.size() == 1 &&
        backend.predicted_ns(pair.front()) >= expensive.front().nanoseconds);
  backend.budget_ns = budget;
  check(*static_cast<unsigned*>(x->mapped()) == 6 && *static_cast<unsigned*>(y->mapped()) == 6);
  check(static_cast<unsigned*>(x->mapped())[1] == 6);
  // A short tail is already timed alone. It must not consume the
  // periodic sample of a long run of otherwise joined pairs.
  backend.budget_ns = 1e12;
  unsigned singles = 0;
  for (int i = 0; i < 70; ++i) {
    if (i % 30 == 28) { // Four slices above, then 28 pairs before the first tail.
      auto tail = e.run({pair.back()}, d.completed(), 0, {});
      d.wait(tail.signal);
      check(e.collect().size() == 1);
    }
    singles += measure().size() == 2;
  }
  check(singles > 0 && singles < 10);
  pair.front().units = 2;
  check(measure().size() == 2); // A partial tail gets its own rate.
  backend.budget_ns = budget;
  d.wait_host(host);
}
// Exercise the production decoders even on CPU-only test machines.
void test_timing() {
  using namespace timing;
  constexpr uint64_t wall = 9000;
  auto buffer = buffer_ns(1, 1.000004, wall);
  check(buffer >= 3999 && buffer <= 4000);
  check(buffer_ns(0, 1, wall) == wall && buffer_ns(2, 1, wall) == wall);
  check(buffer_ns(1, std::numeric_limits<double>::quiet_NaN(), wall) == wall);
  check(buffer_ns(1, std::numeric_limits<double>::infinity(), wall) == wall);
  struct Sample { uint64_t timestamp; };
  Sample pairs[] = {{10}, {20}, {30000}, {1458}, {0}, {8}, {8}, {8}, {9}, {UINT64_MAX},
                    {2}, {UINT64_MAX - 1}, {15}, {20}};
  uint64_t times[7]{};
  auto decode = [&](size_t bytes, double period) {
    metal_samples(pairs, bytes, period, buffer, times, 7);
  };
  decode(sizeof(pairs), calibration(1, 2, 21, 12));
  check(times[0] == 20 && times[6] == 10);
  for (size_t i = 1; i < 6; ++i) check(times[i] == buffer);
  for (auto bytes : {size_t(0), sizeof(pairs) - 1, sizeof(pairs)}) {
    decode(bytes, bytes == sizeof(pairs) ? calibration(1, 9, 2, 8) : 2);
    for (auto ns : times) check(ns == buffer);
  }
  check(!calibration(0, 2, 3, 4) && !calibration(1, 2, 1, 3));
  check(vulkan_ns(252, 4, 255, 2, buffer) == 16);
  check(vulkan_ns(20, 10, UINT64_MAX, 2, buffer) == buffer);
  check(vulkan_ns(10, 10, UINT64_MAX, 2, buffer) == buffer);
  check(vulkan_ns(0, 10, UINT64_MAX, 2, buffer) == buffer);
  uint64_t edge[] = {169, 160, 161, 170};
  vulkan_samples(edge, 2, UINT64_MAX, 1, wall);
  check(edge[0] == wall && edge[1] == 9);
  uint64_t middle[] = {250, 252, 254, 253, 2, 5};
  vulkan_samples(middle, 3, 255, 1, wall);
  check(middle[0] == 2 && middle[1] == 11 && middle[2] == 3);
}
int main() {
  test_timing();
  try {
#ifdef __APPLE__
    // Force regrouping even on a 1024-thread pipeline. A split must
    // advance by the logical width and visit every word exactly once.
    {
      auto device = open();
      device->warm({"increment", embedded::increment, {2048, 1, 1}, 1, Group::independent});
      check(device->group_width("increment") < 2048);
      auto words = device->allocate({4096 * 4, Memory::upload});
      auto data = static_cast<uint32_t*>(words->mapped());
      std::fill_n(data, 4096, 0);
      Chunk work{"wide", 1, {Dispatch{"increment", {2, 1, 1}, {words->view()}}}};
      static_cast<Backend&>(*device).budget_scale = .5;
      device->wait(device->executor().run({work}, 0, 0, {}).signal);
      check(std::all_of(data, data + 4096, [](auto x) { return x == 1; }));
    }
#endif
    auto owner = open();
    test(*owner, 0);
    auto h = static_cast<Backend&>(*owner).borrow();
    rejects([&] {
      auto invalid = h;
      invalid.device = nullptr;
      open(&invalid);
    });
    if (h.api == 2) rejects([&] {
      auto invalid = h;
      invalid.device = h.host_timeline;
      open(&invalid);
    });
    if (h.api == 1) {
      // Independent devices share the loader and instance, never the queue.
      auto peer = open();
      auto other = static_cast<Backend&>(*peer).borrow();
      check(other.instance == h.instance && other.device != h.device && other.queue != h.queue);
    }
    auto guest = open(&h);
    check(guest->timeline() != owner->timeline());
    test(*guest, owner->completed());
    // Wait for a future release, then advance the host from its own queue.
    auto value = owner->completed() + 1;
    auto waiting = std::async(std::launch::async, [&] { guest->wait_host(value); });
    check(waiting.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout);
    auto r = owner->executor().run({{"fence", 1, {Barrier{}}}}, 0, 0, {});
    check(r.signal == value);
    waiting.get();
    owner->wait(value);
    check(owner->executor().collect().size() == 1);
    guest.reset();
    owner->wait(owner->completed());
  } catch (const physika::core::Error& e) {
    std::cerr << e.path << " " << e.what() << std::endl;
    return e.code == "gpu.absent" ? 77 : 1;
  }
}
