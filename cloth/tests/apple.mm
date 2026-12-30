// SPDX-License-Identifier: MIT OR Apache-2.0
// What becomes of a frame when Metal gives nothing or macOS ends the work: each call that can fail fails here in turn, at
// each place where it is used. The library has to say so or to go on, and the next frame has to be as if nothing had been.
#include "../include/physika_cloth.h"
#include "../include/physika_hair.h"
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <vector>
static int calls, from, times; // the calls from `from` on fail, so many
static bool fails() { return ++calls >= from && calls < from + times; }
enum Stage { Guides, Deposit, Fill, Contacts, Cells, Other, Stages };
static struct Limits {
  std::map<id, Stage> pipelines;
  std::set<id> refused;
  id open = nil;
  Stage stage = Other;
  bool enforce = false, cleared = false;
  int rejected = 0, large[Stages]{}, retried[Stages]{};

  void begin(id command) {
    // A queued command can be drained without a status read after an end.
    // Its address can then be reused by the new queue.
    refused.erase(command);
    open = command;
  }
  void launch(NSUInteger width) {
    if (width > (stage == Guides || stage == Deposit ? 256u : 4096u)) {
      large[stage]++;
      // The first oversized begin_ still has an empty grid. Interrupt
      // the buffer that deposits into it, then enforce every retry size.
      if (enforce && (stage == Deposit || rejected)) refused.insert(open);
    }
    if (rejected) {
      if (stage == Fill && !retried[Guides]) cleared = true;
      retried[stage]++;
    }
  }
  bool ended(id command) {
    if (!refused.erase(command)) return false;
    rejected++;
    return true;
  }
} *limits;
static IMP real[5];
static id buffer(id me, SEL what, NSUInteger bytes, MTLResourceOptions how) { return fails() ? nil : ((id(*)(id, SEL, NSUInteger, MTLResourceOptions))real[0])(me, what, bytes, how); }
static id queue(id me, SEL what) { return fails() ? nil : ((id(*)(id, SEL))real[1])(me, what); }
static id fence(id me, SEL what) { return fails() ? nil : ((id(*)(id, SEL))real[2])(me, what); }
static id commands(id me, SEL what) {
  id command = fails() ? nil : ((id(*)(id, SEL))real[3])(me, what);
  if (limits) limits->begin(command);
  return command;
}
static MTLCommandBufferStatus status(id me, SEL what) {
  auto got = ((MTLCommandBufferStatus(*)(id, SEL))real[4])(me, what);
  if (got == MTLCommandBufferStatusCompleted && (fails() || (limits && limits->ended(me))))
    return MTLCommandBufferStatusError;
  return got;
}
static IMP makePipeline, selectPipeline, dispatch;
static id pipeline(id me, SEL what, id<MTLFunction> function, NSError **error) {
  id made = ((id(*)(id, SEL, id<MTLFunction>, NSError **))makePipeline)(me, what, function, error);
  NSString *name = function.name;
  Stage stage = Other;
  if ([name isEqualToString:@"touch_"]) stage = Contacts;
  else if ([name isEqualToString:@"settle_"]) stage = Cells;
  else if ([name isEqualToString:@"lay_"]) stage = Deposit;
  else if ([name isEqualToString:@"fill"]) stage = Fill;
  else for (NSString *guide in @[@"begin_", @"meet_", @"side_", @"solve_", @"guard_", @"look_"])
    if ([name isEqualToString:guide]) { stage = Guides; break; }
  limits->pipelines[made] = stage;
  return made;
}
static void usePipeline(id me, SEL what, id<MTLComputePipelineState> pipeline) {
  limits->stage = limits->pipelines.at(pipeline);
  ((void(*)(id, SEL, id<MTLComputePipelineState>))selectPipeline)(me, what, pipeline);
}
static void limit(id me, SEL what, MTLSize groups, MTLSize threads) {
  limits->launch(groups.width * threads.width);
  ((void(*)(id, SEL, MTLSize, MTLSize))dispatch)(me, what, groups, threads);
}
static int bad;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what), bad += !ok; }

enum { N = 16, P = (N + 1) * (N + 1) };
static constexpr double frame_seconds = 1. / 24;
struct Frame {
  std::vector<double> x = std::vector<double>(3 * P), v = std::vector<double>(3 * P);
  cloth_report report{sizeof(cloth_report)};
  bool matches(const Frame &b) const {
    return !std::memcmp(x.data(), b.x.data(), 3 * P * sizeof(double)) &&
           !std::memcmp(v.data(), b.v.data(), 3 * P * sizeof(double));
  }
  bool same(const Frame &want, const char *what, int at, int frame) const {
    for (int k : {0, 1}) {
      const auto &a = k ? v : x, &b = k ? want.v : want.x;
      for (int j = 0; j < 3 * P; j++)
        if (std::memcmp(&a[j], &b[j], sizeof(double))) {
          fprintf(stderr, "%s #%d frame %d first difference %s[%d].%c got %a expected %a, delta %.9g %s, steps %d/%d unsolved %d/%d\n",
                  what, at, frame, k ? "v" : "x", j / 3, "xyz"[j % 3], a[j], b[j], a[j] - b[j], k ? "m/s" : "m", report.steps, want.report.steps,
                  report.unsolved, want.report.unsolved);
          return false;
        }
    }
    return true;
  }
};
// Any bake on Metal can differ a little when repeated, interrupted or not:
// 3 of 1,659 pairs each on an M5 Max on December 29, by at most 1.5e-6 m and
// 7.8e-6 m in velocity over a frame. One repeat proves nothing at that rate,
// so size and number decide.
struct RepeatDifferences {
  int frames = 0;
  double metres = 0;

  bool allow(const Frame &trial, const Frame &want) {
    constexpr double limit = 1e-5;
    if (frames >= 8) return false;
    double widest = 0;
    for (bool velocity : {false, true}) {
      const auto &a = velocity ? trial.v : trial.x;
      const auto &b = velocity ? want.v : want.x;
      for (int j = 0; j < 3 * P; j += 3) {
        double distance = std::hypot(a[j] - b[j], a[j + 1] - b[j + 1], a[j + 2] - b[j + 2]) *
                          (velocity ? frame_seconds : 1.);
        if (!std::isfinite(distance) || distance > limit) return false;
        widest = std::max(widest, distance);
      }
    }
    frames++;
    metres = std::max(metres, widest);
    return true;
  }

  void print() const {
    if (frames) printf("KNOWN Mac repeat difference %d %.9g\n", frames, metres);
  }
};
struct Sheet : Frame { // falls on a block
  std::vector<double> block = std::vector<double>(24);
  std::vector<int> tri;
  cloth_solver *a = nullptr;
  Sheet() {
    static const int side[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5};
    for (int i = 0; i < P; i++)
      x[3 * i] = i / (N + 1) * .02, x[3 * i + 1] = i % (N + 1) * .02, x[3 * i + 2] = .505;
    for (int i = 0; i < N * N; i++) {
      int p = i / N * (N + 1) + i % N, q = p + N + 1;
      for (int k : {p, q, q + 1, p, q + 1, p + 1})
        tri.push_back(k);
    }
    for (int i = 0; i < 8; i++)
      block[3 * i] = i & 1 ? .2 : .08, block[3 * i + 1] = i & 2 ? .2 : .08, block[3 * i + 2] = i & 4 ? .5 : .3;
    cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3, .drag = 1};
    cloth_scene s = {.size = sizeof s, .points = P, .triangles = 2 * N * N, .fabrics = 1, .body_points = 8, .body_triangles = 12, .rest = x.data(),
                     .triangle = tri.data(), .fabric = &f, .body = block.data(), .body_triangle = side, .body_thickness = 1e-3};
    cloth_options o = {.size = sizeof o, .device = "metal", .threads = 2};
    a = cloth_new(&s, &o);
  }
  ~Sheet() { cloth_free(a); }
  int step() {
    cloth_motion m = {.size = sizeof m, .seconds = frame_seconds, .gravity = {0, 0, -9.81}};
    int got = cloth_step(a, &m, &report);
    cloth_read(a, x.data(), v.data());
    return got;
  }
};

static bool restored(const Frame &trial, const Frame &want, const char *what, int at, int frame, RepeatDifferences &repeats) {
  return trial.same(want, what, at, frame) || repeats.allow(trial, want);
}

// Called with the status hook installed. End a command after work has begun, including on the retry.
static void hair() {
  calls = 0, from = 1 << 30, times = 0;
  int first[] = {0, 4};
  double x[] = {0,0,0, .01,0,0, .02,0,0, .03,0,0};
  hair_scene s{.size = sizeof s, .hairs = 1, .points = 4, .first = first, .point = x, .fibre = {.diameter = 74e-6, .damping = .002}};
  int stop = 0;
  hair_options o{.size = sizeof o, .device = "metal", .threads = 2, .go_on = [](void *p) {
    int &left = *(int *)p;
    return int(!left || --left);
  }, .user = &stop};
  hair_solver *a = hair_new(&s, &o);
  check(a && !strcmp(hair_device(a), "metal"), "a single hair runs on Metal when requested");
  if (!a) return;
  auto state = [&] {
    std::vector<char> b(hair_save(a, nullptr, 0));
    check(!b.empty() && hair_save(a, b.data(), b.size()) == b.size(), "hair checkpoint");
    return b;
  };
  double root[] = {0, .001, 0};
  hair_motion m{.size = sizeof m, .seconds = 1 / 24., .root = root, .gravity = {0,0,-9.81}};
  auto step = [&] { return hair_step(a, &m, nullptr); };
  check(step() == CLOTH_OK, "hair warm-up");
  auto start = state();
  root[1] = .002;
  check(step() == CLOTH_OK, "hair reference");
  auto right = state();
  check(right != start && hair_load(a, start.data(), start.size()) == CLOTH_OK, "return to a moving frame");
  calls = 0, from = 1, times = 1, stop = 2;
  check(step() == CLOTH_STOPPED && state() == start, "cancellation survives an error when draining the queue");
  calls = 0, from = 2, times = 1;
  check(step() == CLOTH_OK && calls >= 2 && state() == right, "interrupted hair frame repeats exactly");
  check(hair_load(a, start.data(), start.size()) == CLOTH_OK, "restore the moving frame");
  calls = 0, from = 2, times = 2;
  check(step() == CLOTH_FAILED && strstr(cloth_error(), "macOS"), "two interruptions are reported");
  check(state() == start, "no part of the failed hair frame was committed");
  times = 0;
  check(step() == CLOTH_OK && state() == right, "hair continues after interruption");
  hair_free(a);

  // A plate moves through several sets of collision bins. Interrupt late,
  // after their membership and the region they cover have both changed.
  double plate[] = {-.01,-.02,-.002, .05,-.02,-.002, .02,.04,-.002};
  int triangle[] = {0,1,2};
  s.body_points = 3, s.body_triangles = 1, s.body = plate, s.body_triangle = triangle;
  a = hair_new(&s, &o);
  check(a != nullptr, "hair over a moving plate");
  if (!a) return;
  start = state();
  m.body = plate;
  for (int i = 2; i < 9; i += 3) plate[i] += .012;
  calls = 0;
  check(step() == CLOTH_OK, "plate reference");
  int last = calls;
  right = state();
  check(hair_load(a, start.data(), start.size()) == CLOTH_OK, "restore hair and plate");
  calls = 0, from = last, times = 1;
  check(step() == CLOTH_OK && calls > last && state() == right, "retry restores collision bins for the moving plate");
  hair_free(a);
}

// The plate sweeps into the bristles. The final guide is always inside a separate box.
static void splitHair(id<MTLDevice> device, id<MTLCommandQueue> q) {
  constexpr int count = 2051;
  std::vector<int> starts(count + 1);
  std::vector<double> points(12 * count);
  double body[33] = {-.01, -.01, .030, .29, -.01, .030, -.01, .16, .030};
  for (int i = 0; i < 8; i++) {
    body[9 + 3 * i] = i & 1 ? .187 : .173;
    body[10 + 3 * i] = i & 2 ? .097 : .083;
    body[11 + 3 * i] = i & 4 ? .034 : -.007;
  }
  int faces[] = {0,1,2, 3,5,4,4,5,6, 7,8,9,8,10,9, 3,4,7,4,8,7, 5,9,6,6,9,10, 3,7,5,5,7,9, 4,6,8,6,10,8};
  for (int h = 0; h < count; h++) {
    starts[h + 1] = 4 * (h + 1);
    for (int j = 0; j < 4; j++) {
      double *p = points.data() + 12 * h + 3 * j;
      p[0] = h == count - 1 ? .179 : .002 * (h % 64);
      p[1] = h == count - 1 ? .091 : .002 * (h / 64);
      p[2] = .009 * j;
    }
  }
  hair_scene s{.size = sizeof s, .hairs = count, .points = starts.back(), .body_points = 11, .body_triangles = 13,
               .first = starts.data(), .point = points.data(), .fibre = {.diameter = 74e-6, .damping = .002},
               .body = body, .body_triangle = faces};
  hair_options o{.size = sizeof o, .threads = 2};
  calls = times = 0;
  hair_solver *a = hair_new(&s, &o);
  check(a && !strcmp(hair_device(a), "metal"), "a full dispatch uses Metal automatically");
  if (!a) return;
  auto state = [&] {
    std::vector<char> b(hair_save(a, nullptr, 0));
    check(!b.empty() && hair_save(a, b.data(), b.size()) == b.size(), "bristle checkpoint");
    return b;
  };
  hair_motion m{.size = sizeof m, .seconds = 1. / 384, .body = body, .gravity = {0,0,-9.81}};
  for (int i = 2; i < 9; i += 3) body[i] = .025;
  auto start = state();
  auto encoder = [[q commandBufferWithUnretainedReferences] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  Class cls = object_getClass(encoder);
  Method grid = class_getInstanceMethod(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:));
  Method set = class_getInstanceMethod(cls, @selector(setComputePipelineState:));
  Method make = class_getInstanceMethod(object_getClass(device), @selector(newComputePipelineStateWithFunction:error:));
  Method command = class_getInstanceMethod(object_getClass(q), @selector(commandBufferWithUnretainedReferences));
  [encoder endEncoding];
  Limits trial;
  limits = &trial;
  real[3] = method_setImplementation(command, (IMP)commands);
  makePipeline = method_setImplementation(make, (IMP)pipeline);
  selectPipeline = method_setImplementation(set, (IMP)usePipeline);
  dispatch = method_setImplementation(grid, (IMP)limit);
  hair_report r{.size = sizeof r}, retry{.size = sizeof retry};
  check(hair_step(a, &m, &r) == CLOTH_OK && r.turned > 0, "the plate turns the bristles");
  check(r.caught == 1 && r.caught_hair == count - 1 && r.through == 3, "the last guide is caught inside the box");
  check(trial.large[Guides] && trial.large[Contacts] && trial.large[Cells], "guides, contacts and cells exceed retry sizes");
  auto right = state();
  check(right != start && hair_load(a, start.data(), start.size()) == CLOTH_OK, "restore the bristles");
  trial.enforce = true;
  int got = hair_step(a, &m, &retry);
  method_setImplementation(grid, dispatch);
  method_setImplementation(set, selectPipeline);
  method_setImplementation(make, makePipeline);
  method_setImplementation(command, real[3]);
  limits = nullptr;
  check(trial.rejected == 1 && got == CLOTH_OK, "one interruption, then every dispatch fits");
  check(trial.cleared, "retry clears the deposited grid before starting the guides");
  check(trial.retried[Contacts] >= 3 && trial.retried[Cells] >= 3, "retry splits both the contacts and the grid into at least three pieces");
  check(state() == right, "smaller dispatches on retry give the identical checkpoint");
  // Wall-clock and GPU timings depend on how much work was discarded.
  check(retry.steps == r.steps && retry.rounds == r.rounds && retry.turned == r.turned && retry.unsolved == r.unsolved &&
        retry.through == r.through && retry.caught == r.caught && retry.caught_hair == r.caught_hair, "retry gives the identical hair report");
  hair_free(a);
}

int main() {
  @autoreleasepool {
    if (strncmp(cloth_devices(), "metal", 5))
      return puts("SKIP no card here"), 77;
    const int frames = 3;
    RepeatDifferences repeats;
    std::vector<Frame> right;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [device newCommandQueue];
    {
      Sheet one;
      for (int k = 0; k < frames; k++)
        check(one.step() == CLOTH_OK, "a frame"), right.push_back(one);
    }
    struct { const char *what; Class of; SEL name; IMP mine; } all[] = {
        {"memory", object_getClass(device), @selector(newBufferWithLength:options:), (IMP)buffer},
        {"a queue", object_getClass(device), @selector(newCommandQueue), (IMP)queue},
        {"a fence", object_getClass(device), @selector(newFence), (IMP)fence},
        {"a buffer of commands", object_getClass(q), @selector(commandBufferWithUnretainedReferences), (IMP)commands},
        {"work that macOS ends", object_getClass([q commandBuffer]), @selector(status), (IMP)status}};
    for (int k = 0; k < 5; k++) {
      Method m = class_getInstanceMethod(all[k].of, all[k].name);
      real[k] = method_setImplementation(m, all[k].mine);
      // How often is it called? End every buffer in turn. Sample the other calls.
      calls = 0, from = 1 << 30, times = 1;
      { Sheet one; one.step(); }
      const int often = calls;
      int told = 0, went = 0, wrong = 0, mismatches = 0;
      for (int at = 1; at <= often; at += k == 4 || at < 12 ? 1 : 1 + often / 25) {
        calls = 0, from = at;
        Sheet one;
        int got = one.a ? one.step() : CLOTH_FAILED;
        if (got == CLOTH_OK) went++;
        else if (told++; !*cloth_error()) wrong++;
        from = 1 << 30;
        if (!one.a) continue;
        if (got != CLOTH_OK && one.step() != CLOTH_OK) wrong++; // once more, now that all is well
        auto compare = [&](int frame) {
          if (!restored(one, right[frame - 1], all[k].what, at, frame, repeats)) {
            wrong++;
            mismatches++;
          }
        };
        compare(1);
        if (one.step() != CLOTH_OK) {
          fprintf(stderr, "%s #%d next frame failed: %s\n", all[k].what, at, cloth_error());
          wrong++;
        } else compare(2);
      }
      printf("     %s: called %d times in a frame. Without it %d frames were told to have failed (%s), %d went on\n", all[k].what, often, told, cloth_error(), went);
      if (wrong) fprintf(stderr, "%s: %d unequal frames, %d errors in failure handling\n", all[k].what, mismatches, wrong - mismatches);
      check(!wrong, "says so or goes on, with at most the ordinary cloth repeat difference");
      if (k == 4) {
        check(!told, "ended once it is done again");
        from = 40, times = 1 << 29, calls = 0;
        Sheet one;
        check(one.step() == CLOTH_FAILED && strstr(cloth_error(), "macOS"), cloth_error());
        from = 1 << 30;
        check(one.step() == CLOTH_OK && restored(one, right[0], all[k].what, 40, 1, repeats), "and the frame can be asked for again");
      }
      if (k == 4) hair(), splitHair(device, q);
      method_setImplementation(m, real[k]);
    }
    repeats.print();
  }
  return puts(bad ? "FAILED" : "passes"), bad != 0;
}
