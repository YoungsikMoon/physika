// SPDX-License-Identifier: MIT OR Apache-2.0
// What becomes of a frame when Metal gives nothing or macOS ends the work: each call that can fail fails here in turn, at
// each place where it is used. The library has to say so or to go on, and the next frame has to be as if nothing had been.
#include "../include/physika_cloth.h"
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
static int calls, from, times; // the calls from `from` on fail, so many
static bool fails() { return ++calls >= from && calls < from + times; }
static IMP real[5];
static id buffer(id me, SEL what, NSUInteger bytes, MTLResourceOptions how) { return fails() ? nil : ((id(*)(id, SEL, NSUInteger, MTLResourceOptions))real[0])(me, what, bytes, how); }
static id queue(id me, SEL what) { return fails() ? nil : ((id(*)(id, SEL))real[1])(me, what); }
static id fence(id me, SEL what) { return fails() ? nil : ((id(*)(id, SEL))real[2])(me, what); }
static id commands(id me, SEL what) { return fails() ? nil : ((id(*)(id, SEL))real[3])(me, what); }
static MTLCommandBufferStatus status(id me, SEL what) { return fails() ? MTLCommandBufferStatusError : ((MTLCommandBufferStatus(*)(id, SEL))real[4])(me, what); }
static int bad;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what), bad += !ok; }

enum { N = 16, P = (N + 1) * (N + 1) };
struct Sheet { // falls on a block
  std::vector<double> x = std::vector<double>(3 * P), block = std::vector<double>(24);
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
    cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
    int got = cloth_step(a, &m, nullptr);
    cloth_read(a, x.data(), nullptr);
    return got;
  }
};
int main() {
  @autoreleasepool {
    if (strncmp(cloth_devices(), "metal", 5))
      return puts("no card here"), 0;
    const int frames = 3;
    std::vector<std::vector<double>> right;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [device newCommandQueue];
    {
      Sheet one;
      for (int k = 0; k < frames; k++)
        check(one.step() == CLOTH_OK, "a frame"), right.push_back(one.x);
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
      // How often is it called? Then each of the first ones fails, and some later on.
      calls = 0, from = 1 << 30, times = 1;
      { Sheet one; one.step(); }
      const int often = calls;
      int told = 0, went = 0, wrong = 0;
      for (int at = 1; at <= often; at += at < 12 ? 1 : 1 + often / 25) {
        calls = 0, from = at;
        Sheet one;
        int got = one.a ? one.step() : CLOTH_FAILED;
        if (got == CLOTH_OK) went++;
        else if (told++; !*cloth_error()) wrong++;
        from = 1 << 30;
        if (!one.a) continue;
        if (got != CLOTH_OK && one.step() != CLOTH_OK) wrong++; // once more, now that all is well
        if (one.x != right[0]) wrong++;
        if (one.step() != CLOTH_OK || one.x != right[1]) wrong++;
      }
      printf("     %s: called %d times in a frame. Without it %d frames were told to have failed (%s), %d went on\n", all[k].what, often, told, cloth_error(), went);
      check(!wrong, "says so or goes on, and the cloth is the same to the last bit");
      if (k == 4) {
        check(!told, "ended once it is done again");
        from = 40, times = 1 << 29, calls = 0;
        Sheet one;
        check(one.step() == CLOTH_FAILED && strstr(cloth_error(), "macOS"), cloth_error());
        from = 1 << 30;
        check(one.step() == CLOTH_OK && one.x == right[0], "and the frame can be asked for again");
      }
      method_setImplementation(m, real[k]);
    }
  }
  return puts(bad ? "FAILED" : "passes"), bad != 0;
}
