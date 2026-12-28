// SPDX-License-Identifier: MIT OR Apache-2.0
#include "backend.h"
#include "timing.h"
#import <Metal/Metal.h>
#include <gethostuuid.h>
#include <sys/sysctl.h>

namespace physika::gpu {
namespace {
struct MetalBuffer : Storage {
  id<MTLBuffer> buffer;
  MetalBuffer(Backend& b, id<MTLBuffer> buf, uint64_t bytes) : Storage(b), buffer(buf) {
    if (!buf) fail("Metal allocation failed", "gpu.buffer", "gpu.budget");
    publish((uint64_t)(__bridge void*)buf, bytes);
  }
  void* mapped() override {
    return buffer.storageMode == MTLStorageModeShared ? buffer.contents : nullptr;
  }
};
MTLSize size(Extent e) { return MTLSizeMake(e[0], e[1], e[2]); }
id<MTLBuffer> native(Page p) { return (__bridge id<MTLBuffer>)(void*)p.buffer; }
struct Metal : Backend {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLSharedEvent> event, host;
  struct Batch {
    id<MTLCounterSampleBuffer> counters;
    id<MTLCommandBuffer> active;
    MTLTimestamp cpu, gpu;
    size_t count;
    uint64_t prefix_ns;
    timing::Clock::time_point submitted;
    Value signal;
    std::string work; // the chunks it holds, for an error
    const char* planted; // see fault in backend.h
  };
  bool cut = false; // a planted error left work undone
  std::array<Batch, in_flight> batches{};
  std::array<Value, in_flight> finished{};
  struct Pipeline {
    id<MTLComputePipelineState> state;
    MTLSize threads;
    uint32_t groups_per_x;
  };
  std::map<std::string, Pipeline> pipelines;
  std::array<uint64_t, batch_limit> times{};

  explicit Metal(const vs_device* h) {
    if (h &&
        (h->api != 2 || !h->device || h->get_proc_addr || h->queue || h->instance || h->physical_device))
      fail("Invalid Metal host");
    dev = h ? (__bridge id<MTLDevice>)h->device : MTLCreateSystemDefaultDevice();
    if (!dev) fail("No Metal device", "gpu.device", "gpu.absent");
    if (h && ![dev conformsToProtocol:@protocol(MTLDevice)]) fail("Invalid Metal device");
    if (h && h->host_timeline) {
      host = (__bridge id<MTLSharedEvent>)h->host_timeline;
      if (![host conformsToProtocol:@protocol(MTLSharedEvent)]) fail("Foreign host event");
      host_event = true;
    }
    // Target two 60 Hz display intervals. Smaller slices can serialize
    // independent groups without reducing the longest GPU interval.
    budget_ns = 33000000;
    queue = [dev newCommandQueue];
    event = [dev newSharedEvent];
    auto desc = [MTLCounterSampleBufferDescriptor new];
    for (id<MTLCounterSet> set in dev.counterSets)
      if ([set.name isEqual:MTLCommonCounterSetTimestamp]) desc.counterSet = set;
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = batch_limit * 2;
    if (!desc.counterSet || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
      fail("Metal stage timestamps required");
    for (auto& batch : batches) {
      batch.counters = [dev newCounterSampleBufferWithDescriptor:desc error:nil];
      if (!queue || !event || !batch.counters) fail("Metal queue or counters unavailable");
    }
    // Supported Macs have one integrated Apple GPU. Its I/O registry entry
    // can change on reboot. Use the host and the non-localized OS build.
    uuid_t host_id;
    const timespec timeout{1,0};
    char build[128]{};
    size_t length = sizeof build;
    if (gethostuuid(host_id, &timeout) || sysctlbyname("kern.osversion", build, &length, nullptr, 0))
      fail("Cannot identify the Metal checkpoint environment");
    caps = {std::min<uint64_t>(UINT32_MAX, dev.maxBufferLength),
            256,
            dev.recommendedMaxWorkingSetSize,
            31,
            {UINT32_MAX, UINT32_MAX, UINT32_MAX},
            bool(dev.hasUnifiedMemory),
            dev.name.UTF8String,
            build,
            "metal/" + core::hex(core::hash({host_id, sizeof host_id}))};
    caps.gives_up = true;
  }
  void drain() noexcept override {
    for (auto& batch : batches) [batch.active waitUntilCompleted];
  }
  ~Metal() { drain(); }
  vs_device borrow() const override {
    return {2, nullptr, nullptr, (__bridge void*)dev, nullptr, nullptr, 0, timeline()};
  }
  void* timeline() const override { return (__bridge void*)event; }
  // Every command buffer reports per-encoder execution status, and every
  // encoder is labelled with its chunk and kernel. A failed buffer names the
  // work that faulted or never finished, so a GPU hang identifies its kernel.
  id<MTLCommandBuffer> command_buffer() {
    auto desc = [MTLCommandBufferDescriptor new];
    desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    auto cb = [queue commandBufferWithDescriptor:desc];
    if (!cb) fail("Metal command allocation failed");
    return cb;
  }
  static std::string unfinished(NSError* error) {
    NSArray* infos = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    std::string faulted, affected, pending;
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
      auto state = info.errorState;
      if (state != MTLCommandEncoderErrorStateFaulted && state != MTLCommandEncoderErrorStateAffected &&
          state != MTLCommandEncoderErrorStatePending) continue;
      auto& list = state == MTLCommandEncoderErrorStateFaulted ? faulted
                 : state == MTLCommandEncoderErrorStateAffected ? affected : pending;
      list += (list.empty() ? "" : ", ") + std::string(info.label.UTF8String ?: "unlabelled");
    }
    std::string text;
    if (!faulted.empty()) text += "; faulted: " + faulted;
    if (!affected.empty()) text += "; affected: " + affected;
    if (!pending.empty()) text += "; not run: " + pending;
    return text;
  }
  static bool failed(const Batch& batch) {
    return batch.active.status == MTLCommandBufferStatusError ||
           (batch.planted && batch.active.status == MTLCommandBufferStatusCompleted);
  }
  static std::string reason(const Batch& batch) {
    if (batch.planted) return batch.planted;
    return batch.active.error.localizedDescription.UTF8String ?: "Metal command failed";
  }
  // Two buffers can be under way. Let both end. The first that failed says
  // why: the next one ran on what it left unfinished, and may fault for that
  // alone. Only a hang counts from either, as each one stops every program.
  [[noreturn]] void give_up() const {
    enum Cause { completed, busy, victim, hang, other } cause = completed;
    std::string message, detail;
    std::array<const Batch*, in_flight> order;
    for (size_t i = 0; i < in_flight; ++i) order[i] = &batches[i];
    std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->signal < b->signal; });
    for (auto batch : order) {
      if (!batch->active) continue;
      [batch->active waitUntilCompleted];
      std::string text = "Completed";
      if (failed(*batch)) {
        text = reason(*batch);
        // The driver's callback code is embedded in the description. It is
        // not an MTLCommandBufferError enum value.
        auto has = [&](const char* code) { return text.find(code) != std::string::npos; };
        // Submissions are ignored after a hang of ours.
        auto found = has("CallbackErrorHang") || has("CallbackErrorTimeout") || has("CallbackErrorSubmissionsIgnored") ? hang
                   : has("CallbackErrorInnocentVictim") ? victim
                   : has("Impacting Interactivity") || has("CallbackErrorImpactingInteractivity") ? busy : other;
        text += unfinished(batch->active.error);
        if (cause == completed || (found == hang && cause != other)) {
          cause = found;
          message = text;
        }
      }
      detail += (detail.empty() ? "" : " | ") + text + "; held: " + batch->work;
    }
    if (cause == hang) throw stopped("gpu.hang", detail);
    if (cause == victim) throw stopped("gpu.victim", detail);
    core::Error error = cause == busy
        ? core::Error("gpu.busy", "The GPU is busy with other work.",
                      "Close other GPU apps or pause rendering, then retry the bake.", "gpu.submit")
        : core::Error("gpu.driver", message, "Check device support, queue ownership and command ranges", "gpu.submit");
    error.detail = detail;
    throw error;
  }
  Value completed() const override {
    for (auto& batch : batches)
      if (failed(batch)) give_up();
    return event.signaledValue;
  }
  void wait_host(Value v) override {
    if (v && !host) fail("Missing host timeline");
    while (v && ![host waitUntilSignaledValue:v timeoutMS:1000]) {
    }
  }
  void sync(Value v) override {
    auto& [counters, active, cpu, gpu, count, prefix_ns, submitted, signal, work, planted] = batches[v % in_flight];
    if (active) {
      [active waitUntilCompleted];
      if (completed() < v) fail("Missing Metal signal");
      auto buffer = timing::buffer_ns(active.GPUStartTime, active.GPUEndTime, timing::wall_ns(submitted));
      if (count == 1) {
        // Sum split buffers without charging the waits between them.
        times[0] = prefix_ns + buffer;
      } else @autoreleasepool {
        MTLTimestamp c = 0, g = 0;
        [dev sampleTimestamps:&c gpuTimestamp:&g];
        // The CPU sample is already in nanoseconds on Apple silicon.
        double ns = timing::calibration(cpu, gpu, c, g);
        NSData* data = [counters resolveCounterRange:NSMakeRange(0, count * 2)];
        auto t = (const MTLCounterResultTimestamp*)data.bytes;
        timing::metal_samples(t, data.length, ns, buffer, times.data(), count);
      }
      active = nil;
    }
  }
  uint64_t elapsed(size_t i) override { return times[i]; }
  Cost cost(Allocation a) const override {
    auto bytes = (padded(a) + 16383) & ~16383ull;
    return {a.memory == Memory::device ? 0 : bytes, bytes};
  }
  std::unique_ptr<Buffer> allocate(Allocation a) override {
    return std::make_unique<MetalBuffer>(
        *this,
        [dev newBufferWithLength:padded(a)
                         options:a.memory == Memory::device ? MTLResourceStorageModePrivate
                                                            : MTLResourceStorageModeShared],
        a.bytes);
  }
  uint32_t group_width(const std::string& entry) const override {
    return uint32_t(pipelines.at(entry).threads.width);
  }
  void compile(const Kernel& k, core::Hash hash) override {
    @autoreleasepool {
      auto data = dispatch_data_create(k.code.data, k.code.size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
      NSError* err = nil;
      auto lib = [dev newLibraryWithData:data error:&err];
      if (!lib) fail(err.localizedDescription.UTF8String, k.entry);
      auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:k.entry.c_str()]];
      if (!fn) fail("Missing Metal entry", k.entry);
      // A single immutable file per pipeline allows concurrent Blender
      // processes to publish independently. Metal ships with the OS driver.
      auto fm = NSFileManager.defaultManager;
      NSURL* root = [fm URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
      auto adapter = caps.identity + "/" + caps.device;
      auto key = core::hex(core::hash({adapter.data(), adapter.size()}));
      NSString* folder = [NSString stringWithFormat:@"physika/metal/%s-%s",
                          key.c_str(), caps.driver.c_str()];
      NSURL* dir = [root URLByAppendingPathComponent:folder isDirectory:YES];
      NSString* name = [NSString stringWithFormat:@"%s-%s.bin", k.entry.c_str(), core::hex(hash).c_str()];
      NSURL* path = [dir URLByAppendingPathComponent:name];
      auto desc = [MTLComputePipelineDescriptor new];
      desc.computeFunction = fn;
      auto source = [MTLBinaryArchiveDescriptor new];
      id<MTLBinaryArchive> archive = nil;
      if (path && [fm fileExistsAtPath:path.path]) {
        source.url = path;
        archive = [dev newBinaryArchiveWithDescriptor:source error:nil];
        if (archive) desc.binaryArchives = @[archive];
      }
      auto p = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                               reflection:nil error:&err];
      if (p && !archive && dir &&
          [fm createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil]) {
        source.url = nil;
        archive = [dev newBinaryArchiveWithDescriptor:source error:nil];
        NSURL* temp = [dir URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
        if ([archive addComputePipelineFunctionsWithDescriptor:desc error:nil] &&
            [archive serializeToURL:temp error:nil]) {
          rename(temp.fileSystemRepresentation, path.fileSystemRepresentation);
        }
        [fm removeItemAtURL:temp error:nil];
      }
      if (!p) fail(err.localizedDescription.UTF8String, k.entry);
      auto t = size(k.threads), m = dev.maxThreadsPerThreadgroup;
      // Validation and register pressure can lower the limit per pipeline.
      // Halve independent groups exactly so no invocation is added or lost.
      auto limit = p.maxTotalThreadsPerThreadgroup;
      if (t.height > m.height || t.depth > m.depth || !limit)
        fail("Invalid threadgroup", k.entry);
      auto width = std::min(m.width, limit / t.height / t.depth);
      while (t.width > width) {
        if (k.group == Group::fixed || t.width % 2) fail("Invalid threadgroup", k.entry);
        t.width /= 2;
      }
      auto scale = k.group == Group::independent ? k.threads[0] / uint32_t(t.width) : 1u;
      std::lock_guard lock(pipeline_mutex);
      pipelines.emplace(k.entry, Pipeline{p, t, scale});
    }
  }
  // "smoke.emit smoke_emit" or "pressure.cycle pressure_cycle x255", plus the
  // first threadgroup of a split dispatch.
  static NSString* label(const Chunk& chunk, size_t first, size_t last, size_t base) {
    std::string text = chunk.kind, entry;
    size_t count = 0;
    for (size_t k = first; k <= last && k < chunk.commands.size(); ++k)
      if (auto d = std::get_if<Dispatch>(&chunk.commands[k])) {
        if (!count++) entry = d->entry;
      } else if (std::holds_alternative<Copy>(chunk.commands[k]) && entry.empty()) {
        entry = "copy";
      }
    if (!entry.empty()) text += " " + entry;
    if (count > 1) text += " x" + std::to_string(count);
    if (base) text += " from group " + std::to_string(base);
    return [NSString stringWithUTF8String:text.c_str()];
  }
  // "smoke.emit x3, pressure.cycle x8", in order.
  static std::string summary(const Chunk* chunks, size_t n) {
    std::string text;
    for (size_t i = 0, k = 0; i < n; i = k) {
      while (k < n && chunks[k].kind == chunks[i].kind) ++k;
      text += (i ? ", " : "") + chunks[i].kind + (k - i > 1 ? " x" + std::to_string(k - i) : "");
    }
    return text;
  }
  // About a quarter million threads: a few milliseconds of simple work.
  static constexpr size_t cold_groups = 4096;
  void submit(const Chunk* chunks, size_t n, Value, Value host_wait, Value signal) override {
    @autoreleasepool {
      auto& batch = batches[signal % in_flight];
      batch.signal = signal;
      batch.work = summary(chunks, n);
      // A planted error leaves the later half of a buffer undone. Nothing may
      // read what is missing: a kernel that does can fault or hang the card
      // for real. So the work ends in order, and no later buffer has any.
      size_t allowed = cut ? 0 : SIZE_MAX;
      auto plant = [&] {
        batch.planted = fault ? fault() : nullptr;
        cut |= batch.planted != nullptr;
      };
      plant();
      if (batch.planted && allowed) {
        allowed = 0;
        for (size_t i = 0; i < n; ++i) allowed += chunks[i].commands.size();
        allowed /= 2;
      }
      auto cb = command_buffer();
      // All engine signals originate on this serial, tracked queue. A
      // self-wait could strand the successor if its predecessor fails.
      // Only the external host can be a different producer.
      if (host_wait) [cb encodeWaitForEvent:host value:host_wait];
      batch.prefix_ns = 0;
      batch.cpu = batch.gpu = 0;
      if (n > 1) [dev sampleTimestamps:&batch.cpu gpuTimestamp:&batch.gpu];
      for (size_t i = 0; i < n; i++) {
        auto& commands = chunks[i].commands;
        // Serial compute dispatches see prior writes. Only transfers and
        // chunk timestamp boundaries require a new encoder.
        size_t first = 0, end = commands.size();
        while (first + 1 < end && std::holds_alternative<Barrier>(commands[first])) first++;
        while (end > first + 1 && std::holds_alternative<Barrier>(commands[end - 1])) end--;
        end = first + std::min(end - first, allowed);
        allowed -= end - first;
        // An oversized chunk is submitted alone by the executor. Preserve
        // one timing pair and receipt across its serial dispatches. Wait
        // for each prefix so a failed write cannot signal the final fence.
        size_t limit = end;
        double fraction = 1;
        bool cold = false;
        if (n == 1) {
          double ns = predicted_ns(chunks[i]) / budget_scale;
          size_t work = std::count_if(commands.begin(), commands.end(), [](const Command& c) {
            return !std::holds_alternative<Barrier>(c);
          });
          if (ns < 0) {
            // A first use has no measured rate. A dispatch wider than
            // cold_groups threadgroups runs in slices, each in its own
            // buffer, so unmeasured work cannot hold the GPU while it
            // calibrates. Smaller first uses keep the usual packing.
            fraction = budget_scale;
            cold = std::any_of(commands.begin(), commands.end(), [](const Command& c) {
              auto d = std::get_if<Dispatch>(&c);
              return d && *std::max_element(d->groups.begin(), d->groups.end()) > cold_groups;
            });
            limit = fraction < 1 || cold ? 1 : 64;
          } else if (work && ns > budget_ns) {
            double fit = work * budget_ns / ns;
            limit = std::max<size_t>(1, fit);
            fraction = std::min(1., fit);
          }
        }
        size_t left = limit, base = 0;
        for (size_t j = first; j < end;) {
          if (end > first + 1 && std::holds_alternative<Barrier>(commands[j])) {
            ++j;
            continue;
          }
          if (!left) {
            auto start_time = timing::Clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            batch.active = cb;
            completed();
            batch.active = nil;
            batch.prefix_ns += timing::buffer_ns(cb.GPUStartTime, cb.GPUEndTime, timing::wall_ns(start_time));
            plant();
            cb = command_buffer();
            left = limit;
          }
          --left;
          auto start = j;
          auto attach = [&](auto a) {
            if (n > 1 && (start == first || j + 1 == end)) {
              a.sampleBuffer = batch.counters;
              a.startOfEncoderSampleIndex = start == first ? 2 * i : MTLCounterDontSample;
              a.endOfEncoderSampleIndex = j + 1 == end ? 2 * i + 1 : MTLCounterDontSample;
            }
          };
          if (std::holds_alternative<Dispatch>(commands[j])) {
            while (j + 1 < end && !std::holds_alternative<Copy>(commands[j + 1])) {
              if (std::holds_alternative<Dispatch>(commands[j + 1])) {
                if (!left) break;
                --left;
              }
              ++j;
            }
            auto desc = [MTLComputePassDescriptor computePassDescriptor];
            desc.dispatchType = MTLDispatchTypeSerial;
            attach(desc.sampleBufferAttachments[0]);
            auto enc = [cb computeCommandEncoderWithDescriptor:desc];
            if (!enc) fail("Metal compute encoder unavailable");
            enc.label = label(chunks[i], start, j, base);
            const Dispatch* previous = nullptr;
            for (size_t k = start; k <= j; ++k) {
              auto d = std::get_if<Dispatch>(&commands[k]);
              if (!d) continue;
              auto& p = pipelines.at(d->entry);
              if (!previous || previous->entry != d->entry) [enc setComputePipelineState:p.state];
              for (size_t index = 0; index < d->bindings.size(); ++index) {
                auto b = d->bindings[index];
                if (previous && index < previous->bindings.size() &&
                    previous->bindings[index].buffer == b.buffer) {
                  if (previous->bindings[index].offset != b.offset)
                    [enc setBufferOffset:b.offset atIndex:index];
                } else {
                  [enc setBuffer:native(b) offset:b.offset atIndex:index];
                }
              }
              // Below one dispatch per budget the encoder holds just
              // this command. Continue at the next whole threadgroup.
              auto groups = d->groups;
              auto axis = std::max_element(groups.begin(), groups.end()) - groups.begin();
              size_t total = groups[axis];
              size_t slice = fraction < 1 ? std::max<size_t>(1, total * fraction) : total;
              if (cold) slice = std::min(slice, cold_groups);
              if (slice < total) {
                groups[axis] = std::min(total - base, slice);
                Extent origin{};
                origin[axis] = uint32_t(base);
                [enc setStageInRegion:MTLRegionMake3D(
                    origin[0] * p.groups_per_x * p.threads.width, origin[1] * p.threads.height, origin[2] * p.threads.depth,
                    groups[0] * p.groups_per_x * p.threads.width, groups[1] * p.threads.height, groups[2] * p.threads.depth)];
                base += groups[axis];
                if (base == total) base = 0;
              }
              groups[0] *= p.groups_per_x;
              [enc dispatchThreadgroups:size(groups) threadsPerThreadgroup:p.threads];
              previous = d;
            }
            [enc endEncoding];
          } else if (auto x = std::get_if<Copy>(&commands[j]); x || end == first + 1) {
            auto desc = [MTLBlitPassDescriptor blitPassDescriptor];
            attach(desc.sampleBufferAttachments[0]);
            auto enc = [cb blitCommandEncoderWithDescriptor:desc];
            if (!enc) fail("Metal blit encoder unavailable");
            enc.label = label(chunks[i], start, j, 0);
            if (x)
              [enc copyFromBuffer:native(x->src)
                       sourceOffset:x->src.offset
                           toBuffer:native(x->dst)
                  destinationOffset:x->dst.offset
                               size:x->src.bytes];
            [enc endEncoding];
          }
          j = base ? start : j + 1;
        }
      }
      // A failed predecessor must leave a permanent gap in the public
      // timeline. Completion handlers may arrive out of order. The slot
      // stays alive until waitUntilCompleted has drained its handler.
      const bool planted = batch.planted;
      [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (planted || done.status != MTLCommandBufferStatusCompleted) return;
        @synchronized (event) {
          finished[signal % in_flight] = signal;
          auto value = event.signaledValue;
          while (value != UINT64_MAX && finished[(value + 1) % in_flight] == value + 1)
            ++value;
          if (value > event.signaledValue) event.signaledValue = value;
        }
      }];
      batch.count = n;
      batch.active = cb;
      batch.submitted = timing::Clock::now();
      [cb commit];
    }
  }
};
}  // namespace
std::unique_ptr<Device> open(const vs_device* host) {
  @autoreleasepool {
    return std::make_unique<Metal>(host);
  }
}
}  // namespace physika::gpu
