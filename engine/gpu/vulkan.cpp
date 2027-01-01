// SPDX-License-Identifier: MIT OR Apache-2.0
#include "backend.h"
#include "timing.h"
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cstring>
#include <set>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

namespace physika::gpu {
namespace {
void vk(VkResult r) {
  if (r != VK_SUCCESS)
    fail("Vulkan result " + std::to_string(r), "gpu.vulkan",
         r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "gpu.budget" : "gpu.driver");
}
// Instance-local dispatch keeps hosts with different loaders independent.
struct Api {
#ifdef _WIN32
  HMODULE lib{};
  ~Api() {
    if (lib) FreeLibrary(lib);
  }
  void load() {
    lib = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (lib) get = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
  }
#else
  void* lib{};
  ~Api() {
    if (lib) dlclose(lib);
  }
  void load() {
    lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib) get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  }
#endif
  PFN_vkGetInstanceProcAddr get{};
  VkInstance instance{};
  template <class F>
  F resolve(const char* name) {
    auto f = get(instance, name);
    if (!f) fail("Missing Vulkan 1.2 function", name);
    return reinterpret_cast<F>(f);
  }
// clang-format off
#define FUNCTIONS(X) \
  X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceProperties2)\
  X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties)\
  X(EnumerateDeviceExtensionProperties) X(GetPhysicalDeviceExternalBufferProperties) X(GetDeviceProcAddr) X(CreateDevice) X(DestroyDevice) X(GetDeviceQueue)\
  X(CreateSemaphore) X(DestroySemaphore) X(GetSemaphoreCounterValue)\
  X(WaitSemaphores) X(CreateCommandPool) X(DestroyCommandPool)\
  X(ResetCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer)\
  X(EndCommandBuffer) X(QueueSubmit) X(CreateDescriptorPool)\
  X(DestroyDescriptorPool) X(ResetDescriptorPool) X(AllocateDescriptorSets)\
  X(UpdateDescriptorSets) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout)\
  X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements)\
  X(AllocateMemory) X(FreeMemory) X(BindBufferMemory)\
  X(MapMemory) X(UnmapMemory) X(FlushMappedMemoryRanges)\
  X(InvalidateMappedMemoryRanges) X(CreateShaderModule) X(DestroyShaderModule)\
  X(CreatePipelineCache) X(GetPipelineCacheData) X(DestroyPipelineCache)\
  X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines)\
  X(DestroyPipeline) X(CmdBindPipeline) X(CmdBindDescriptorSets)\
  X(CmdDispatch) X(CmdCopyBuffer) X(CmdPipelineBarrier)\
  X(CreateQueryPool) X(DestroyQueryPool) X(GetQueryPoolResults)\
  X(CmdResetQueryPool) X(CmdWriteTimestamp)
// clang-format on
#define DECLARE(name) PFN_vk##name name{};
  FUNCTIONS(DECLARE)
#undef DECLARE
  void bind() {
#define BIND(name) name = resolve<PFN_vk##name>("vk" #name);
    FUNCTIONS(BIND)
#undef BIND
#undef FUNCTIONS
  }
};

// One file per kernel keeps independent bakes from overwriting each other's
// pipelines. Cache I/O is optional, including on read-only render nodes.
namespace fs = std::filesystem;
constexpr size_t cache_limit = 32u << 20;
fs::path cache_path(const VkPhysicalDeviceProperties& p, core::Hash hash) {
  fs::path root;
#ifdef _WIN32
  if (auto local = _wgetenv(L"LOCALAPPDATA")) root = local;
#else
  if (auto xdg = std::getenv("XDG_CACHE_HOME")) root = xdg;
  if (root.empty()) {
    if (auto home = std::getenv("HOME")) root = fs::path(home) / ".cache";
  }
#endif
  if (!root.is_absolute()) return {};
  auto uuid = core::hex(core::hash({p.pipelineCacheUUID, VK_UUID_SIZE}));
  return root / "physika" / "vulkan" /
         (std::to_string(p.vendorID) + "-" + std::to_string(p.deviceID) + "-" +
          std::to_string(p.driverVersion) + "-" + uuid) / (core::hex(hash) + ".bin");
}

std::vector<char> read_cache(const fs::path& path, const VkPhysicalDeviceProperties& props) {
  if (path.empty()) return {};
  std::error_code ec;
  auto bytes = fs::file_size(path, ec);
  core::Hash checksum;
  VkPipelineCacheHeaderVersionOne header;
  if (ec || bytes < sizeof checksum + sizeof header || bytes > cache_limit + sizeof checksum) return {};
  std::vector<char> data(bytes - sizeof checksum);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(checksum.data()), sizeof checksum) ||
      !in.read(data.data(), data.size()) || checksum != core::hash({data.data(), data.size()}))
    return {};
  memcpy(&header, data.data(), sizeof header);
  if (header.headerSize != sizeof header || header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
      header.vendorID != props.vendorID || header.deviceID != props.deviceID ||
      memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE)) return {};
  return data;
}

void write_cache(const fs::path& path, const std::vector<char>& data) {
  auto checksum = core::hash({data.data(), data.size()});
  fs::create_directories(path.parent_path());
  auto tmp = path;
  tmp += "." + std::to_string(std::random_device{}()) + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  if (!out) return;
  out.write(reinterpret_cast<const char*>(checksum.data()), sizeof checksum);
  out.write(data.data(), data.size());
  out.close();
  std::error_code ec;
  if (out) fs::rename(tmp, path, ec);
  if (!out || ec) fs::remove(tmp, ec);
}

struct Pipeline {
  VkDescriptorSetLayout set{};
  VkPipelineLayout layout{};
  VkPipeline handle{};
};
struct Instance : Api {
  Instance() {
    load();
    if (!get) fail("Missing Vulkan loader", "gpu.device", "gpu.absent");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    auto r = resolve<PFN_vkCreateInstance>("vkCreateInstance")(&ci, nullptr, &instance);
    if (r == VK_ERROR_INCOMPATIBLE_DRIVER) fail("No Vulkan driver", "gpu.device", "gpu.absent");
    vk(r);
  }
};
struct Vulkan : Backend, Api {
  bool owned = false;
  bool fdEnabled = false;
  VkDevice dev{};
  VkPhysicalDevice physical{};
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memory{};
  VkQueue queue{};
  uint32_t family{};
  std::vector<uint32_t> families;
  VkSemaphore event{}, host{};
  struct Batch {
    VkQueryPool queries{};
    VkDescriptorPool descriptors{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    size_t count = 0;
    timing::Clock::time_point submitted;
  };
  std::array<Batch, in_flight> batches{};
  VkCommandBuffer cmd{}; // currently recording
  VkDescriptorPool descriptors{};
  uint64_t mask{};
  std::map<std::string, Pipeline> pipelines;
  std::map<uint64_t, VkDeviceMemory> noncoherent;
  mutable std::vector<VkMappedMemoryRange> dirty;
  std::array<uint64_t, 2 * batch_limit> stamps{};
  void drain() noexcept override {
    if (!last) return;
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &event, &last};
    WaitSemaphores(dev, &info, UINT64_MAX);
  }
  ~Vulkan() {
    if (dev) {
      drain();
      for (auto& batch : batches) {
        auto& [queries, descriptors, pool, cmd, count, submitted] = batch;
        if (pool) DestroyCommandPool(dev, pool, nullptr);
        if (descriptors) DestroyDescriptorPool(dev, descriptors, nullptr);
        if (queries) DestroyQueryPool(dev, queries, nullptr);
      }
      if (event) DestroySemaphore(dev, event, nullptr);
      for (auto& [name, p] : pipelines) destroy(p);
      if (owned) DestroyDevice(dev, nullptr);
    }
  }
  void destroy(Pipeline p) {
    DestroyPipeline(dev, p.handle, nullptr);
    DestroyPipelineLayout(dev, p.layout, nullptr);
    DestroyDescriptorSetLayout(dev, p.set, nullptr);
  }
  void init(const vs_device* h) {
    owned = !h;
    if (h) {
      if (h->api != 1 || !h->instance || !h->physical_device || !h->device || !h->queue ||
          !h->get_proc_addr)
        fail("Incomplete Vulkan host");
      get = (PFN_vkGetInstanceProcAddr)h->get_proc_addr;
      instance = (VkInstance)h->instance;
    } else {
      // Keep the ICD loaded across independent bakes. Repeated unloads and
      // reloads can exhaust the NVIDIA driver's static TLS on Linux.
      // Intentionally process-lived. No driver or loader calls from a
      // static destructor under the DLL loader lock or after ICD shutdown.
      static const Instance* const driver = new Instance;
      get = driver->get;
      instance = driver->instance;
    }
    bind();
    uint32_t n = 0;
    vk(EnumeratePhysicalDevices(instance, &n, nullptr));
    if (!n) fail("No Vulkan device", "gpu.device", "gpu.absent");
    std::vector<VkPhysicalDevice> devices(n);
    vk(EnumeratePhysicalDevices(instance, &n, devices.data()));
    VkPhysicalDeviceTimelineSemaphoreFeatures timelineFeature{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    auto bindings = [](const VkPhysicalDeviceLimits& l) {
      return std::min({l.maxPerStageDescriptorStorageBuffers, l.maxDescriptorSetStorageBuffers,
                       l.maxPerStageResources, 128u});
    };
    auto rank = [&](const VkPhysicalDeviceProperties& p) {
      auto type = p.deviceType;
      if (type == VK_PHYSICAL_DEVICE_TYPE_CPU) return 0;
      int score = type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
      return score + (supports_smoke(bindings(p.limits), p.limits.maxStorageBufferRange) ? 2 : 0);
    };
    for (auto candidate : devices) {
      if (h && candidate != h->physical_device) continue;
      VkPhysicalDeviceProperties p;
      GetPhysicalDeviceProperties(candidate, &p);
      if (p.apiVersion < VK_API_VERSION_1_2 ||
          (physical && rank(p) <= rank(props)))
        continue;
      VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &timelineFeature};
      GetPhysicalDeviceFeatures2(candidate, &features);
      if (!timelineFeature.timelineSemaphore) continue;
      uint32_t nf = 0;
      GetPhysicalDeviceQueueFamilyProperties(candidate, &nf, nullptr);
      std::vector<VkQueueFamilyProperties> q(nf);
      GetPhysicalDeviceQueueFamilyProperties(candidate, &nf, q.data());
      for (uint32_t i = 0; i < nf; i++) {
        // Compute queues implicitly support transfers.
        if ((h && i != h->family) || !(q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
            !q[i].timestampValidBits)
          continue;
        physical = candidate;
        props = p;
        family = i;
        mask = UINT64_MAX >> (64 - q[i].timestampValidBits);
        families.clear();
        for (uint32_t j = 0; j < nf; j++)
          if (q[j].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT))
            families.push_back(j);
        break;
      }
    }
    if (!physical) fail("Need Vulkan 1.2 compute queue, timestamps and timeline semaphores", "gpu.device", "gpu.absent");
    auto& l = props.limits;
    auto g = l.maxComputeWorkGroupCount;
    caps = {l.maxStorageBufferRange,
            std::max<uint64_t>(4, l.minStorageBufferOffsetAlignment),
            0,
            bindings(l),
            {g[0], g[1], g[2]},
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            props.deviceName,
            std::to_string(props.driverVersion)};
    VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ids};
    GetPhysicalDeviceProperties2(physical, &properties);
    caps.vendor = props.vendorID;
    caps.software = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    caps.identity = "vulkan";
    for (auto uuid : {ids.deviceUUID, ids.driverUUID})
      caps.identity.append(reinterpret_cast<const char*>(uuid), VK_UUID_SIZE);
    GetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryHeapCount; i++)
      if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        caps.budget = std::max<uint64_t>(caps.budget, memory.memoryHeaps[i].size);
    if (h) {
      dev = (VkDevice)h->device;
      queue = (VkQueue)h->queue;
      host = (VkSemaphore)h->host_timeline;
      host_event = host != nullptr;
    } else {
      float priority = 1;
      VkDeviceQueueCreateInfo qi{
          VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
      timelineFeature.timelineSemaphore = VK_TRUE;
      VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &timelineFeature, 0, 1, &qi};
#ifdef __linux__
      const char* extension = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
      uint32_t count = 0;
      vk(EnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr));
      std::vector<VkExtensionProperties> available(count);
      vk(EnumerateDeviceExtensionProperties(physical, nullptr, &count, available.data()));
      for (auto& e : available) {
        if (strcmp(e.extensionName, extension) != 0) continue;
        di.enabledExtensionCount = 1;
        di.ppEnabledExtensionNames = &extension;
        fdEnabled = true;
      }
#endif
      vk(CreateDevice(physical, &di, nullptr, &dev));
      GetDeviceQueue(dev, family, 0, &queue);
    }
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                                   VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    vk(CreateSemaphore(dev, &si, nullptr, &event));
    for (auto& batch : batches) {
      auto& [queries, descriptors, pool, cmd, count, submitted] = batch;
      VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
      vk(CreateCommandPool(dev, &pi, nullptr, &pool));
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      vk(AllocateCommandBuffers(dev, &ai, &cmd));
      VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                               VK_QUERY_TYPE_TIMESTAMP, 2 * batch_limit};
      vk(CreateQueryPool(dev, &qc, nullptr, &queries));
      VkDescriptorPoolSize ds{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(command_limit * caps.bindings)};
      VkDescriptorPoolCreateInfo dc{
          VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, command_limit, 1, &ds};
      vk(CreateDescriptorPool(dev, &dc, nullptr, &descriptors));
    }

  }
  vs_device borrow() const override {
    return {1, instance, physical, dev, (void*)get, queue, family, event};
  }
  void* timeline() const override { return event; }
  Value completed() const override {
    Value v;
    vk(GetSemaphoreCounterValue(dev, event, &v));
    if (v == last) invalidate();
    return v;
  }
  void invalidate() const {
    if (!dirty.empty()) {
      vk(InvalidateMappedMemoryRanges(dev, uint32_t(dirty.size()), dirty.data()));
      dirty.clear();
    }
  }
  void block(VkSemaphore sem, Value v) {
    if (!v) return;
    if (!sem) fail("Missing timeline");
    VkSemaphoreWaitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &sem, &v};
    vk(WaitSemaphores(dev, &w, UINT64_MAX));
  }
  void wait_host(Value v) override { block(host, v); }
  void sync(Value v) override {
    block(event, v);
    auto& batch = batches[v % in_flight];
    auto count = batch.count;
    auto queries = batch.queries;
    if (v == last) invalidate();
    if (count) {
      auto wall = timing::wall_ns(batch.submitted);
      // The timeline has completed. Missing results cannot justify another
      // wait, but genuine driver errors (including device loss) still fail.
      auto result = GetQueryPoolResults(dev, queries, 0, uint32_t(count * 2), sizeof(stamps),
                                        stamps.data(), 8, VK_QUERY_RESULT_64_BIT);
      if (result == VK_NOT_READY) {
        std::fill_n(stamps.begin(), count, wall);
      } else {
        vk(result);
        timing::vulkan_samples(stamps.data(), count, mask, props.limits.timestampPeriod, wall);
      }
      batch.count = 0;
    }
  }
  uint64_t elapsed(size_t i) override { return stamps[i]; }
  struct AllocationInfo {
    VkBuffer buf;
    VkDeviceSize bytes;
    uint32_t index;
  };
  AllocationInfo describe(Allocation a) const {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = padded(a);
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (a.usage & VS_VERTEX) info.usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (a.usage & VS_INDEX) info.usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    if (a.export_fd) {
      VkPhysicalDeviceExternalBufferInfo query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
      query.usage = info.usage;
      query.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      VkExternalBufferProperties result{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
      GetPhysicalDeviceExternalBufferProperties(physical, &query, &result);
      if (!fdEnabled || !(result.externalMemoryProperties.externalMemoryFeatures &
                          VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
        fail("Opaque FD buffer export unsupported");
      ext.handleTypes = query.handleType;
      info.pNext = &ext;
    }
    if (!owned && families.size() > 1) {
      info.sharingMode = VK_SHARING_MODE_CONCURRENT;
      info.queueFamilyIndexCount = uint32_t(families.size());
      info.pQueueFamilyIndices = families.data();
    }
    VkBuffer buf;
    vk(CreateBuffer(dev, &info, nullptr, &buf));
    VkMemoryRequirements req;
    GetBufferMemoryRequirements(dev, buf, &req);
    int best = -1;
    uint32_t index = 0;
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
      if (!(req.memoryTypeBits & (1u << i))) continue;
      auto f = memory.memoryTypes[i].propertyFlags;
      if (!(f & (a.memory == Memory::device ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                            : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ||
          (f & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)))
        continue;
      int score = a.memory == Memory::device ? !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                                             : 2 * bool(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) +
                                                   (a.memory == Memory::readback &&
                                                    bool(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
      if (score > best) {
        best = score;
        index = i;
      }
    }
    if (best < 0) {
      DestroyBuffer(dev, buf, nullptr);
      fail("No compatible memory type");
    }
    return {buf, req.size, index};
  }
  Cost cost(Allocation a) const override {
    auto info = describe(a);
    DestroyBuffer(dev, info.buf, nullptr);
    return {a.memory == Memory::device ? 0 : info.bytes,
            (memory.memoryTypes[info.index].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                ? info.bytes
                : 0};
  }
  struct BufferVk : Storage {
    Vulkan& v;
    VkBuffer buf{};
    VkDeviceMemory mem{};
    void* ptr = nullptr;
    uint64_t exportedBytes = 0;
    int export_fd(uint64_t& bytes) override {
      if (!exportedBytes) return -1;
      auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(v.GetDeviceProcAddr(v.dev, "vkGetMemoryFdKHR"));
      if (!getFd) return -1;
      VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
      info.memory = mem;
      info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      int fd = -1;
      if (getFd(v.dev, &info, &fd) != VK_SUCCESS) return -1;
      bytes = exportedBytes;
      return fd;
    }
    explicit BufferVk(Vulkan& b) : Storage(b), v(b) {}
    ~BufferVk() {
      v.noncoherent.erase(page.buffer);
      if (ptr) v.UnmapMemory(v.dev, mem);
      v.DestroyBuffer(v.dev, buf, nullptr);
      v.FreeMemory(v.dev, mem, nullptr);
    }
    void* mapped() override { return ptr; }
  };
  std::unique_ptr<Buffer> allocate(Allocation a) override {
    auto b = std::make_unique<BufferVk>(*this);
    auto info = describe(a);
    b->buf = info.buf;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, info.bytes, info.index};
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    if (a.export_fd) {
      dedicated.buffer = b->buf;
      exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      exportInfo.pNext = &dedicated;
      ai.pNext = &exportInfo;
      b->exportedBytes = info.bytes;
    }
    vk(AllocateMemory(dev, &ai, nullptr, &b->mem));
    vk(BindBufferMemory(dev, b->buf, b->mem, 0));
    b->publish((uint64_t)b->buf, a.bytes);
    if (a.memory != Memory::device) {
      vk(MapMemory(dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->ptr));
      if (!(memory.memoryTypes[info.index].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        noncoherent.emplace(b->page.buffer, b->mem);
    }
    return b;
  }
  void create_pipeline(const VkComputePipelineCreateInfo& pc, VkPipeline& pipeline, core::Hash hash) {
    fs::path path;
    std::vector<char> initial;
    try {
      path = cache_path(props, hash);
      initial = read_cache(path, props);
    } catch (const std::exception&) {
      path.clear();
    }
    VkPipelineCache cache{};
    if (!path.empty()) {
      VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
      ci.initialDataSize = initial.size();
      ci.pInitialData = initial.empty() ? nullptr : initial.data();
      if (CreatePipelineCache(dev, &ci, nullptr, &cache) != VK_SUCCESS) cache = VK_NULL_HANDLE;
    }
    auto result = CreateComputePipelines(dev, cache, 1, &pc, nullptr, &pipeline);
    if (cache) {
      try {
        size_t size = 0;
        if (result == VK_SUCCESS && GetPipelineCacheData(dev, cache, &size, nullptr) == VK_SUCCESS &&
            size && size <= cache_limit) {
          std::vector<char> data(size);
          if (GetPipelineCacheData(dev, cache, &size, data.data()) == VK_SUCCESS) {
            data.resize(size);
            if (data != initial) write_cache(path, data);
          }
        }
      } catch (const std::exception&) {
        // A missing or full user cache must never fail a bake.
      }
      DestroyPipelineCache(dev, cache, nullptr);
    }
    vk(result);
  }
  void compile(const Kernel& k, core::Hash hash) override {
    auto& l = props.limits;
    uint64_t threads = 1;
    for (int i = 0; i < 3; i++) {
      if (k.threads[i] > l.maxComputeWorkGroupSize[i] ||
          (threads *= k.threads[i]) > l.maxComputeWorkGroupInvocations)
        fail("Invalid workgroup", k.entry);
    }
    if (k.code.size % 4 || k.code.size < 20) fail("Invalid SPIR-V", k.entry);
    std::vector<uint32_t> code(k.code.size / 4);
    memcpy(code.data(), k.code.data, k.code.size);
    if (code[0] != 0x07230203) fail("Invalid SPIR-V magic", k.entry);
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (uint32_t i = 0; i < k.bindings; i++)
      bindings.push_back(
          {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo sc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
                                       k.bindings, bindings.data()};
    VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, k.code.size,
                                code.data()};
    VkShaderModule shader{};
    Pipeline p{};
    try {
      vk(CreateShaderModule(dev, &mc, nullptr, &shader));
      vk(CreateDescriptorSetLayout(dev, &sc, nullptr, &p.set));
      VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                    &p.set};
      vk(CreatePipelineLayout(dev, &lc, nullptr, &p.layout));
      VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  nullptr,
                  0,
                  VK_SHADER_STAGE_COMPUTE_BIT,
                  shader,
                  k.entry.c_str()};
      pc.layout = p.layout;
      create_pipeline(pc, p.handle, hash);
      std::lock_guard lock(pipeline_mutex);
      pipelines.emplace(k.entry, p);
    } catch (...) {
      DestroyShaderModule(dev, shader, nullptr);
      destroy(p);
      throw;
    }
    DestroyShaderModule(dev, shader, nullptr);
  }
  void dispatch(const Dispatch& d, std::vector<VkDescriptorBufferInfo>& infos) {
    auto& p = pipelines.at(d.entry);
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors,
                                   1, &p.set};
    vk(AllocateDescriptorSets(dev, &ai, &set));
    // The layout above uses consecutive, identical storage bindings.
    // A single Vulkan write can span them all, including cloth's 31.
    infos.clear();
    for (auto b : d.bindings)
      infos.push_back({(VkBuffer)b.buffer, b.offset, b.bytes});
    if (!infos.empty()) {
      VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0,
                                 uint32_t(infos.size()), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 nullptr, infos.data(), nullptr};
      UpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    }
    CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle);
    CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    CmdDispatch(cmd, d.groups[0], d.groups[1], d.groups[2]);
  }
  void barrier(VkPipelineStageFlags stage, VkAccessFlags access) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, access};
    CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stage, 0, 1, &b, 0, nullptr, 0, nullptr);
  }
  void submit(const Chunk* chunks, size_t n, Value ready, Value host_wait, Value signal) override {
    auto& batch = batches[signal % in_flight];
    auto pool = batch.pool;
    auto queries = batch.queries;
    cmd = batch.cmd;
    descriptors = batch.descriptors;
    vk(ResetCommandPool(dev, pool, 0));
    vk(ResetDescriptorPool(dev, descriptors, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vk(BeginCommandBuffer(cmd, &bi));
    CmdResetQueryPool(cmd, queries, 0, uint32_t(2 * n));
    std::vector<VkDescriptorBufferInfo> infos;
    std::set<VkDeviceMemory> touched;
    auto track = [&](Page p) {
      auto it = noncoherent.find(p.buffer);
      if (it != noncoherent.end()) touched.insert(it->second);
    };
    // A global barrier separates two runs of commands. Keep full scope
    // on both sides of copies and external ownership changes. Between
    // compute-only runs, only shader accesses need ordering. Timeline
    // semaphore waits cover the boundary between submissions.
    std::vector<bool> transfers(1, false);
    for (size_t i = 0; i < n; ++i) {
      for (auto& c : chunks[i].commands) {
        if (auto b = std::get_if<Barrier>(&c); b && !b->external.buffer)
          transfers.push_back(false);
        else if (!std::holds_alternative<Dispatch>(c))
          transfers.back() = true;
      }
    }
    size_t run = 0;
    for (uint32_t i = 0; i < n; i++) {
      CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, i * 2);
      // The timestamp waits for earlier work, but following dispatches could
      // otherwise start before the sample. Order execution without a cache flush.
      CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 0, nullptr);
      for (auto& c : chunks[i].commands) {
        if (auto d = std::get_if<Dispatch>(&c)) {
          for (auto b : d->bindings) track(b);
          dispatch(*d, infos);
        } else if (auto x = std::get_if<Copy>(&c)) {
          track(x->src);
          track(x->dst);
          VkBufferCopy region{x->src.offset, x->dst.offset, x->src.bytes};
          CmdCopyBuffer(cmd, (VkBuffer)x->src.buffer, (VkBuffer)x->dst.buffer, 1, &region);
        } else if (auto& transfer = std::get<Barrier>(c); transfer.external.buffer) {
          VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
          b.srcQueueFamilyIndex = transfer.acquire ? VK_QUEUE_FAMILY_EXTERNAL : family;
          b.dstQueueFamilyIndex = transfer.acquire ? family : VK_QUEUE_FAMILY_EXTERNAL;
          b.srcAccessMask = transfer.acquire ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
          b.dstAccessMask = transfer.acquire ? VK_ACCESS_TRANSFER_WRITE_BIT : 0;
          b.buffer = (VkBuffer)transfer.external.buffer;
          b.size = VK_WHOLE_SIZE;
          CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 1, &b, 0, nullptr);
        } else {
          ++run;
          if (transfers[run - 1] || transfers[run]) {
            barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
          } else {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
          }
        }
      }
      CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, i * 2 + 1);
    }
    barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vk(EndCommandBuffer(cmd));
    std::vector<VkMappedMemoryRange> ranges;
    for (auto mem : touched)
      ranges.push_back({VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0, VK_WHOLE_SIZE});
    // Whole-allocation noncoherent flushes cannot overlap a device write.
    // Finish prior mapped accesses before exposing another host range.
    if (!dirty.empty()) {
      block(event, last);
      invalidate();
    }
    if (!ranges.empty()) vk(FlushMappedMemoryRanges(dev, uint32_t(ranges.size()), ranges.data()));
    VkSemaphore sems[2]{};
    Value values[2]{};
    VkPipelineStageFlags stages[2]{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
    uint32_t waits = 0;
    if (ready) {
      sems[waits] = event;
      values[waits++] = ready;
    }
    if (host_wait) {
      sems[waits] = host;
      values[waits++] = host_wait;
    }
    VkTimelineSemaphoreSubmitInfo ts{
        VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr, waits, values, 1, &signal};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts, waits, sems, stages, 1, &cmd, 1, &event};
    batch.submitted = timing::Clock::now();
    vk(QueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    dirty.swap(ranges);
    batch.count = n;
  }
};
}  // namespace
std::unique_ptr<Device> open(const vs_device* h) {
  auto v = std::make_unique<Vulkan>();
  v->init(h);
  return v;
}
}  // namespace physika::gpu
