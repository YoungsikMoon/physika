// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <atomic>
#include <future>
#include <new>
#include <system_error>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

namespace physika::liquid {
// The add-on may already be preparing neighbouring frames. Share the
// helper budget across calls. Each query keeps its serial donor order.
inline std::atomic<unsigned> helpers{0};

inline unsigned workerLimit() {
  unsigned n=std::thread::hardware_concurrency();
#ifdef __linux__
  cpu_set_t allowed;
  if(sched_getaffinity(0,sizeof(allowed),&allowed)==0) n=CPU_COUNT(&allowed);
#endif
  return std::clamp(n,1u,16u);
}

template<class F> void queries(int count,int grain,F process,unsigned threads=16) {
  if(count<=grain || threads<=1) { process(0,count);return; }
  auto limit=std::min(std::min(workerLimit(),threads)-1,unsigned((count-1)/grain));
  std::atomic<int64_t> next{0};
  auto range=[&] {
    auto first=next.fetch_add(grain);
    if(first>=count) return false;
    try {
      process(int(first),int(std::min<int64_t>(count,first+grain)));
    } catch(...) {
      // The caller and other workers may finish their current ranges.
      next.store(count);
      throw;
    }
    return true;
  };
  auto work=[&] { while(range()) {} };
  struct Slots {
    unsigned held=0;
    ~Slots() { helpers-=held; }
  } slots;
  std::vector<std::future<void>> jobs;
  jobs.reserve(limit);
  // A short mesh cut may own the entire budget when a long film gather
  // starts. Only the caller recruits, at range boundaries, until full.
  auto recruit=[&] {
    auto used=helpers.load();
    while(used<limit && next.load()<count-grain) {
      if(!helpers.compare_exchange_weak(used,used+1)) continue;
      ++used;
      ++slots.held;
      try {
        jobs.push_back(std::async(std::launch::async,work));
        continue;
      } catch(const std::system_error &e) {
        if(e.code()!=std::errc::resource_unavailable_try_again) throw;
      } catch(const std::bad_alloc &) {
        // A query that is already running needs no more helpers to finish.
      }
      // Existing workers and the caller share the same queue.
      --slots.held;
      --helpers;
      limit=slots.held; // Do not retry without threads or memory.
    }
  };
  do {
    if(slots.held<limit) recruit();
  } while(range());
  for(auto &job:jobs) job.get();
}
}
