// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/asset.h"
#include <zstd.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <future>

namespace physika::particles {
// Dense native channels. Blender 5.2 codec 3 stores byte-plane differences
// modulo 256. Older readers accept the same channels with codec 0.
using Bytes = std::vector<unsigned char>;
using File = std::filesystem::path;
static Bytes encode(const void *values, uint32_t n, bool compress, bool planar) {
  auto src=static_cast<const unsigned char*>(values);
  size_t size=12ull*n;
  if(compress) {
    Bytes planes(planar ? 0 : size);
    if(!planar) for(size_t j=0;j<12;++j) {
      auto dst=planes.data()+j*n;
      dst[0]=src[j];
      for(size_t i=1;i<n;++i) dst[i]=src[12*i+j]-src[12*(i-1)+j];
    }
    Bytes block(5+ZSTD_compressBound(size));
    auto written=ZSTD_compress(block.data()+5,block.size()-5,planar ? src : planes.data(),size,1);
    if(ZSTD_isError(written)) throw std::runtime_error(ZSTD_getErrorName(written));
    if(planar || written+4<size) {
      block[0]=3;
      uint32_t length=uint32_t(written);
      std::memcpy(block.data()+1,&length,4);
      block.resize(written+5);
      return block;
    }
  }
  Bytes block(1+size);
  std::memcpy(block.data()+1,src,size);
  return block;
}

static void check(bool ok) {
  if(!ok) throw std::runtime_error("Particle checkpoint differs or is damaged. Bake into a new folder.");
}
static void decode(std::istream &in,void *values,size_t n) {
  auto dst=static_cast<unsigned char*>(values);
  int codec=in.get();
  if(codec==0) {
    in.read(reinterpret_cast<char*>(dst),12*n);
    return;
  }
  uint32_t length;
  in.read(reinterpret_cast<char*>(&length),4);
  check(codec==3 && length<=ZSTD_compressBound(12*n));
  Bytes data(length),planes(12*n);
  in.read(reinterpret_cast<char*>(data.data()),length);
  check(ZSTD_decompress(planes.data(),planes.size(),data.data(),length)==planes.size());
  for(size_t j=0;j<12;++j) {
    unsigned char value=0;
    for(size_t i=0;i<n;++i) dst[12*i+j]=value+=planes[j*n+i];
  }
}
// Journal signatures hash fixed 1 MiB blocks, independent of channel boundaries.
// Hash the bytes we write. Reopening every just-closed frame for verification
// can stall on Windows. Resume still verifies the actual files from disk.
struct Blocks {
  Bytes buf=Bytes(1<<20);
  std::vector<core::Hash> hashes;
  void add(size_t size) { hashes.push_back(core::hash({buf.data(),size})); }
  core::Hash finish() const { return core::hash({hashes.data(),hashes.size()*sizeof(core::Hash)}); }
};

static core::Hash digest(const File &path) {
  std::ifstream in(path,std::ios::binary);
  in.exceptions(std::ios::badbit|std::ios::failbit);
  Blocks blocks;
  for(auto left=std::filesystem::file_size(path);left;) {
    size_t n=std::min<uintmax_t>(blocks.buf.size(),left);
    in.read(reinterpret_cast<char*>(blocks.buf.data()),n);
    blocks.add(n);
    left-=n;
  }
  return blocks.finish();
}

class CacheFile {
  std::ofstream out;
  Blocks blocks;
  size_t used=0;
  void flush() {
    out.write(reinterpret_cast<const char*>(blocks.buf.data()),used);
    blocks.add(used);
    used=0;
  }
public:
  explicit CacheFile(const File &path):out(path,std::ios::binary) {
    out.exceptions(std::ios::badbit|std::ios::failbit);
  }
  void write(const void *data,size_t size) {
    auto src=static_cast<const unsigned char*>(data);
    while(size) {
      size_t n=std::min(size,blocks.buf.size()-used);
      std::memcpy(blocks.buf.data()+used,src,n);
      src+=n;
      size-=n;
      used+=n;
      if(used==blocks.buf.size()) flush();
    }
  }
  std::string close() {
    if(used) flush();
    out.close();
    return core::hex(blocks.finish());
  }
};

// The journal commits playback together with the private steering state.
struct Bird {
  float rotation[4],heading[3],wander[3],acceleration[3];
};
static_assert(sizeof(Bird)==52);
struct Take {
  File dir;
  uint32_t n;
  bool compress;
  std::ofstream index;
  uint32_t completed=0;
  File frame(uint32_t i) const {
    std::ostringstream name;
    name<<"Physika_"<<std::setw(6)<<std::setfill('0')<<i<<"_00.bphys";
    return dir/name.str();
  }
  bool birds;
  File brain(uint32_t i) const { return dir/(std::to_string(i)+".flight"); }
  std::string signature(uint32_t i) const {
    auto hash=core::hex(digest(frame(i)));
    if(i && birds) hash+=core::hex(digest(brain(i)));
    return hash;
  }
  void save(uint32_t i,const void *a,const void *b=nullptr,bool planar=false,const Bird *state=nullptr) {
    CacheFile out(frame(i));
    uint32_t header[]={65537,n,i?(birds?14u:6u):64u};
    out.write("BPHYSICS",8);
    out.write(header,sizeof(header));
    auto write=[&](const Bytes &data){
      out.write(data.data(),data.size());
    };
    if(b && n>=16384) {
      auto second=std::async(std::launch::async,encode,b,n,compress,planar);
      write(encode(a,n,compress,planar));
      write(second.get());
    } else {
      write(encode(a,n,compress,planar));
      if(b) write(encode(b,n,compress,planar));
    }
    std::string steering;
    if(i && birds) {
      // Native quaternion channel, uncompressed in both Blender versions.
      check(state);
      unsigned char codec=0;
      out.write(&codec,1);
      for(uint32_t j=0;j<n;++j)
        out.write(state[j].rotation,16);
      CacheFile extra(brain(i));
      extra.write(state,sizeof(Bird)*n);
      steering=extra.close();
    }
    index<<out.close()<<steering<<std::endl;
  }
  Take(const File &input,const File &folder,uint32_t count,bool codec,const std::string &device,
       const void *life,void *p,void *v,uint32_t frames,std::vector<Bird> &flight):
       dir(folder),n(count),compress(codec),birds(!flight.empty()) {
    auto journal=dir/"checkpoint";
    auto key=std::string(PHYSIKA_BUILD)+" "+core::hex(digest(input))+" "+core::hex(core::hash({device.data(),device.size()}));
    index.exceptions(std::ios::badbit|std::ios::failbit);
    if(std::filesystem::create_directory(dir)) {
      auto pending=dir/"checkpoint.pending";
      index.open(pending,std::ios::binary);
      index<<key<<'\n';
      index.close();
      std::filesystem::rename(pending,journal);
      index.open(journal,std::ios::binary|std::ios::app);
      save(0,life);
      return;
    }
    std::ifstream log(journal,std::ios::binary);
    std::string line;
    check(std::getline(log,line) && !log.eof() && line==key);
    auto end=log.tellg();
    uint32_t entries=0;
    while(std::getline(log,line) && !log.eof()) {
      check(entries<=frames && line==signature(entries));
      ++entries;
      end=log.tellg();
    }
    check(log.eof());
    log.close();
    std::filesystem::resize_file(journal,end);
    index.open(journal,std::ios::binary|std::ios::app);
    if(!entries) { save(0,life); return; }
    completed=entries-1;
    if(completed) {
      std::ifstream in(frame(completed),std::ios::binary);
      in.exceptions(std::ios::badbit|std::ios::failbit);
      in.seekg(20);
      decode(in,p,n);
      decode(in,v,n);
      if(birds) {
        std::ifstream extra(brain(completed),std::ios::binary);
        extra.exceptions(std::ios::badbit|std::ios::failbit);
        extra.read(reinterpret_cast<char*>(flight.data()),sizeof(Bird)*n);
      }
    }
  }
};
}
