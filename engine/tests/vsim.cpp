// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/vsim.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace physika::core;
namespace fs = std::filesystem;

static void require(bool ok) {
  if (!ok)
    throw std::runtime_error("vsim invariant");
}
template <class F> static void refuses(F f) {
  try {
    f();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error("invalid input accepted");
}

int main(int argc, char **argv) {
  auto fire = vsim::resolved_manifest(R"({"vsim":1,"physika":2,"engine":{"build":""},
    "intent":[{"kind":"smoke"},{"kind":"fire"},{"kind":"fire","flows":[{}]}],
    "grids":{"fire.0":{"clip":[[0,0,0],[1,1,1]],"fields":[{"name":"flame","unit":""}]},
             "fire.1":{"clip":[[0,0,0],[1,1,1]],"fields":[{"name":"flame","unit":""}]}}})", "test");
  auto front = fire.find("front");
  require(front != std::string::npos && front < fire.find("fire.1") && front == fire.rfind("front"));
  require(vsim::resolved_manifest(fire, "test") == fire);
  auto path =
      fs::temp_directory_path() /
      ("vsim-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  if (argc > 1)
    path = argv[1];
  require(fs::create_directory(path));
  vsim::Directory dir{path};
  fs::create_directory(path / "packs");
  std::ofstream(path / "packs/scene.pack");
  std::string m =
      R"({"vsim":1,"physika":2,"up":"+Y","units":"SI","origin":[0,0,0],
 "clock":{"t0":"0","spans":[{"ticks":2,"dt":"1001/24000"}]},"seed":"18446744073709551615",
 "rigid":{"substeps":10,"iterations":10},"intent":[],"objects":[],"slots":[],
 "streams":{},"imports":[],"dense":[],"prototypes":[],
 "schemas":{"points":[{"name":"P","type":"f32x3","roles":1,"unit":"m"},{"name":"hidden","type":"u8","roles":2,"unit":""}]},
 "grids":{"dust.0":{"h":0.5,"clip":null,"fields":[{"name":"density","type":"f32","unit":"1/m","roles":1,"background":[0],"class":"fog"}]}},
 "engine":{"build":"","kernels":{},"slang":""}})";
  std::string s = R"({"tables":{},"tracks":[],"assets":{},"lineage":{}})";
  std::ofstream(path / "manifest.json") << vsim::resolved_manifest(m, "test");
  std::ofstream(path / "scene.json") << s;
  refuses(
      [&] { vsim::load(m.substr(0, m.size() - 1) + ",\"vsim\":1}", s, {}); });
  refuses([&] { vsim::load(m, "{}", {}); });
  // Timestamps from saved 0.4.2 files. A half-speed particle batch starts just before
  // tick six. At 23.976 fps a drain stops 14 ns into the disabled frame.
  auto saved = [&](std::string dt) {
    auto text=m;
    auto put=[&](std::string key, std::string value) {
      text.insert(text.find(key)+key.size(),value);
    };
    std::string span=R"("ticks":2,"dt":"1001/24000")";
    text.replace(text.find(span),span.size(),R"("ticks":8,"dt":")"+dt+'"');
    put(R"("streams":{)", R"("1":"rigid:world/links","2":"rigid:world/objects","3":"rigid:world/pieces")");
    put(R"("objects":[)", R"({"key":"a","name":"a","id":"562949953421312","piece":"844424930131968","link":"0","parent":"0"})");
    put(R"("intent":[)", R"({"kind":"fire","material":"wood","name":"gas","targets":["a"],
      "profile":{"area":1,"fall":0,"life":4,"speed":1,"burn":5,"heat":593,"cooling":1,"soot":1,"decay":0,"fade":0,"burn_limit":1,"flame_curl":0},
      "amount":0,"voxel":0.05,"turbulence":0,"start":0,"duration":0,"wind_x":0,"wind_y":0,"wind_z":0,
      "closed":0,"buoyancy":0,"heat_lift":0,"flows":[
      {"target":"a","thickness":0,"volume":1,"inherit":0,"normal":0,"absolute":1,"velocity":0,
       "sample":[0,0,0,1,0,0,0,0.10416666666666666,0.125,1,0,393,0,1,1,1],"tick":6,"particles":[[0,0,0,1,0,0,0,1]]},
      {"target":"a","thickness":0,"volume":1,"inherit":0,"normal":0,"absolute":1,"velocity":0,
       "sample":[0,0,0,1,0,0,0,0.12,0.29195834696292877,0,0,293,0,1,2,1]},
      {"target":"a","thickness":0,"volume":1,"inherit":0,"normal":0,"absolute":1,"velocity":0,
       "sample":[0,0,0,1,0,0,0,0.041708335280418396,0.04171,1,0,393,0,1,0,1]},
      {"target":"a","thickness":0,"volume":1,"inherit":0,"normal":0,"absolute":1,"velocity":0,
       "sample":[0,0,0,1,0,0,0,0.9,1.0000005,0,0,293,0,1,2,1],"tick":2,"particles":[]},
      {"target":"a","thickness":0,"volume":1,"inherit":0,"normal":0,"absolute":1,"velocity":0,
       "sample":[0,0,0,1,0,0,0,1.9999995,2.1,1,0,393,0,1,0,1],"tick":2,"particles":[]}]})");
    auto scene=R"({"tables":{},"tracks":[],"assets":{},"lineage":{
      "2":[{"first":"562949953421312","count":1,"cause":0,"parent":"0","root":"562949953421312","tick":0}],
      "3":[{"first":"844424930131968","count":1,"cause":0,"parent":"562949953421312","root":"562949953421312","tick":0}]}})";
    return vsim::load(text,scene,{}).records.at(0).flows;
  };
  auto half=saved("1/48"), film=saved("1001/24000");
  require(half[0].tick==6 && half[0].event[0]==5./48);
  require(film[0].event[0]==5*1001./24000); // The tag owns the batch.
  require(film[1].event[0]==.12 && film[1].event[1]==7*1001./24000);
  require(film[2].sample[7]==float(1001./24000) && film[2].sample[8]==.04171f);
  // A sliver across either edge of the tagged tick [1,2] rounds away.
  auto unit=saved("1");
  require(unit[3].event[0]==unit[3].event[1]);
  require(unit[4].sample[7]==unit[4].sample[8]);
  vsim::Catalog cat;
  auto in = vsim::load(m, s, {}, UINT64_MAX, &cat);
  require(in.gravity[1] == -9.81f && in.seed == UINT64_MAX);
  require(cat.empty());
  require(combine(in.contact.friction, 20, 2) == 10 && combine(in.contact.restitution, .25f, .5f) == .125f);
  auto rules = m;
  rules.insert(m.find("\"iterations\""), R"("friction_combine":"geometric_mean","restitution_combine":"max",)");
  auto contact = vsim::load(rules, s, {}).contact;
  require(combine(contact.friction, 16, 25) == 20 && combine(contact.restitution, .25f, .5f) == .5f);
  rules.replace(rules.find("geometric_mean"), 14, "average");
  refuses([&] { vsim::load(rules, s, {}); });
  Generation g{in.clock.at(0), 42};
  Table t(in.schemas.at("points"));
  t.reserve(90000);
  t.resize(90000);
  auto p = t.get<float>("P", 3);
  for (int i = 0; i < 270000; i++)
    p[i] = float(i);
  g.tables.emplace("points", std::move(t));
  g.tables.emplace(
      "private", Table(TableDecl{"private", {{"state", Type::u32, 1, STATE}}}));
  Grid grid(in.grids.front());
  grid.reserve(1);
  grid.resize(1);
  auto keys = grid.keys.get<int32_t>("keys", 3);
  keys[0] = -8;
  keys[1] = keys[2] = 0;
  grid.rebuild();
  auto density = grid.values.get<float>("density");
  for (int i = 0; i < 512; i++)
    density[i] = float(i);
  g.grids.emplace("dust.0", std::move(grid));
  auto write = [&](auto &b, auto data) { dir.write(b, data); };
  refuses([&] {
    vsim::index(g, cat, [&](auto &b, auto data) {
      write(b, data);
      if (b.offset)
        throw Error("test.stop", "stop", "retry");
    });
  });
  require(cat.empty());
  auto index = vsim::index(g, cat, write);
  require(cat.size() == 4 && index.json.find("hidden") == std::string::npos);
  require(vsim::inspect(path).find("\"last_tick\":-1") != std::string::npos);
  refuses([&] { dir.publish(0, index.json, index.pack_bytes+1); });
  dir.publish(0, index.json, index.pack_bytes);
  refuses([&] { dir.publish(0, index.json, index.pack_bytes); });
  g.tick = in.clock.at(1);
  index = vsim::index(g, cat, write);
  require(index.pack_bytes == 0);
  dir.publish(1, index.json, index.pack_bytes);
  require(fs::file_size(path / "packs/000001.pack") == 0);
  require(vsim::inspect(path).find("\"last_tick\":1") != std::string::npos);
  float x = 3;
  Block b{hash({&x, 4}), "scene", 0, 4};
  Track track{1, 1, "sample", 1, {{"x", {b}}}};
  TableDecl decl{"sample", {{"x", Type::f32}}};
  int reads = 0;
  auto read = [&](auto &, void *out) {
    ++reads;
    std::memcpy(out, &x, 4);
  };
  refuses([&] { vsim::sample(track, decl, read, 3); });
  require(!reads);
  require(*vsim::sample(track, decl, read, 4).get<float>("x") == 3);
  x = 4;
  refuses([&] { vsim::sample(track, decl, read); });
  if (argc == 1)
    fs::remove_all(path);
  std::cout << "VSIM PASS\n";
}
