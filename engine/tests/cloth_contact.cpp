// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "cloth_solve.cpp"

// Three leaves visit heap slots 4, 5, 3. The query at slot 3 starts
// clear of both neighbours, then moves into contact inside the margin.
// Compare replay, eviction and a fresh traversal on the same sweep.
static bool nearbyFaces() {
  Params_0 p{};
  p.passId_0 = 10;
  p.vertices_0 = 9;
  p.leaves_0 = 3;
  p.rounds_0 = p.stride_0 = 1;
  p.dt_0 = p.frac_0 = 1;
  Fabric_0 material{};
  material.selfGap_0 = .1f;
  uint32_t order[] = {0, 2, 1}, faces[] = {0,1,2,3,4,5,6,7,8};
  uint32_t sections[4]{}, owners[9]{}, incident[] = {0}, visits[10]{};
  Vector<uint32_t, 2> ranges[9]{};
  Vector<float, 4> contacts[99]{};
  Bounds_0 tree[6]{};
  Node_0 rest[9]{};
  float old[27]{}, pos[27]{}, weight[9]{};
  for (int i = 0; i < 9; ++i) {
    weight[i] = 1;
    rest[i].x_0 = pos[3*i] = old[3*i] = i%3 == 1;
    rest[i].y_0 = pos[3*i+1] = old[3*i+1] = i%3 == 2;
    rest[i].z_0 = i < 3 ? .3f : 0;
    pos[3*i+2] = old[3*i+2] = i < 3 ? .11f : i < 6 ? 0.f : -.005f;
  }
  GlobalParams_0 g{};
  g.elements_0 = {sections,4};
  g.materials_0 = {&material,1};
  g.owner_0 = {owners,9};
  g.faces_0 = {faces,9};
  g.order_0 = {order,3};
  g.tree_0 = {tree,6};
  g.offsets_0 = {ranges,9};
  g.incident_0 = {incident,1};
  g.visits_0 = {visits,10};
  g.contact_0 = {contacts,99};
  g.rest_1 = {rest,9};
  g.weight_0 = {weight,9};
  g.pos_0 = {pos,27};
  g.old_0 = {old,27};
  KernelContext_0 context{&g};
  tree[1] = {0,0,-.005f,1,1,.11f};
  tree[2] = {0,0,-.005f,1,1,0};
  tree[4] = {0,0,-.005f,1,1,-.005f};
  tree[5] = {0,0,0,1,1,0};
  auto walk = [&](float slack, float z) {
    p.slack_0 = slack;
    for (int j : {2,5,8}) pos[j] = z;
    tree[3] = {0,0,z,1,1,.11f};
    walkFaces_0(&p,0,1,&context);
    return contacts[0].w;
  };
  float depth = walk(0,.09f);
  if (!(depth > 0)) return false;
  for (unsigned capacity : {1u,2u}) {
    p.batchSize_0 = capacity;
    if (walk(.05f,.11f) != 0 || visits[1] != (capacity == 1 ? 0u : 3u)) return false;
    if (capacity == 2 && (visits[4] != 4 || visits[5] != 5)) return false;
    if (walk(-1,.09f) != depth) return false;
  }
  return true;
}

// Two skew edges meet inside the press at 1/4 of the query edge.
// No query corner lies within the other triangle's 3 mm shell.
// A stationary overlap of the shells must not launch the corners,
// but a through-hit must move both ends, favouring the nearer end.
static bool pressedEdges() {
  Params_0 p{};
  p.passId_0 = 10;
  p.vertices_0 = 15;
  p.leaves_0 = 5;
  p.sheets_0 = 4;
  p.rounds_0 = p.stride_0 = 1;
  p.dt_0 = p.frac_0 = 1;
  p.shell_0 = .003f;
  Fabric_0 materials[4]{};
  for (auto &m : materials) m.shell_1 = .003f;
  materials[0].selfGap_0 = .003f;
  uint32_t order[] = {0, 1, 2, 3, 4}, faces[15], owners[15]{};
  uint32_t sections[4]{}, incident[] = {0}, visits[10]{};
  Vector<uint32_t, 2> ranges[15]{};
  Vector<float, 4> contacts[165]{};
  Bounds_0 tree[10]{};
  for (auto &box : tree) box = {-.1f,-.1f,-.02f,.1f,.1f,.02f};
  Node_0 rest[15]{};
  float old[45]{}, pos[45]{}, weight[15]{};
  auto vertex = [&](int i, float x, float y, float z) {
    faces[i] = i;
    weight[i] = i < 6;
    owners[i] = i < 6 ? 0 : i/3-1;
    rest[i].x_0 = pos[3*i] = old[3*i] = x;
    rest[i].y_0 = pos[3*i+1] = old[3*i+1] = y;
    pos[3*i+2] = old[3*i+2] = z;
    rest[i].z_0 = i < 3 ? z+.004f : z;
  };
  vertex(0,-.01f,0,.0008f);
  vertex(1,.03f,0,.0008f);
  vertex(2,.025f,.02f,.0014f);
  vertex(3,0,-.02f,0);
  vertex(4,0,.02f,0);
  vertex(5,.01f,-.025f,-.001f);
  for (int i : {6,9,12}) {
    float z = i == 6 ? -.0075f : i == 9 ? .0075f : .009f;
    vertex(i,-.08f,-.08f,z);
    vertex(i+1,.08f,-.08f,z);
    vertex(i+2,0,.08f,z);
  }
  GlobalParams_0 g{};
  g.elements_0 = {sections,4};
  g.materials_0 = {materials,4};
  g.owner_0 = {owners,15};
  g.faces_0 = {faces,15};
  g.order_0 = {order,5};
  g.tree_0 = {tree,10};
  g.offsets_0 = {ranges,15};
  g.incident_0 = {incident,1};
  g.visits_0 = {visits,10};
  g.contact_0 = {contacts,165};
  g.rest_1 = {rest,15};
  g.weight_0 = {weight,15};
  g.pos_0 = {pos,45};
  g.old_0 = {old,45};
  KernelContext_0 context{&g};
  SweepTri_0 sample{};
  materials[2].backfaceCull_0 = materials[3].backfaceCull_0 = 1;
  if (layerClearance_0(&p,&sample,0,{0,0,0},{0,0,1},.003f,1.f,&context) >= 0) return false;
  // Translate both walls and the sample 10 mm up. A late witness
  // above the initial roof is still on its front side throughout.
  for (int i=6; i<15; ++i) old[3*i+2] -= .010f;
  for (int i : {9,12}) std::swap(faces[i],faces[i+1]);
  sample.a_1.z = sample.b_1.z = sample.c_1.z = -.010f;
  for (float time : {0.f, .5f, 1.f}) {
    float gap = layerClearance_0(&p,&sample,0,{0,0,.010f*(time-1)},{0,0,1},.003f,time,&context);
    if (std::abs(gap-.0015f)>1e-8f) return false;
  }
  for (int i=6; i<15; ++i) old[3*i+2] = pos[3*i+2];
  for (int i : {9,12}) std::swap(faces[i],faces[i+1]);
  materials[2].backfaceCull_0 = materials[3].backfaceCull_0 = 0;
  float first = 0;
  do {
    float gap = layerClearance_0(&p,&sample,0,{0,0,0},{0,0,1},.003f,1.f,&context);
    if (std::abs(gap-.0015f) > 1e-8f) return false;
    pos[2] = pos[5] = .0008f;
    walkFaces_0(&p,0,1,&context);
    if (contacts[0].w || contacts[4].w || contacts[8].w) return false;
    pos[2] = pos[5] = -.0005f;
    walkFaces_0(&p,0,1,&context);
    if (!(contacts[0].w > contacts[4].w && contacts[4].w > 0 &&
          contacts[0].z > .99f && contacts[4].z > .99f)) return false;
    if (first && first != contacts[0].w) return false;
    first = contacts[0].w;
  } while (std::next_permutation(order+1,order+5));
  // A supported mobile patch shares its pressure through the contact
  // graph. With one pinned corner the patch cannot enter that graph.
  pos[0] = old[0] = -.0001f;
  pos[2] = pos[5] = .0008f;
  for (int j=3; j<6; ++j) contacts[150+j].z = 1;
  walkFaces_0(&p,0,1,&context);
  if (!(contacts[0].w>0 && contacts[1].w<0)) return false;
  weight[3] = 0;
  walkFaces_0(&p,0,1,&context);
  if (!(contacts[0].w>0 && contacts[1].w>=2)) return false;
  weight[3] = 1;
  pos[0] = old[0] = -.01f;
  // A thin roof at 9.2 mm admits the single layer. The thicker
  // roof at 10 mm must still pair with the bottom wall.
  uint32_t opposite = 0, jaw = 0;
  float velocity[45]{};
  g.vel_0 = {velocity,45};
  materials[2].shell_1 = 0;
  for (int i=6; i<15; ++i)
    pos[3*i+2] = old[3*i+2] = i<9 ? 0 : i<12 ? .0092f : .010f;
  pos[2] = old[2] = .005f;
  do {
    Vector<float,3> dx, axis, motion;
    bool layered;
    if (!pinch_0(&p,0,4,{0,0,1,.001f},0,0,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
        layered || std::abs(dx.z)>1e-7f || axis.z<.99f) return false;
  } while (std::next_permutation(order+1,order+5));
  // With no incoming penetration an exact fit must retain its normal.
  for (int i=9; i<15; ++i) pos[3*i+2] = old[3*i+2] = .012f;
  pos[2] = old[2] = .006f;
  Vector<float,3> dx, axis, motion;
  bool layered;
  if (!pinch_0(&p,0,4,{},0,0,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      layered || axis.z<.99f || std::abs(dx.z)>1e-7f) return false;
  // A farther, thicker roof still needs half a millimetre of relief.
  materials[2].shell_1 = .003f;
  materials[3].shell_1 = p.shell_0 = .005f;
  for (int i=12; i<15; ++i) pos[3*i+2] = old[3*i+2] = .013f;
  do {
    if (!pinch_0(&p,0,4,{},0,0,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
        layered || std::abs(dx.z+.0005f)>1e-7f) return false;
  } while (std::next_permutation(order+1,order+5));
  // The 0.5 mm downward wall correction would pass through a
  // neighbouring fold with 0.21 mm left. Each side can use 0.1 mm
  // after reserving contact tolerance. The jaws own normal speed.
  float corrections[60]{};
  g.correction_0 = {corrections,60};
  p.passId_0 = 5;
  ranges[0].y = 1;
  contacts[0] = contacts[1] = contacts[2] = contacts[3] = {};
  contacts[60] = {0,0,1,-.00021f};
  contacts[62] = {};
  contacts[150] = {0,0,1,4};
  responsePass_0(&p,0,1,true,&context);
  if (std::abs(pos[2]-.0059f)>1e-7f || corrections[0] || contacts[150].w!=4)
    return false;
  pos[2] = .006f;
  opposite = 3;
  // A two-sided sheet behind a held floor is not a nearer roof.
  // A roof that swept through the floor in this step still opposes it.
  materials[3].shell_1 = p.shell_0 = .003f;
  for (int i=12; i<15; ++i) pos[3*i+2] = old[3*i+2] = -.003f;
  do {
    if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
        std::abs(dx.z)>1e-7f) return false;
  } while (std::next_permutation(order+1,order+5));
  materials[3].backfaceCull_0 = 1;
  std::swap(faces[12],faces[13]);
  if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      std::abs(dx.z)>1e-7f) return false;
  // A distant endpoint can see the back-facing spur. That cannot
  // pull this corner through the floor to a disconnected wall.
  old[5] = -.005f;
  opposite = 3;
  if (!pinch_0(&p,0,4,{0,0,1,.001f},1,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      opposite!=3 || std::abs(dx.z)>1e-7f) return false;
  old[5] = .0008f;
  opposite = 3;
  materials[3].backfaceCull_0 = 0;
  std::swap(faces[12],faces[13]);
  // A disconnected underside in the roof mesh is not the held face.
  for (int i=12; i<15; ++i) owners[i] = 2;
  if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      std::abs(dx.z)>1e-7f) return false;
  for (int i=12; i<15; ++i) owners[i] = 3;
  // If the real roof slides out of reach, the spur still cannot pair.
  for (int i=9; i<12; ++i) pos[3*i] += .3f;
  if (pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context)) return false;
  for (int i=9; i<12; ++i) pos[3*i] = old[3*i];
  for (int i=12; i<15; ++i) old[3*i+2] = .013f;
  if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      std::abs(dx.z+.0075f)>1e-7f) return false;
  // Give both features to the same wall. Its nearest feature lies
  // 6 mm away. Ranking the farther feature by negative depth would
  // drive the corner 7.5 mm through the floor.
  for (int i=12; i<15; ++i) owners[i] = 2;
  do {
    opposite = 3;
    if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
        opposite!=3 || std::abs(dx.z)>1e-7f) return false;
  } while (std::next_permutation(order+1,order+5));
  for (int i=12; i<15; ++i) owners[i] = 3;
  // A rotating roof must be classified in its initial orientation,
  // independently of which vertex is first in the face.
  for (int i=12; i<15; ++i) pos[3*i+2] = .010f-.17f*pos[3*i];
  for (int k=0; k<3; ++k) {
    opposite = 3;
    if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) || dx.z>=0)
      return false;
    std::rotate(faces+12,faces+13,faces+15);
  }
  // Slide across the diagonal of a triangulated roof while it is
  // through the floor. Face 3 no longer reaches the new position.
  vertex(6,-.20f,-.08f,0);
  vertex(8,-.08f,.08f,0);
  vertex(12,-.16f,.08f,-.003f);
  owners[12] = 2;
  faces[12] = 9;
  faces[13] = 11;
  faces[14] = 12;
  for (int i=9; i<12; ++i) pos[3*i+2] = old[3*i+2] = -.003f;
  old[0] = -.03f;
  pos[0] = -.06f;
  opposite = 3;
  if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      opposite!=4 || std::abs(dx.z+.0075f)>1e-7f) return false;
  // Reverse the pair. Face 3 generated the contact but face 4
  // supplies the supporting plane and must be the next retained key.
  opposite = 3;
  if (!pinch_0(&p,0,5,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      jaw!=4 || opposite!=2) return false;
  // The next triangle can curve away while the jaw is still
  // pressing. Keep the side on this shared, consistently wound edge.
  old[38] = pos[38] = -.004f;
  opposite = 3;
  if (!pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context) ||
      opposite!=4 || dx.z>=0) return false;
  // Leave a 50 mm gap instead. The disconnected face cannot inherit
  // the original side, including when it generates the next hit.
  vertex(12,-.20f,-.08f,-.003f);
  vertex(13,-.09f,-.08f,-.003f);
  vertex(14,-.09f,.08f,-.003f);
  for (int i=12; i<15; ++i) owners[i] = 2;
  pos[0] = -.11f;
  opposite = 3;
  if (pinch_0(&p,0,4,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context)) return false;
  opposite = 3;
  return !pinch_0(&p,0,6,{},0,4,&opposite,&jaw,&dx,&axis,&motion,&layered,&context);
}

int main() {
  if (!pressedEdges()) {
    std::fprintf(stderr, "Pressed edge contact or support order changed\n");
    return 1;
  }
  // Exit along +Z from a 0.55 mm shell. The offset face can extend
  // past the projected rim, or the rim itself can be the last hit.
  using Point = Vector<float, 3>;
  auto checkExit = [](Point a, Point b, Point c, double expected) {
    Point w;
    float depth = shellExit_0(a, b, c, {0, 0, 1}, .00055f, &w);
    if (std::abs(depth - expected) < 1e-6 && std::abs(w.x + w.y + w.z - 1) < 1e-5)
      return true;
    std::fprintf(stderr, "Shell exit %g, expected %g, weights %g %g %g\n",
                 depth, expected, w.x, w.y, w.z);
    return false;
  };
  if (!checkExit({.00005f, -.001f, -.0006f}, {.0005f, 0, -.00015f},
                 {.00005f, .001f, -.0006f}, .00055*std::sqrt(2.) - .00065) ||
      !checkExit({.000005f, -.001f, .0003f}, {.002005f, 0, -.0017f},
                 {.000005f, .001f, .0003f}, .0003 + std::sqrt(.00055*.00055 - .000005*.000005)))
    return 1;

  // A nearly vertical edge has an almost tangential optimum.
  // Intersect its offset line in double using the actual float inputs.
  Point a{.000549f, 0, -.00055f}, b{.000551f, 0, .01338f};
  double rise = double(b.z) - a.z, span = double(b.x) - a.x;
  if (!checkExit(a, b, {.000551f, .005f, -.00055f},
                 a.z + (.00055f*std::hypot(rise, span) - a.x*rise)/span))
    return 1;

  if (!nearbyFaces()) {
    std::fprintf(stderr, "Nearby face replay disagrees with the full sweep\n");
    return 1;
  }
  // Both endpoints pierce the plane. The tip clears at t=.5 and
  // the far edge closes again at t=10/11.
  SweepTri_0 panel{{0,0,-1e-5f},{1,0,1e-5f},{0,1,1e-5f},
                   {0,0,1e-5f},{1,0,-1e-6f},{0,1,-1e-6f}};
  SweepTri_0 plane{{-2,-2,0},{4,-2,0},{-2,4,0},{-2,-2,0},{4,-2,0},{-2,4,0}};
  auto t = firstOpening_0(&panel, &plane);
  if (!(t > .5f && t < 10.f/11)) return 1;
  panel = {{0,0,-1e-5f},{1,0,1e-5f},{0,1,1e-5f},{0,0,1e-5f},{1,0,0},{0,1,0}};
  if (!(firstOpening_0(&panel, &plane) < 1)) return 1;
  // Both events occur before 2^-24 but enclose a real gap.
  panel = {{0,0,-0x1p-33f},{1,0,0x3p-34f},{0,1,0x3p-34f},
           {0,0,0x1p-6f},{1,0,-0x1p-6f},{0,1,-0x1p-6f}};
  t = firstOpening_0(&panel, &plane);
  if (!(t > 0x1p-27f && t < 0x3p-28f)) return 1;
  // The separating axis at mid-sweep is neither endpoint normal.
  SweepTri_0 turn{{1,0,-1},{-3,-2,1},{5,2,1},{1,0,-1},{5,-2,1},{-3,2,1}};
  SweepTri_0 base{{-.25f,-1,0},{.25f,-1,0},{0,1,0},{-.25f,-1,0},{.25f,-1,0},{0,1,0}};
  if (!(firstOpening_0(&turn, &base) < 1)) return 1;

  SweepTri_0 line{{0,0,0},{1,0,0},{1,0,0},{0,0,0},{1,1,0},{1,1,0}};
  for (float t : {0.f, .25f, 1.f}) {
    auto w = coordinates_0(&line, {t,t/2,0,.5f});
    if (w.x != 1-t || w.y != t || w.z != 0) return 1;
  }
  // Two shallow wedges share the tilted middle direction. Whether
  // it arrives first or last, the outer planes squeeze the sheet.
  float start[] = {0,0,0, 1,0,0, 0,1,0, 0,0,1};
  uint32_t face[] = {0,1,2, 0,2,3}, index[] = {0,1};
  GlobalParams_0 params{};
  uint32_t elements[4]{}; // Empty section table selects mesh contacts, with no strand guides.
  params.elements_0 = {elements, 4};
  params.old_0 = {start, 12};
  params.faces_0 = {face, 6};
  Vector<uint32_t, 2> ranges[] = {{0, 2}};
  params.offsets_0 = {ranges, 1};
  params.incident_0 = {index, 2};
  KernelContext_0 context{&params};
  Vector<float, 4> hits[] = {{0,0,1,.003f}, {.98f,0,.2f,.002f}, {.6f,0,-.8f,.001f}};
  int order[] = {0,1,2};
  do {
    // Equal-area crease, with either face first in the incidence list.
    std::swap(index[0], index[1]);
    Corner_0 corner{};
    for (int j : order)
      gather_0(&corner, 0, hits[j], {0,0,0,-1.f-j}, 0, 0, &context);
    if (corner.plane_0.w != hits[0].w || corner.second_0.w != hits[2].w) {
      std::fprintf(stderr, "Lost opposing plane for order %d%d%d\n", order[0], order[1], order[2]);
      return 1;
    }
  } while (std::next_permutation(order, order+3));

  // The first face has an independent transmitted Y reaction. The
  // second face wins along X, but cannot resolve Y with that normal.
  Params_0 pass{};
  pass.passId_0 = 5;
  pass.count_0 = pass.laneWidth_0 = pass.stride_0 = 1;
  pass.dt_0 = pass.frac_0 = 1;
  pass.vertices_0 = 4;
  pass.leaves_0 = 2;
  Vector<float, 4> contacts[60]{};
  contacts[0] = {1,0,0,.002f};
  contacts[1].w = 1;
  contacts[24] = {0,1,0,.001f};
  contacts[25].w = 2; // Independent inherited plane, separate from direct contacts.
  contacts[12] = {1,0,0,.003f};
  contacts[13].w = 1;
  float position[12]{}, velocity[12]{}, correction[16]{}, weight[] = {1};
  Fabric_0 fabric{};
  params.args_0 = {&pass, 1};
  params.pos_0 = {position, 12};
  params.vel_0 = {velocity, 12};
  params.correction_0 = {correction, 16};
  params.weight_0 = {weight, 1};
  params.materials_0 = {&fabric, 1};
  params.owner_0 = {index, 1};
  params.contact_0 = {contacts, 60};
  ComputeVaryingInput range{};
  range.endGroupID = {1,1,1};
  cloth_solve(&range, nullptr, &params);
  if (position[0] != .003f || position[1] != .001f) {
    std::fprintf(stderr, "Lost incident support: %g %g\n", position[0], position[1]);
    return 1;
  }

  // Do not count the winning corner's Y reaction twice at the
  // expense of Z, or undo it with a conflicting oblique reaction.
  contacts[14] = {0,1,0,.002f};
  contacts[0] = {0,0,1,.001f};
  contacts[24] = contacts[14];
  for (int i = 0; i < 2; ++i) {
    std::fill_n(position, 12, 0.f);
    cloth_solve(&range, nullptr, &params);
    if (position[0] != .003f || position[1] != .002f || position[2] != .001f) {
      std::fprintf(stderr, "Lost independent incident support\n");
      return 1;
    }
    contacts[24] = {0,-.6f,.8f,.002f};
  }

  // Eligibility against Y must also apply to the provisional primary
  // from the losing face, not just its secondary.
  contacts[0] = {0,-.6f,.8f,.001f};
  contacts[24] = {0,.8f,.6f,.002f};
  std::fill_n(position, 12, 0.f);
  cloth_solve(&range, nullptr, &params);
  if (position[1] < .002f || position[2] <= 0) {
    std::fprintf(stderr, "Incident primary undid a retained support\n");
    return 1;
  }

  // Friction removes the Z slip. This opens a deficit on the tilted
  // plane even though the winning pair alone covered it before drag.
  contacts[0] = {1,0,0,.002f};
  contacts[24] = {0,.8f,.6f,.0015f};
  fabric.friction_0 = 1;
  position[0] = -.003f;
  position[1] = 0;
  position[2] = .001f;
  cloth_solve(&range, nullptr, &params);
  if (.8f*position[1] + .6f*(position[2]-.001f) < .0015f-1e-8f) {
    std::fprintf(stderr, "Lost support after drag\n");
    return 1;
  }

  // A larger remaining Z deficit must not replace the direct Y hit.
  contacts[14] = {};
  contacts[0] = {0,1,0,.002f};
  contacts[24] = {0,0,1,.0015f};
  position[0] = -.003f;
  position[1] = 0;
  position[2] = .001f;
  cloth_solve(&range, nullptr, &params);
  if (position[1] < .002f || position[2] < .0025f-1e-8f) {
    std::fprintf(stderr, "Transmitted contact replaced direct correction\n");
    return 1;
  }
  contacts[14] = contacts[0];

  // A direct moving support remains a velocity constraint even if
  // the other corner already covers its positional correction.
  fabric.friction_0 = 0;
  contacts[0] = contacts[14];
  contacts[1].y = 1;
  contacts[24] = {};
  std::fill_n(position, 12, 0.f);
  std::fill_n(velocity, 12, 0.f);
  cloth_solve(&range, nullptr, &params);
  if (velocity[1] != 1) {
    std::fprintf(stderr, "Lost moving support velocity\n");
    return 1;
  }

  // A pinned witness on an otherwise mobile face must not promote
  // one millimetre of overlap to kilometres of normal correction.
  float almostParallel = std::nextafter(1.f, 0.f);
  if (supportedDepth_0(.001f, 0, almostParallel, 2.5f, 0, 1) != .001f) return 1;
  if (supportedDepth_0(.001f, 0, almostParallel, 2.5f, 1e-8f, almostParallel) > .001001f) return 1;
  if (supportedDepth_0(1, 0, .5f, 2, .5f, 0) != 1) return 1;

  // The strain limit restores position even when the velocity is
  // already closing. A touching layer must see only the free travel
  // and accumulated elastic impulse, including on transmitted hits.
  pass.dt_0 = 1.f / 65536;
  pass.frac_0 = 1.f / 1024;
  position[0] = .02f;
  velocity[0] = 3;
  correction[0] = -pass.dt_0;
  auto motion = contactTravel_0(0, &pass, &context);
  if (motion.x != 2 * pass.dt_0) return 1;
  weight[0] = 0;
  if (contactTravel_0(0, &pass, &context).x != position[0]) return 1;
  weight[0] = 1;
  pass.frac_0 = 1.f / 512;
  if (contactTravel_0(0, &pass, &context).x != position[0]) return 1;

  // A sliding mobile patch cannot drag the point into its floor,
  // even when the split velocity differs from geometric travel.
  std::fill_n(contacts, 60, Vector<float, 4>{});
  std::fill_n(position, 12, 0.f);
  std::fill_n(velocity, 12, 0.f);
  std::fill_n(correction, 16, 0.f);
  contacts[0] = {1, 0, 0, .001f};
  contacts[1] = {0, 0, -1, -1};
  contacts[56] = {0, 0, 1, 1};
  fabric.selfFriction_0 = 1;
  pass.frac_0 = 1.f / 1024;
  velocity[0] = -1;
  cloth_solve(&range, nullptr, &params);
  if (velocity[2] != 0) return 1;

  // Halfway between corners backed in opposite directions. Only one
  // yields, but there is no net support to supersede the query's floor.
  auto response = supportResponse_0({.5f, .5f, 0}, {1, 1, 1}, {-1, 1, 0});
  if (response.x != 0 || response.y != .5f) {
    std::fprintf(stderr, "Unexpected support %g or mobility %g\n", response.x, response.y);
    return 1;
  }

  // Sliding between parallel tilted planes. The last bit of the normal
  // projection must not erase a millimetre of tangential friction.
  Vector<float, 3> held{.6f, 0, .8f}, normal{-.6f, 0, -.8f};
  auto drag = meshFriction_0(1, normal, .001f, {-.012f, 0, .012f});
  auto result = supportedDrag_0(drag, held, normal, 0);
  if (!(std::abs(result.x + .0008f) < 1e-9f && std::abs(result.z - .0006f) < 1e-9f)) {
    std::fprintf(stderr, "Unexpected parallel drag %g %g\n", result.x, result.z);
    return 1;
  }

  // The two separation vectors can differ in length. Independently
  // normalizing them need not yield bitwise opposite directions.
  auto direction = [](float x, float z) {
    float length = std::sqrt(x*x + z*z);
    return Vector<float, 3>{x/length, 0, z/length};
  };
  for (int x = 1; x <= 64; ++x) {
    for (int scale = 1; scale <= 32; ++scale) {
      auto a = direction(x, 47);
      auto b = direction(-scale*x, -scale*47);
      auto sliding = meshFriction_0(1, b, .001f, {-.012f, 0, .012f});
      auto resolved = supportedDrag_0(sliding, a, b, 0);
      if (!(std::abs(resolved.x - sliding.x) < 1e-9f && std::abs(resolved.z - sliding.z) < 1e-9f)) {
        std::fprintf(stderr, "Lost parallel drag for slope %d/47, scale %d\n", x, scale);
        return 1;
      }
    }
  }

  // Tilting the contact along Y leaves its XZ tangent unchanged.
  // Evaluate runtime normals so contracted products run on the host.
  volatile float slope = .6f;
  Vector<float, 3> support{slope, 0, .8f}, tilted{-slope, 1e-8f, -.8f};
  auto slide = meshFriction_0(1, tilted, .001f, {-.012f, 0, .012f});
  auto along = supportedDrag_0(slide, support, tilted, 0);
  if (!(std::abs(along.x + .0008f) < 1e-9f && std::abs(along.y) < 1e-9f &&
        std::abs(along.z - .0006f) < 1e-9f)) {
    std::fprintf(stderr, "Redirected drag %g %g %g\n", along.x, along.y, along.z);
    return 1;
  }

  // A shallow wedge still has just one common tangent. Drag across it
  // would reverse the small horizontal part of the normal correction.
  auto wedge = supportedDrag_0({.001f, 0, 5e-10f}, {0, 0, 1}, {5e-7f, 0, -1}, 0);
  if (wedge.x != 0 || wedge.z != 0) {
    std::fprintf(stderr, "Unexpected wedge drag %g %g\n", wedge.x, wedge.z);
    return 1;
  }
}
