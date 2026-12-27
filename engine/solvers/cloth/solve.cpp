// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "solvers/deformable/solve.h"
#include "world/field_record.h"
#include "soft_body.h"
#include "hair.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <queue>
namespace {
using namespace physika;
using namespace core;
using namespace deformable;
void check(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("cloth input or capacity error at line " +
                             std::to_string(line));
}
#define CHECK(x) check(bool(x), __LINE__)
// Some standard libraries fail extraction when a value underflows, even
// though a decaying animation curve is valid input. Parse in double
// precision, keep gradual underflow and still refuse overflow.
class Numbers final : public std::num_get<char> {
  iter_type do_get(iter_type in, iter_type end, std::ios_base &format,
                   std::ios_base::iostate &state, double &value) const override {
    in = std::num_get<char>::do_get(in, end, format, state, value);
    // A malformed token yields zero. Only a parsed subnormal is nonzero here.
    if (value != 0 && std::abs(value) < std::numeric_limits<double>::min())
      state &= ~std::ios_base::failbit;
    return in;
  }
  iter_type do_get(iter_type in, iter_type end, std::ios_base &format,
                   std::ios_base::iostate &state, float &value) const override {
    double wide = 0;
    in = do_get(in, end, format, state, wide);
    value = float(wide);
    if (std::isfinite(wide) && !std::isfinite(value)) state |= std::ios_base::failbit;
    return in;
  }
};
Model readCloth(std::istream &in, bool &mapped, std::vector<float> &entrainment) {
  U n, m, frames, bodies;
  float fps;
  U fields = 0;
  float shell = 0;
  U sheets = 1;
  in >> n;
  // A zero introduces a batch with a material and vertex range per sheet.
  bool batch = n == 0;
  if (batch)
    in >> sheets;
  // Extended batch carries per-vertex constraints and prescribed surfaces.
  mapped = batch && sheets == 0;
  U seams = 0;
  if (mapped)
    in >> sheets;
  if (batch)
    in >> n;
  if (mapped)
    in >> seams >> fields;
  CHECK(in && seams <= 3ull * n && fields <= 4096 &&
        uint64_t(n) * fields <= UINT32_MAX / 4);
  in >> m >> frames >> bodies >> fps;
  CHECK(in && n >= 3 && n <= 1000000 && m && m <= 2000000 && frames &&
        bodies <= 4096 && fps >= 1 && fps <= 1000000 && sheets &&
        sheets <= n / 3);
  // Standalone takes use zero to request a sweep at every elastic step.
  U quality = 0;
  if (mapped) {
    in >> quality;
    CHECK(in && quality <= 512 && (!quality || !bodies));
  }
  // Blender stores vertices and playback relative to the rest object,
  // but its analytic field records are in world space.
  Vec3 fieldOrigin{};
  if (fields && (in >> std::ws).peek() == 'O') {
    in.get();
    for (auto &component : fieldOrigin)
      in >> component;
  }
  std::vector<Model::Crease> creases;
  std::vector<Fabric> fabrics(sheets);
  std::vector<Pressure> pressure(sheets);
  std::vector<double> sheetMass(sheets);
  entrainment.resize(sheets);
  std::vector<U> sheetSize(sheets);
  std::vector<U> owner;
  for (U i = 0; i < sheets; ++i) {
    U size = n;
    if (batch)
      in >> size;
    auto &a = fabrics[i];
    in >> a.density >> a.stretch >> a.bend >> a.friction >> a.shell;
    a.traction = a.fieldVelocity = 1;
    if (fields && (in >> std::ws).peek() == 'T') {
      in.get();
      in >> a.traction >> a.fieldVelocity;
      CHECK(in && a.traction > 0 && a.fieldVelocity > 0 &&
            std::isfinite(a.traction * a.fieldVelocity));
    }
    a.selfGap = 2 * a.shell;
    if (mapped)
      in >> a.selfGap >> a.selfFriction >> a.entrainment >> a.pressure >> a.acceleration[0]
         >> a.acceleration[1] >> a.acceleration[2] >> a.diffusion >> a.backfaceCull >> a.drag;
    if (mapped && (in >> std::ws).peek() == 'Y') {
      in.get();
      creases.resize(sheets);
      auto &law = creases[i];
      in >> law.yield >> law.hardening;
      CHECK(in && law.yield > 0 && law.hardening >= 0);
    }
    // Optional chamber row after the mapped material. Legacy standalone
    // pressure remains a prescribed normal traction in Pa.
    if (mapped && (in >> std::ws).peek() == 'P') {
      in.get();
      auto &load = pressure[i];
      in >> load.target >> load.scale >> load.density;
      CHECK(in && (load.target == -1 || load.target >= 0) && load.scale >= 0);
      // Blender scales the offset as well as the feedback. Without
      // feedback or hydrostatics, even an open sheet has a defined
      // normal traction. Reuse the prescribed-load path in Pa.
      if (std::abs(load.density) <= 1e-6f) load.density = 0;
      load.enabled = load.density != 0 ||
                     (load.scale != 0 && (load.target < 0 || load.target > 1e-6f));
      if (!load.enabled) a.pressure *= load.scale;
    }
    CHECK(a.selfGap >= 0 && a.selfFriction >= 0 && a.entrainment >= 0 && a.drag >= 0);
    CHECK(in && size >= 3 && size <= n - owner.size() && a.density > 0 &&
          a.stretch > 0 && a.bend > 0 && a.shell > 0 && a.friction >= 0);
    entrainment[i] = a.entrainment;
    sheetSize[i] = size;
    owner.insert(owner.end(), size, i);
    shell = std::max(shell, a.shell);
  }
  CHECK(owner.size() == n);
  std::vector<Vec3> x(n), v(n);
  std::vector<float> w(n), spacing(n, std::numeric_limits<float>::max());
  std::vector<Node> nodes(n);
  std::vector<float> scale(n, 1), stretch(n, 1), bend(n, 1);
  std::vector<U> pin(n), faces(3 * m), offset, incident;
  std::vector<std::vector<U>> adj(n);
  auto xyz = [&](Vec3 &a) { in >> a[0] >> a[1] >> a[2]; };
  for (U i = 0; i < n; i++) {
    xyz(x[i]);
    xyz(v[i]);
    in >> pin[i];
    if (mapped)
      in >> nodes[i].goal >> scale[i] >> stretch[i] >> bend[i];
    CHECK(in && scale[i] > 0 && stretch[i] > 0 && bend[i] > 0 &&
          nodes[i].goal >= 0);
  }
  // W follows all point rows and addresses the imported sheet only.
  if (mapped && (in >> std::ws).peek() == 'W') {
    in.get();
    for (U i = 0; i < sheetSize[0]; ++i) {
      auto &factor = nodes[i].pressureWeight;
      in >> factor;
      if (!in || !(factor >= 0 && factor <= 1))
        throw Error("cloth.pressure_weight", "Invalid pressure weight at vertex " +
                    std::to_string(i), "Provide one weight from zero to one per cloth vertex.");
    }
    // A further numeric token would silently shift face IDs and samples.
    if ((in >> std::ws).get() != 'F')
      throw Error("cloth.pressure_weight", "Incorrect pressure weight count.",
                  "End the pressure weights with F before writing the faces.");
  }
  // Q carries two consecutive collision triangles and a single
  // compliance for both shear directions. Only perimeter edges bend.
  std::vector<U> diagonal(m, n);
  std::vector<float> shears;
  for (U t = 0; t < m; t++) {
    U *f = &faces[3 * t];
    if (diagonal[t] == n) {
      if (quality && (in >> std::ws).peek() == 'Q') {
        CHECK(t + 1 < m);
        in.get();
        float shear;
        in >> f[0] >> f[1] >> f[2] >> f[5] >> shear;
        CHECK(in && shear > 0 && f[5] < n && f[5] != f[1] &&
              f[5] != f[0] && f[5] != f[2]);
        shears.push_back(shear);
        f[3] = f[0];
        f[4] = f[2];
        diagonal[t] = f[1];
        diagonal[t + 1] = f[5];
      } else {
        in >> f[0] >> f[1] >> f[2];
      }
    }
    CHECK(in && f[0] < n && f[1] < n && f[2] < n);
    CHECK(owner[f[0]] == owner[f[1]] && owner[f[0]] == owner[f[2]]);
    for (U k = 0; k < 3; ++k)
      adj[f[k]].push_back(t);
  }
  // Label components before rounding positions into the integration
  // frame. Open components are marked after assembling their edges.
  std::vector<U> roots, closed(n, UINT32_MAX), patch;
  for (U i = 0; i < n; ++i) {
    if (closed[i] != UINT32_MAX) continue;
    closed[i] = i;
    patch.assign(1, i);
    for (U j = 0; j < patch.size(); ++j) {
      U v = patch[j];
      nodes[v].patch = i;
      for (U t : adj[v])
        for (U k = 0; k < 3; ++k) {
          U u = faces[3 * t + k];
          if (closed[u] == UINT32_MAX) {
            closed[u] = i;
            patch.push_back(u);
          }
        }
    }
    roots.push_back(i);
  }
  Vec3 origin = localize(x, nodes, closed);
  struct Side {
    U opposite, left, right, row;
    float area;
  };
  std::map<std::pair<U, U>, Side> sides;
  Distances distances(n), hinges(n);
  std::vector<Edge> membrane;
  auto structural = [&](U i, U j) {
    return membrane[sides.at(std::minmax(i, j)).row].compliance;
  };
  auto add = [&](U a, U b, float compliance) {
    float l = length(sub(x[a], x[b]));
    CHECK(l > 0);
    // Ramp the metric with zero endpoint speed. Duration proportional
    // to sqrt(strain) keeps peak strain acceleration at 6 / s² for
    // the cubic ramp regardless of shrink strength or tessellation.
    spacing[a] = std::min(spacing[a], l);
    spacing[b] = std::min(spacing[b], l);
    float ratio = .5f * (scale[a] + scale[b]);
    membrane.push_back({a, b, l * ratio, compliance, l, std::sqrt(std::abs(1 - ratio))});
  };
  auto area = [&](U i, U j, U k) {
    auto a = sub(x[j], x[i]), b = sub(x[k], x[i]);
    return .5f * length({a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                          a[0]*b[1] - a[1]*b[0]});
  };
  float shear = 0, quadArea = 0;
  U quad = 0;
  for (U t = 0; t < m; t++) {
    U *f = &faces[3 * t];
    U fourth = n;
    if (diagonal[t] != n) {
      if (diagonal[t] == f[1]) {
        fourth = f[5];
        shear = shears[quad++];
      } else {
        fourth = diagonal[t - 1];
      }
    }
    auto &fabric = fabrics[owner[f[0]]];
    float faceArea = area(f[0], f[1], f[2]);
    if (diagonal[t] == f[1])
      quadArea = faceArea + area(f[0], f[2], fourth);
    float mass = fabric.density * faceArea / 3;
    if (!(mass > 0))
      throw Error("cloth.degenerate", "Zero mass on triangle " + std::to_string(t),
                  "Remove degenerate faces or increase the mesh scale and density.");
    sheetMass[owner[f[0]]] += 3.0 * mass;
    for (U k = 0; k < 3; k++) {
      U i = f[k], j = f[(k + 1) % 3], z = f[(k + 2) % 3];
      w[i] += mass;
      auto [it, fresh] = sides.try_emplace(std::minmax(i, j), Side{z, z, z, U(membrane.size()), 0});
      auto &side = it->second;
      if (side.opposite >= n)
        throw Error("cloth.nonmanifold", "More than two faces share edge " +
                    std::to_string(i) + "-" + std::to_string(j),
                    "Split non-manifold edges before baking.");
      if (z == diagonal[t]) {
        CHECK(k == 2 ? fresh : (!fresh && t > 0 && side.opposite == diagonal[t - 1]));
        // Equal diagonal strain costs equal energy per cell area.
        // Normalize to unit compliance multiplier on a square.
        U p = fresh ? i : side.opposite, q = fresh ? j : z;
        float d = length(sub(x[p], x[q]));
        add(p, q, shear * (d*d / (2*quadArea)));
        if (!fresh) side.opposite = n;
        continue;
      }
      // Allocate half the cell area to each yarn in a parallel pair.
      // On triangles the three directions share two strain components.
      // Equating spring and membrane energy gives compliance C L²/A.
      side.area += diagonal[t] == n ? faceArea * (2.f/3) : quadArea * .5f;
      U left = z, right = z;
      if (diagonal[t] != n) {
        (diagonal[t] == i ? right : left) = fourth;
        if (j < i) std::swap(left, right);
      }
      if (fresh) {
        add(i, j, fabric.stretch * 2 / (stretch[i] + stretch[j]));
        side.left = left;
        side.right = right;
        continue;
      }
      side.opposite = n;
      // On a quad sample both ends of the shared edge. A triangle
      // contributes the same opposite point to both samples.
      U count = left != right || side.left != side.right ? 2 : 1;
      auto axis = sub(x[j], x[i]);
      float width = length(axis);
      auto foot = [&](U vertex, float &t) {
        auto r = sub(x[vertex], x[i]);
        t = (r[0]*axis[0] + r[1]*axis[1] + r[2]*axis[2]) / (width*width);
        for (U k = 0; k < 3; ++k) r[k] -= t*axis[k];
        return length(r);
      };
      for (U arm = 0; arm < count; ++arm) {
        U u = arm ? side.right : side.left;
        U v = arm ? right : left;
        if (u == v) continue;
        float p, q;
        float h = foot(u, p), g = foot(v, q);
        if (!(h > 0 && g > 0)) continue;
        // A radian of rotation displaces the intersection of the
        // unfolded chord and hinge by h*g/(h+g) metres.
        float fraction = h/(h+g), projection = p + fraction*(q-p);
        Vec3 gap{};
        for (U k = 0; k < 3; ++k)
          gap[k] = (x[u][k]-x[i][k]) + fraction*(x[v][k]-x[u][k]) - projection*axis[k];
        float lever = fraction*g;
        // Average the two one-sided curvatures. Their effective
        // width is the harmonic mean 2hg/(h+g) = 2*lever. An
        // arithmetic mean lets a wide panel soften a narrow seam.
        float compliance = fabric.bend * lever*lever * (4*lever) / (width * (bend[u]+bend[v]));
        float ratio = .25f * (scale[u] + scale[v] + scale[i] + scale[j]);
        float initial = length(gap);
        if (!(compliance > 0 && std::isfinite(compliance * count)))
          throw Error("cloth.degenerate", "Invalid bending stencil.",
                      "Check face areas and material scale.");
        if (!creases.empty() && creases[owner[u]].yield &&
            (initial > 1e-4f * lever || ratio != 1))
          throw std::runtime_error("For plastic creases use flat cloth without shrink.");
        hinges.add({u, v, initial*ratio, compliance*count, initial, std::sqrt(std::abs(1-ratio)),
                    0, i, j, fraction, projection, .2f*lever},
                   pin[u] && pin[v] && pin[i] && pin[j]);
      }
    }
  }
  // A closed surface can carry hoop tension without anchors. Determine
  // its load paths and contact clock from connectivity, even at zero load.
  // An unmatched edge opens the entire component. Each closed shell
  // has its own root for containment, even on a shared collider mesh.
  std::vector<bool> open(n);
  for (auto &[pair, side] : sides) {
    if (side.opposite != n) open[closed[pair.first]] = true;
    if (side.area == 0) continue;
    auto &edge = membrane[side.row];
    // Once yarn crimp is taken up, a tensile projection must leave
    // at most the available slack. Shear diagonals and seams have no
    // yarn limit. Only structural edges own tributary area.
    // Equal energy per rest area at lock-up, calibrated to 5% at
    // 1.25 MN/m. Compliant materials can extend further.
    edge.limit = .05f * std::sqrt(edge.compliance / 8e-7f);
    edge.compliance *= edge.initial * edge.initial / side.area;
  }
  for (auto &root : closed)
    if (open[root]) root = UINT32_MAX;
  std::vector<Edge> stitches;
  Distances sewing(seams ? n : 0);
  for (U k = 0; k < seams; ++k) {
    U a, b;
    // Untagged pairs in saved takes end after b. The next number
    // belongs to another edge or the first motion sample.
    float maxForce = 0;
    if ((in >> std::ws).peek() == 'S') {
      in.get();
      in >> maxForce;
    }
    in >> a >> b;
    CHECK(in && maxForce >= 0 && a < n && b < n && a != b && owner[a] == owner[b]);
    // Close with zero endpoint speeds and peak relative acceleration g.
    float l = length(sub(x[a], x[b]));
    stitches.push_back({a, b, 0, fabrics[owner[a]].stretch, l, std::sqrt(6.f * l / 9.81f)});
    stitches.back().maxForce = maxForce;
    sewing.add(stitches.back(), quality && pin[a] && pin[b]);
    // A prescribed pair cannot pull either panel into contact.
    if (!pin[a] || !pin[b]) {
      ++nodes[a].partners;
      ++nodes[b].partners;
    }
  }
  bool shells = std::any_of(roots.begin(), roots.end(),
                            [&](U i) { return closed[i] != UINT32_MAX; });
  Distances perimeter(shells ? n : 0);
  for (auto e : membrane) {
    auto &phase = e.limit && closed[e.a] != UINT32_MAX ? perimeter : distances;
    phase.add(e, quality && pin[e.a] && pin[e.b]);
  }
  // Optional ordered list of rest-ray pairs and axial stiffnesses in N/m.
  if (mapped && (in >> std::ws).peek() == 'I') {
    in.get();
    U count;
    float pullDrag, pushDrag;
    in >> count >> pullDrag >> pushDrag;
    CHECK(in && count <= n && pullDrag >= 0 && pushDrag >= 0);
    std::pair<U, U> previous{};
    for (U k = 0; k < count; ++k) {
      U a, b;
      float tension, compression;
      in >> a >> b >> tension >> compression;
      CHECK(in && a < b && b < n && owner[a] == owner[b] &&
            tension >= 0 && compression >= 0 && previous < std::make_pair(a, b));
      previous = {a, b};
      float span = length(sub(x[a], x[b]));
      CHECK(span > 0);
      distances.internal(a, b, span, std::sqrt(scale[a] * scale[b]), tension,
                         compression, pullDrag, pushDrag, pin[a] && pin[b]);
    }
  }
  std::vector<bool> dynamicSheet(sheets);
  for (U i = 0; i < n; i++) {
    CHECK(w[i] > 0);
    if (!pin[i]) dynamicSheet[owner[i]] = true;
    // Blender specifies a mass per vertex, including hems and corners.
    if (quality) w[i] = sheetMass[owner[i]] / sheetSize[owner[i]];
    w[i] = pin[i] ? 0 : 1 / w[i];
    offset.push_back(incident.size());
    incident.insert(incident.end(), adj[i].begin(), adj[i].end());
  }
  offset.push_back(incident.size());
  // Visit structural neighbours in incident face order. Diffusion
  // counts both copies of interior edges and omits prescribed ends.
  // Tension needs the complete path, including its hard attachment.
  auto adjacent = [&](U i, auto visit) {
    for (U face : adj[i])
      for (U k = 0; k < 3; ++k) {
        U j = faces[3 * face + k];
        if (i == j) continue;
        if (diagonal[face] != n && diagonal[face] != i && diagonal[face] != j)
          continue;
        visit(j);
      }
  };
  for (U i = 0; i < n; ++i) {
    offset.push_back(incident.size());
    if (!w[i]) continue;
    adjacent(i, [&](U j) {
      if (!w[j]) return;
      auto e = sub(x[i], x[j]);
      nodes[i].h2 = std::min(nodes[i].h2, e[0]*e[0] + e[1]*e[1] + e[2]*e[2]);
      incident.push_back(j);
    });
  }
  offset.push_back(incident.size());
  // Append counted partner lists after the face and diffusion ranges.
  // A vertex may be sewn to more than one other vertex at a junction.
  for (auto &node : nodes) {
    if (!node.partners) continue;
    U count = node.partners;
    node.partners = incident.size();
    incident.resize(incident.size() + 1 + count);
  }
  for (const auto &e : stitches) {
    if (pin[e.a] && pin[e.b]) continue;
    U i = nodes[e.a].partners, j = nodes[e.b].partners;
    ++incident[i];
    ++incident[j];
    incident[i + incident[i]] = e.b;
    incident[j + incident[j]] = e.a;
  }
  // Long-range attachments transmit tension directly to hard pins.
  // Find the shortest material path over structural edges, excluding
  // quad diagonals and seams. Springs along a path act in series.
  // A unilateral bound must allow both ends of a changing rest
  // metric, including a prescribed expansion (negative shrink).
  auto spanOf = [&](U i, U j) {
    return length(sub(x[i], x[j])) * std::max(1.f, .5f * (scale[i] + scale[j]));
  };
  using Path = std::pair<float, U>;
  std::priority_queue<Path, std::vector<Path>, std::greater<Path>> paths;
  std::vector<U> parent(n, n), settled;
  for (U i = 0; i < n; ++i) {
    if (pin[i] && dynamicSheet[owner[i]]) {
      nodes[i].anchor = float(i);
      nodes[i].span = 0;
      paths.emplace(0, i);
    }
  }
  while (!paths.empty()) {
    auto [distance, i] = paths.top();
    paths.pop();
    if (distance != nodes[i].span) continue;
    settled.push_back(i);
    adjacent(i, [&](U j) {
      if (pin[j]) return;
      float span = distance + spanOf(i, j);
      if (span >= nodes[j].span) return;
      parent[j] = i;
      nodes[j].span = span;
      nodes[j].anchor = nodes[i].anchor;
      nodes[j].compliance = nodes[i].compliance + structural(i, j);
      paths.emplace(span, j);
    });
  }
  // A stitched path is bounded from both ends. Seed the shortest
  // complete pin-to-pin paths, then propagate them once toward their
  // roots. Each ancestor sees the same ordering of complete lengths.
  std::vector<U> stitchOrder(stitches.empty() ? 0 : n, seams);
  for (U k = 0; k < seams; ++k) {
    // A hard pin-to-pin projection would bypass a finite spring force.
    const auto &e = stitches[k];
    if (e.maxForce > 0) continue;
    U a = e.a, b = e.b;
    if (nodes[a].anchor < 0 || nodes[b].anchor < 0 ||
        nodes[a].anchor == nodes[b].anchor)
      continue;
    float span = nodes[a].span + nodes[b].span;
    for (U side = 0; side < 2; ++side) {
      auto &node = nodes[a];
      if (span < node.farSpan) {
        stitchOrder[a] = k;
        node.farPin = nodes[b].anchor;
        node.farSpan = span;
        node.closure = e.initial;
      }
      std::swap(a, b);
    }
  }
  for (auto it = settled.rbegin(); it != settled.rend(); ++it) {
    auto &node = nodes[*it];
    if (node.farPin < 0 || pin[*it]) continue;
    auto &next = nodes[parent[*it]];
    // Preserve authored order when two branches have equal length.
    if (node.farSpan < next.farSpan ||
        (node.farSpan == next.farSpan && stitchOrder[*it] < stitchOrder[parent[*it]])) {
      stitchOrder[parent[*it]] = stitchOrder[*it];
      next.farPin = node.farPin;
      next.farSpan = node.farSpan;
      next.closure = node.closure;
    }
    node.farSpan -= node.span;
  }
  // Share tension between the two arms of an obtuse bend on
  // attached material. Closed shells can also carry tension.
  // On those, span only straight rest yarns (allowing relative
  // roundoff in the two lengths). A fold is free to shorten.
  Distances yarns(n);
  for (U i = 0; i < n; ++i) {
    if ((nodes[i].anchor < 0 && closed[i] == UINT32_MAX) || pin[i]) continue;
    std::vector<U> neighbors;
    adjacent(i, [&](U u) {
      if (std::find(neighbors.begin(), neighbors.end(), u) == neighbors.end())
        neighbors.push_back(u);
    });
    for (U a : neighbors)
      for (U b : neighbors) {
        if (a >= b) continue;
        float u = length(sub(x[i], x[a])), v = length(sub(x[i], x[b]));
        float chord = length(sub(x[a], x[b]));
        if (chord <= std::hypot(u, v)) continue;
        if (nodes[i].anchor < 0 && chord < .99999f*(u+v)) continue;
        float c = structural(i, a) + structural(i, b);
        float span = spanOf(i, a) + spanOf(i, b);
        yarns.add({a, b, span, c, span, 0, 1}, pin[a] && pin[b]);
      }
  }
  auto schedule = std::move(yarns).pack();
  // First-fit colouring may fill an earlier hole. Pack the phases
  // separately so shear and bending precede perimeter corrections
  // and structural rows cannot reopen the seam in the same step.
  for (auto *phase : {&hinges, &distances, &perimeter, &sewing}) {
    auto local = std::move(*phase).pack();
    schedule.edges.insert(schedule.edges.end(), local.edges.begin(), local.edges.end());
    schedule.counts.insert(schedule.counts.end(), local.counts.begin(), local.counts.end());
  }
  // With one XPBD sweep, control the stiffness-to-inertia ratio dt²/(m α).
  // Use the least step count that keeps it at most 100 on a typical patch
  // of each fabric. Below contact resolution use the two-shell footprint.
  float minShell = shell;
  double demand = std::ceil(720 / fps);
  std::vector<double> acoustic(sheets);
  for (U i = 0; i < sheets; ++i) {
    if (!dynamicSheet[i]) continue;
    const auto &a = fabrics[i];
    minShell = std::min(minShell, a.shell);
    double patch = std::max(sheetMass[i] / sheetSize[i],
                            4. * a.shell * a.shell * a.density);
    double required = 1 / (fps * std::sqrt(100. * patch * a.stretch));
    // Pressure is an explicit follower force. Its direction and area
    // depend on the membrane metric, so retain the coupled clock.
    if (a.pressure != 0 || pressure[i].enabled)
      demand = std::max(demand, required);
    acoustic[i] = required;
  }

  for (U k = 0; k < 3; ++k)
    fieldOrigin[k] += origin[k];
  Model model{{std::move(x), std::move(v), std::move(w), std::move(spacing),
               std::move(pin), std::move(owner), std::move(nodes)},
              {std::move(faces), std::move(offset), std::move(incident),
               std::move(fabrics), std::move(dynamicSheet), std::move(closed), {}},
              std::move(schedule), frames, bodies, fields, quality,
              0, fps, shell, minShell, {}, {}, 0, origin, fieldOrigin};
  model.creases = std::move(creases);
  // The implicit XPBD row leaves 1/(1 + dt² J M^-1 J^T / C)
  // of a predicted length error. Beyond the acoustic resolution of
  // the clock it approaches an inextensible projection. Try the finest
  // schedule there, but only accept it after checking the actual yarn
  // strains after contact at every material step. Pressure, motion and
  // other explicit rates still have to pass admission independently.
  double elastic = demand;
  buildChambers(model, pressure, diagonal, elastic);
  model.baseSteps = admitSteps(elastic, model.maxSteps);
  model.contactSteps = admitSteps(demand, model.maxSteps);
  for (U i = 0; i < sheets; ++i) {
    if (acoustic[i] > model.maxSteps) {
      model.surface.materials[i].unresolvedSteps = float(std::ceil(acoustic[i]));
      model.contactSteps = model.maxSteps;
    } else {
      model.contactSteps = std::max(model.contactSteps, admitSteps(acoustic[i], model.maxSteps));
    }
  }
  model.baseSteps = std::max(model.baseSteps, model.contactSteps);
  // Keep all component roots until every owner has been assembled.
  model.surface.patches = std::move(roots);
  return model;
}

// Each declaration supplies one existing rest stream. Motion, fields,
// colliders and links follow once in global point order.
Model readMixed(std::istream &in) {
  std::string version;
  U count = 0;
  Model m{};
  // Different declarations share no distance endpoints. Join matching
  // phases across parts without crossing any part's hinge boundary.
  Distances::Schedule phases[3];
  in >> version >> count >> m.bodies >> m.fields;
  CHECK(in && version == "M1" && count && count <= 4096 && m.bodies <= 4096 && m.fields <= 4096);
  auto &p = m.points;
  auto &s = m.surface;
  auto &h = m.strands;
  std::vector<U> neighbors, starts, suffix;
  auto append = [](auto &to, const auto &from) { to.insert(to.end(), from.begin(), from.end()); };
  for (U owner = 0; owner < count; ++owner) {
    bool mapped = true;
    std::vector<float> wind;
    // An explicit mixed surface coefficient overrides the H4 material.
    float friction = 0;
    bool surfaceFriction = (in >> std::ws).peek() == 'F';
    if (surfaceFriction) {
      in.get();
      in >> friction;
      CHECK(in && std::isfinite(friction) && friction >= 0);
    }
    auto kind = (in >> std::ws).peek();
    Model part = kind == 'H' ? readHair(in, true) :
                 kind == 'B' ? readSoftBody(in) : readCloth(in, mapped, wind);
    for (const auto &chamber : part.chambers)
      if (chamber.density != 0)
        throw Error("cloth.mixed_density", "Mixed bakes do not support inflatable fluid density.",
                    "Set Fluid Density to zero or bake the inflatable separately.");
    auto &q = part.points;
    auto &t = part.surface;
    U base = p.nodes.size(), n = q.nodes.size(), face = s.triangles.size()/3;
    CHECK(in && mapped && t.materials.size() == 1 && !part.bodies && !part.fields &&
          !part.plastic && n <= 1000000-base && t.triangles.size()/3 <= 2000000-face);
    if (!owner) {
      m.frames = part.frames;
      m.fps = part.fps;
      m.minShell = part.minShell;
    }
    CHECK(part.frames == m.frames && part.fps == m.fps);
    m.minShell = std::min(m.minShell, part.minShell);
    m.shell = std::max(m.shell, part.shell);
    m.baseSteps = std::max(m.baseSteps, part.baseSteps);
    m.maxSteps = std::min(m.maxSteps, part.maxSteps);
    if (surfaceFriction && (kind == 'H' || kind == 'B')) t.materials.front().friction = friction;
    append(s.materials, t.materials);
    append(s.dynamic, t.dynamic);
    if (!part.creases.empty()) {
      if (m.creases.empty()) m.creases.resize(count);
      m.creases[owner] = part.creases.front();
    }
    append(p.inverseMass, q.inverseMass);
    append(p.velocity, q.velocity);
    append(p.pin, q.pin);
    append(p.spacing, q.spacing);
    p.owner.insert(p.owner.end(), n, owner);
    for (U v : t.triangles) s.triangles.push_back(base+v);
    for (U v : t.closed) s.closed.push_back(v == UINT32_MAX ? v : base+v);
    for (U v : t.patches) s.patches.push_back(base+v);
    for (U i = 0; i < n; ++i) {
      s.offsets.push_back(s.incident.size());
      for (U j = t.offsets[i]; j < t.offsets[i+1]; ++j) s.incident.push_back(face+t.incident[j]);
      starts.push_back(neighbors.size());
      for (U j = t.offsets[n+1+i]; j < t.offsets[n+2+i]; ++j) neighbors.push_back(base+t.incident[j]);
      auto a = q.nodes[i];
      p.position.push_back(a.rest);
      if (a.anchor >= 0) a.anchor += base;
      if (a.farPin >= 0) a.farPin += base;
      a.patch += base;
      if (a.partners) {
        U j = a.partners, size = t.incident[j];
        a.partners = suffix.size()+1;
        suffix.push_back(size);
        for (U k = 1; k <= size; ++k) suffix.push_back(base+t.incident[j+k]);
      }
      if (a.chamber) {
        // Standalone pressure uses uniform loads, with point triples
        // for the gradient and no hydrostatic face-moment table.
        a.chamber += m.chambers.size();
        U start = suffix.size();
        for (U j = a.first; j < a.end; ++j) suffix.push_back(base+t.incident[j]);
        a.first = start;
        a.end = suffix.size();
      }
      p.nodes.push_back(a);
    }
    append(m.chamberRates, part.chamberRates);
    for (auto row : part.chambers) {
      row.root += base;
      row.first += m.blocks.size();
      m.chambers.push_back(row);
    }
    for (auto b : part.blocks) {
      b.root += base;
      U start = suffix.size();
      for (U j = 0; j < b.size; ++j) suffix.push_back(base+t.incident[b.points+j]);
      b.points = start;
      b.faces = 0;
      m.blocks.push_back(b);
    }
    U phase = 0, cursor = 0;
    for (U size : part.distances.counts) {
      if (!size) continue;
      if (part.distances.edges[cursor].c != UINT32_MAX) phase = 1;
      else if (phase == 1) phase = 2;
      phases[phase].counts.push_back(size);
      for (U j = 0; j < size; ++j) {
        auto e = part.distances.edges[cursor++];
        e.a += base;
        e.b += base;
        if (e.c != UINT32_MAX) { e.c += base; e.d += base; }
        phases[phase].edges.push_back(e);
      }
    }

    for (auto tet : part.tets) {
      for (auto &v : tet.vertices) v += base;
      m.tets.push_back(tet);
    }
    auto &r = part.strands;
    if (!r.points.empty()) {
      if (h.offsets.empty()) h.offsets.push_back(0);
      for (size_t j = 1; j < r.offsets.size(); ++j) h.offsets.push_back(h.points.size()+r.offsets[j]);
      for (U v : r.points) h.points.push_back(base+v);
      append(h.radii, r.radii);
      append(h.directors, r.directors);
      append(h.preload, r.preload);
      append(h.segments, r.segments);
      append(h.joints, r.joints);
    }
  }
  admitSteps(m.baseSteps, m.maxSteps);
  CHECK(p.nodes.size()*m.fields <= UINT32_MAX/4);
  for (auto &phase : phases) {
    append(m.distances.edges, phase.edges);
    append(m.distances.counts, phase.counts);
  }
  m.quality = m.contactSteps = m.baseSteps;
  m.origin = m.fieldOrigin = localize(p.position, p.nodes, p.owner);
  s.offsets.push_back(s.incident.size());
  for (U j : starts) s.offsets.push_back(s.incident.size()+j);
  append(s.incident, neighbors);
  U end = s.incident.size();
  s.offsets.push_back(end);
  for (auto &node : p.nodes) {
    if (node.partners) node.partners += end-1;
    if (node.chamber) { node.first += end; node.end += end; }
  }
  for (auto &b : m.blocks) b.points += end;
  append(s.incident, suffix);
  return m;
}

std::string bake(std::istream &in, const std::filesystem::path &raw,
          Hash key, U target, U threads,
          std::filesystem::path folder, gpu::Session *session, int64_t &published, physika::cloth::Progress progress) {
  std::vector<float> entrainment;
  bool mapped = true;
  const bool growing = (in >> std::ws).peek() == 'T';
  float density = 0;
  if (growing) {
    in.get();
    in >> density;
    CHECK(folder.empty() && target == UINT32_MAX && !std::filesystem::is_directory(raw));
  }
  auto kind = (in >> std::ws).peek();
  Model model = kind == 'M' ? readMixed(in) : kind == 'H' ? readHair(in) : kind == 'B' ? readSoftBody(in) : readCloth(in, mapped, entrainment);
  if (kind != 'M' && model.quality) {
    model.modifierSheet = 0;
    // Fixed-topology cloth has no authored Max Step. Keep the explicit
    // budgets on Soft Body, hair, mixed and changing-topology streams.
    if (!growing && kind != 'B' && kind != 'H') model.maxSteps = Model::motionSteps;
  }
  // Component containment is a relation between owners. Select the
  // query roots only after remapping, before any clock adjustments.
  auto &surface = model.surface;
  auto &patches = surface.patches;
  auto mobile = [&](U i) { return model.isCloth(model.points.owner[i]); };
  if (std::any_of(patches.begin(), patches.end(), [&](U i) {
        return surface.closed[i] != UINT32_MAX && !mobile(i);
      })) {
    patches.erase(std::remove_if(patches.begin(), patches.end(),
                                 [&](U i) { return !mobile(i); }), patches.end());
  } else {
    patches.clear();
  }
  const U n = model.points.position.size(), bodies = model.bodies, fields = model.fields;
  const U sheets = model.surface.materials.size();
  auto xyz = [&](Vec3 &a) { in >> a[0] >> a[1] >> a[2]; };
  if (in.good() && (in >> std::ws).peek() == 'X') {
    CHECK(!growing);
    in.get();
    model.pose.resize(n);
    for (U i = 0; i < n; ++i) {
      xyz(model.pose[i]);
      xyz(model.points.velocity[i]);
      CHECK(in);
    }
  }
  if ((in >> std::ws).peek() == 'R') {
    // A propagating crack replaces surface edges after each split.
    // The free-body contact table is built for fixed topology.
    if (growing)
      throw Error("cloth.fracture", "Free rigid contact requires fixed surface topology.",
                  "Use static colliders with propagating cracks.");
    in.get();
    U count = 0;
    in >> count;
    CHECK(in && count && count <= 4096);
    xyz(model.gravity);
    U assets, joints;
    in >> assets >> joints;
    CHECK(in && assets && assets <= 65536 && joints <= 65536);
    std::vector<Hash> hashes;
    for (U i = 0; i < assets; ++i) {
      std::string hexData;
      in >> hexData;
      CHECK(in && hexData.size() % 2 == 0);
      Bytes data(hexData.size()/2);
      auto digit = [](char c) {
        if ('0' <= c && c <= '9') return c-'0';
        CHECK('a' <= c && c <= 'f');
        return c-'a'+10;
      };
      for (size_t j = 0; j < data.size(); ++j)
        data[j] = std::byte(16*digit(hexData[2*j])+digit(hexData[2*j+1]));
      hashes.push_back(model.rigidShapes.insert(std::move(data)));
    }
    auto pose = [&](auto &p, auto &q) {
      for (auto &v : p) in >> v;
      float norm = 0;
      for (auto &v : q) { in >> v; norm += v*v; }
      CHECK(in && std::abs(norm-1) < 1e-4f);
    };
    model.freeBodies.resize(count);
    for (auto &body : model.freeBodies) {
      U shape;
      in >> shape >> body.active >> body.margin >> body.mass >> body.linearDrag >> body.angularDrag;
      // Material is optional in the original attachment stream.
      if ((in >> std::ws).peek() == 'M') {
        in.get();
        in >> body.friction >> body.restitution;
        CHECK(in && body.friction >= 0 && body.restitution >= 0 && body.restitution <= 1);
      }
      CHECK(in && shape < assets && body.margin >= 0 && body.margin <= coordinate_limit && body.mass > 0 &&
            body.linearDrag >= 0 && body.linearDrag <= 1 && body.angularDrag >= 0 && body.angularDrag <= 1);
      body.shape = hashes[shape];
      pose(body.position, body.rotation);
      xyz(body.velocity);
      xyz(body.spin);
      CHECK(in);
    }
    model.joints.resize(joints);
    for (auto &joint : model.joints) {
      in >> joint.type >> joint.a >> joint.b;
      CHECK(in && joint.a < count && joint.b < count && joint.a != joint.b &&
            (model.freeBodies[joint.a].active || model.freeBodies[joint.b].active));
      CHECK(joint.type == "HINGE" || joint.type == "FIXED" || joint.type == "SLIDER" ||
            joint.type == "PISTON" || joint.type == "POINT");
      joint.enabled = joint.nocoll = 1;
      joint.local_frames = true;
      pose(joint.xf.p, joint.xf.q);
      pose(joint.frame_b.p, joint.frame_b.q);
    }
    model.quality = model.baseSteps;
  }
  std::vector<bool> live;
  auto drive = [&](Drive &d, const deformable::Link &r) {
    in >> d.strength >> d.rest >> d.force >> d.strain;
    xyz(d.target);
    CHECK(in && d.strength >= 0 && d.rest >= 0 && d.force >= 0 && d.strain >= 0);
    CHECK(!d.strain || d.rest > 0 || r.gauge > 0);
    CHECK(r.kind != LinkKind::volume || d.rest > 1e-6f);
    CHECK((r.kind != LinkKind::attach && r.kind != LinkKind::weld) || d.rest == 0);
    if (r.kind < LinkKind::volume && d.strength > 0)
      CHECK(r.compliance || model.points.inverseMass[r.a] ||
            live[&r-model.links.data()] ||
            (r.b != UINT32_MAX && model.points.inverseMass[r.b]));
    d.target = sub(d.target, model.origin);
  };
  if (in.good() && (in >> std::ws).peek() == 'L') {
    in.get();
    U count;
    in >> count;
    CHECK(in && count && count <= 1000000);
    model.links.resize(count);
    live.resize(count);
    for (auto &r : model.links) {
      U kind;
      in >> r.a >> r.b >> kind >> r.release >> r.compliance >> r.gauge;
      CHECK(in && kind <= U(LinkKind::shape) && r.compliance >= 0 && r.gauge >= 0);
      r.kind = LinkKind(kind);
      if (r.kind == LinkKind::shape) {
        CHECK(r.a < n && r.b == UINT32_MAX);
        if (!model.tets.empty())
          throw std::runtime_error("Remove animated rest shapes from volumetric bodies.");
        if (!model.creases.empty() && model.creases[model.points.owner[r.a]].yield)
          throw std::runtime_error("Remove animated rest shape from plastic cloth.");
      } else if (r.kind == LinkKind::volume) {
        CHECK(r.a < n && model.points.nodes[r.a].chamber);
        U sheet = model.points.owner[r.a];
        CHECK(std::count_if(model.chambers.begin(), model.chambers.end(), [&](auto &c) {
          return model.points.owner[c.root] == sheet;
        }) == 1);
        r.a = model.points.nodes[r.a].chamber - 1;
      } else {
        CHECK(r.a < n && (r.b == UINT32_MAX || (r.b < n && r.a != r.b)));
      }
      if ((in >> std::ws).peek() == 'R') {
        in.get();
        RigidLink anchor{U(&r-model.links.data())};
        in >> anchor.body;
        xyz(anchor.local);
        CHECK(in && r.kind < LinkKind::volume && r.b == UINT32_MAX && anchor.body < model.freeBodies.size());
        CHECK(model.freeBodies[anchor.body].active && model.freeBodies[anchor.body].linearDrag < 1);
        if ((in >> std::ws).peek() == 'S') {
          in.get();
          xyz(anchor.rayEnd);
          CHECK(in);
          anchor.surface = true;
        }
        live[anchor.row] = true;
        model.anchors.push_back(anchor);
      }
      drive(r.end, r);
      r.start = r.end;
    }
  }
  Source source;
  source.progress = progress;
  if (progress) progress(UINT32_MAX);
  source.growing = growing;
  source.density = density;
  if (growing) {
    CHECK(in && source.density > 0);
    CHECK(sheets == 1 && !fields && !model.plastic && model.creases.empty() &&
          model.chambers.empty() && model.tets.empty() &&
          model.strands.directors.empty() && !model.surface.materials[0].ballCount &&
          !model.surface.materials[0].aero &&
          (kind == 'B' || (!model.quality && mapped)));
    for (auto &link : model.links) CHECK(link.kind == LinkKind::weld && !link.release);
  }
  auto rotation = [&](Quat &q) {
    for (auto &x : q)
      in >> x;
  };
  source.collider = [&](Vec3 &position, Quat &orientation) {
    std::string kind;
    in >> kind;
    const bool open = kind == "SHELL";
    if (open)
      kind = "MESH";
    CHECK(kind == "BOX" || kind == "SPHERE" || kind == "MESH");
    U words = kind == "BOX" ? 3 : 1;
    if (kind == "MESH") {
      U tris;
      in >> tris;
      CHECK(in && tris && tris <= 1000000);
      words = 9 * tris;
    }
    Shape s{kind, 2, std::vector<float>(words)};
    for (auto &a : s.data) {
      in >> a;
      CHECK(in && (kind == "MESH" || a > 0));
    }
    xyz(position);
    rotation(orientation);
    CHECK(in);
    return Collider{std::move(s), open};
  };
  source.cursor = [&](Checkpoint &io) {
    int64_t cursor = in.eof() ? -1 : int64_t(in.tellg());
    io(cursor);
    if (io.reading()) {
      in.clear();
      if (cursor == -1)
        in.seekg(0, std::ios::end);
      else
        in.seekg(cursor);
      CHECK(in);
    }
  };
  source.sample = [&](Motion &motion) {
    for (U i = 0; i < sheets; ++i) {
      auto &a = model.surface.materials[i];
      xyz(a.wind);
      // Blender has separate isotropic air damping. Only an incident
      // wind field adds relative pressure, including when keyed on/off.
      // Scripted sheets carry their own entrainment coefficient.
      if (model.quality && !entrainment.empty())
        a.entrainment = length(a.wind) > 0 ? entrainment[i] : 0.f;
      if (mapped)
        xyz(a.acceleration);
    }
    if (fields) {
      auto &batchFields = motion.fields;
      for (U i = 0; i < fields; ++i) {
        Field field{};
        in >> field.type >> field.shape >> field.falloff >> field.side
           >> field.inverse_square >> field.global >> field.seed;
        for (auto &x : field.origin) in >> x;
        for (auto &x : field.axis) in >> x;
        for (auto r : {&field.distance, &field.radial})
          in >> r->minimum >> r->maximum >> r->power;
        in >> field.fps >> field.weight >> field.strength >> field.damping
           >> field.flow >> field.size >> field.noise;
        CHECK(in && field.fps >= 1 && !field.host_sampled() &&
              field.type != "GRID" && !field.stride() && field.inverse_square >= 0 &&
              field.inverse_square <= 1 && field.global >= 0 && field.global <= 1);
        if (field.type == "TURBULENCE")
          for (auto &entry : field.permutation) {
            U value;
            in >> value;
            CHECK(in && value <= 255);
            entry = static_cast<unsigned char>(value);
          }
        world::append_field(batchFields, field, 0, 0);
      }
    }
    auto &directors = model.strands.directors;
    std::vector<Vec3> samples;
    U cursor = 0;
    if (kind == 'H') {
      CHECK(in.get() == '\n');
      U pins = model.strands.targets;
      samples = hairColumn<Vec3>(in, pins + directors.size());
    }
    for (U i = 0; i < n; ++i)
      if (model.points.pin[i] || model.points.nodes[i].targeted()) {
        if (kind != 'H') xyz(motion.targets[i]);
        else {
          motion.targets[i] = samples.at(cursor++);
          CHECK(std::isfinite(length(motion.targets[i])));
        }
      }
    for (auto &d : directors) {
      Vec3 previous = d;
      if (kind == 'H') d = samples.at(cursor++);
      else xyz(d);
      if (length(sub(d, previous)) > 1.99999f)
        throw Error("hair.roll", "Ambiguous half-turn between root samples.",
                    "Add an intermediate animation sample or raise the frame rate.");
      CHECK(in && std::abs(length(d)-1) < 1e-3f);
    }
    for (U i = 0; i < bodies; ++i) {
      xyz(motion.positions[i]);
      rotation(motion.rotations[i]);
    }
    for (U i = 0; i < model.links.size(); ++i)
      drive(motion.links[i], model.links[i]);
    CHECK(in);
  };
  return deformable::solve(model, source, raw, key, target, threads, folder, session, published);
}
} // namespace

std::string physika::cloth::solve(std::istream &file, const Path &raw, const Path &folder,
                           uint32_t target, uint32_t threads, gpu::Session *session, Progress progress) {
  CHECK(file);
  file.imbue(std::locale(file.getloc(), new Numbers));

  // The world adds device, driver and adapter identity for GPU modules.
  std::string identity = std::string(PHYSIKA_BUILD) + "/";
  std::vector<char> chunk(1 << 20);
  while (file.read(chunk.data(), chunk.size()) || file.gcount()) {
    identity += hex(hash({chunk.data(), size_t(file.gcount())}));
    if (progress) progress(UINT32_MAX);
  }
  CHECK(file.eof());
  auto key = hash({identity.data(), identity.size()});
  gpu::BusyRetry retries;
  gpu::Session recovery;
  int64_t published = -1;
  for (;;) {
    file.clear();
    file.seekg(0);
    try {
      return bake(file, raw, key, target, threads, folder, session, published, progress);
    } catch (const core::Error &e) {
      // Interactive crack edits cannot be replayed from the scene alone.
      file.clear();
      file.seekg(0);
      if ((file >> std::ws).peek() == 'T' || !retries.wait(e.code)) throw;
      if (!session) session = &recovery;
      session->discard();
    }
  }
}
