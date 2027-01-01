// SPDX-License-Identifier: MIT OR Apache-2.0
// Spray deposition on Blender's live receiver tessellation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using Point = std::array<double, 3>;
Point point(const double *p) { return {p[0], p[1], p[2]}; }
Point operator-(Point a, Point b) {
  return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}
double dot(Point a, Point b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
Point cross(Point a, Point b) {
  return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
double squared(Point a) { return dot(a, a); }

struct Drop {
  Point p;
  double radius, scale;
};

struct Box {
  Point lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
  void add(Point p, double r = 0) {
    for (int k=0; k<3; ++k) {
      lo[k] = std::min(lo[k], p[k]-r);
      hi[k] = std::max(hi[k], p[k]+r);
    }
  }
  bool overlaps(const Box &b) const {
    for (int k=0; k<3; ++k)
      if (lo[k] > b.hi[k] || hi[k] < b.lo[k]) return false;
    return true;
  }
};

// Bound the spheres themselves so small drops cannot mask larger ones.
// Subtrees occupy consecutive entries. A rejected box skips its descendants.
struct Node {
  Box box;
  size_t begin, end, next;
};
void build(std::vector<Node> &tree, std::vector<Drop> &drops, size_t begin, size_t end) {
  Box box;
  for (size_t i=begin; i<end; ++i) box.add(drops[i].p, drops[i].radius);
  size_t index = tree.size();
  tree.push_back({box, begin, end, 0});
  if (end-begin > 4) {
    Point span = box.hi - box.lo;
    int axis = int(std::max_element(span.begin(), span.end()) - span.begin());
    size_t mid = begin + (end-begin)/2;
    std::nth_element(drops.begin()+begin, drops.begin()+mid, drops.begin()+end,
                     [axis](const Drop &a, const Drop &b) { return a.p[axis] < b.p[axis]; });
    tree[index].end = begin;
    build(tree, drops, begin, mid);
    build(tree, drops, mid, end);
  }
  tree[index].next = tree.size();
}

struct Triangle {
  Point p[3], n;
  double length;
  Box box;

  int32_t v[3];
  bool boundary[3];

  Triangle(const double *xyz, const int32_t *corners, const int32_t *loops,
           int32_t first, int32_t last) {
    for (int k=0; k<3; ++k) {
      v[k] = corners[loops[k]];
      p[k] = point(xyz + 3LL*v[k]);
      box.add(p[k]);
      boundary[k] = (loops[k]+1 == last ? first : loops[k]+1) == loops[(k+1)%3];
    }
    n = cross(p[1]-p[0], p[2]-p[0]);
    length = std::sqrt(squared(n));
  }

  double height(Point centre) const {
    return dot(centre-p[0], n)/length;
  }

  bool faces(Point centre) const {
    return length > 0 && height(centre) >= -1.e-6;
  }

  bool wetCorners(const Drop &drop, double r2, float *film) const {
    double d2[3];
    int covered = 0;
    for (int k=0; k<3; ++k) {
      d2[k] = squared(drop.p-p[k]);
      if (d2[k] <= r2) {
        film[v[k]] = std::max(film[v[k]], float(1-d2[k]*drop.scale));
        ++covered;
      }
    }
    if (!covered || covered == 3) return covered != 0;

    // Give the outer endpoint the fraction of the edge inside the sphere.
    // Only use actual polygon edges, limiting the fringe to one cell.
    for (int k=0; k<3; ++k) {
      int a = k, b = (k+1)%3;
      if (!boundary[k] || (d2[a] <= r2) == (d2[b] <= r2)) continue;
      if (d2[a] > r2) std::swap(a, b);
      Point edge = p[b]-p[a];
      double e2 = squared(edge), projection = dot(drop.p-p[a], edge);
      double share = (projection + std::sqrt(projection*projection + e2*(r2-d2[a]))) / e2;
      film[v[b]] = std::max(film[v[b]], float(share*(1-r2*drop.scale)));
    }
    return true;
  }

  // If no corner is immersed, the sphere can still touch an edge or
  // the interior. Project onto the plane only inside all three edges.
  double distance2(Point centre, double height) const {
    double best = INFINITY;
    bool inside = true;
    for (int i=0; i<3; ++i) {
      Point e = p[(i+1)%3]-p[i], d = centre-p[i];
      if (dot(cross(e, d), n) < 0) inside = false;
      double t = std::clamp(dot(d, e)/squared(e), 0., 1.);
      for (int k=0; k<3; ++k) d[k] -= t*e[k];
      best = std::min(best, squared(d));
    }
    return inside ? height*height : best;
  }
};
} // namespace

API bool physika_liquid_wet_spray(const double *xyz, const int32_t *triangles,
    size_t triangleCount, const int32_t *faces, const int32_t *starts,
    const int32_t *corners, const double *spray, size_t count, double reach,
    float *film) noexcept {
  try {
    std::vector<Drop> drops;
    drops.reserve(count);
    for (size_t i=0; i<count; ++i) {
      auto p = spray + 4*i;
      double width = p[3] + reach*.5;
      drops.push_back({point(p), p[3], 1/(width*width)});
    }
    std::vector<Node> tree;
    build(tree, drops, 0, count);
    for (size_t t=0; t<triangleCount; ++t) {
      auto first = starts[faces[t]], last = starts[faces[t]+1];
      Triangle tri(xyz, corners, triangles + 3*t, first, last);
      if (!tri.length) continue;
      for (size_t j=0; j<tree.size();) {
        const Node &node = tree[j];
        if (!tri.box.overlaps(node.box)) {
          j = node.next;
          continue;
        }
        ++j;
        for (size_t i=node.begin; i<node.end; ++i) {
          const Drop &drop = drops[i];
          if (!tri.faces(drop.p)) continue;
          double h = tri.height(drop.p);
          if (h > drop.radius) continue;
          double r2 = drop.radius*drop.radius;
          if (tri.wetCorners(drop, r2, film)) continue;
          double contact = tri.distance2(drop.p, h);
          if (contact > r2) continue;

          // A sub-cell hit can use the nearest polygon corner only
          // across flat, exposed triangles. Check facing even on shallow
          // folds: the nearest corner may be on the rejected side.
          const int32_t *begin = corners + first, *end = corners + last;
          size_t start = t;
          while (start && faces[start-1] == faces[t]) --start;
          for (size_t u=start; u<triangleCount && faces[u]==faces[t]; ++u) {
            if (u == t) continue;
            Triangle other(xyz, corners, triangles + 3*u, first, last);
            if (!other.faces(drop.p) || dot(tri.n, other.n) < (1-1.e-12)*tri.length*other.length) {
              begin = tri.v;
              end = tri.v + 3;
              break;
            }
          }
          double best = INFINITY;
          for (auto it=begin; it!=end; ++it)
            best = std::min(best, squared(point(xyz + 3LL*(*it))-drop.p));
          if (best <= r2) continue; // Already covered on this flat face.
          for (auto it=begin; it!=end; ++it) {
            auto vertex = *it;
            if (squared(point(xyz + 3LL*vertex)-drop.p) == best)
              film[vertex] = std::max(film[vertex], float(1-contact*drop.scale));
          }
        }
      }
    }
    return true;
  } catch (...) {
    return false;
  }
}
