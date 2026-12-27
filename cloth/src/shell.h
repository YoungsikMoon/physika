// SPDX-License-Identifier: MIT OR Apache-2.0
// The surface of the bodies as contact sees it: the drawn triangles, cut finer
// where that is asked for. Every point is a fixed mix of the corners of one
// drawn triangle, so the surface is the drawn one exactly however fine it is.
#pragma once
#include "near.h"
#include <algorithm>
#include <map>

namespace cloth {
struct Shell {
  std::vector<std::array<int, 3>> of;   // drawn points, -1 for none
  std::vector<std::array<double, 3>> w; // their weights
  std::vector<Tri> drawn, tri;
  std::vector<int> from;                // drawn triangle of each
  std::vector<char> fine;               // how often each drawn one is cut finer, 0: not at all
  std::vector<std::array<int, 2>> born; // of the points added: between which two

  void start(int points, std::vector<Tri> body, int first) {
    for (auto &t : body)
      for (int &k : t)
        k -= first;
    drawn = body;
    for (int i = 0; i < points; i++)
      of.push_back({i, -1, -1}), w.push_back({1, 0, 0});
    tri = drawn;
    fine.assign(drawn.size(), 0);
    for (size_t i = 0; i < drawn.size(); i++)
      from.push_back(i);
  }

  template <class F> V3 at(int i, F drawn) const {
    V3 p;
    for (int k = 0; k < 3; k++)
      if (of[i][k] >= 0)
        p += drawn(of[i][k]) * w[i][k];
    return p;
  }

  using Side = std::pair<int, int>;
  std::vector<V3> lies; // every point on the drawn surface at rest
  void lay(const std::vector<V3> &rest) {
    for (int i = lies.size(); i < int(of.size()); i++)
      lies.push_back(at(i, [&](int k) { return rest[k]; }));
  }

  // Halves edges longer than `size` of the triangles marked fine until none is left where that is asked for: `near` tells
  // whether something lies closer to a triangle than so far. An edge may be as long as it is far away, so a floor
  // under a small thing stays what it is but for the place where that stands. Each mark beyond the first halves the size.
  // A neighbour that shares such an edge is cut along with it, so there are no gaps.
  template <class F> bool cut(const std::vector<V3> &rest, double size, F near) {
    for (bool any = false;; any = true) {
      lay(rest);
      std::vector<Side> half;
      for (size_t t = 0; t < tri.size(); t++)
        if (int often = fine[from[t]]) {
          double l[3], most = 0;
          for (int k = 0; k < 3; k++)
            l[k] = norm(lies[tri[t][k]] - lies[tri[t][(k + 1) % 3]]), most = std::max(most, l[k]);
          size = std::ldexp(size, 1 - often);
          if (most > size && near(tri[t], most))
            for (int k = 0; k < 3; k++)
              if (l[k] > std::max(size, most / 2))
                half.push_back(std::minmax(tri[t][k], tri[t][(k + 1) % 3]));
          size = std::ldexp(size, often - 1);
        }
      if (half.empty())
        return any;
      std::sort(half.begin(), half.end());
      half.erase(std::unique(half.begin(), half.end()), half.end());
      halve(rest, half);
    }
  }

  // Puts a point in the middle of each of these edges, which come in order.
  void halve(const std::vector<V3> &rest, const std::vector<Side> &half) {
    lay(rest);
    const int first = of.size();
    std::vector<char> ends(first);
    for (auto e : half) {
      ends[e.first] = ends[e.second] = 1;
      std::map<int, double> mix;
      for (int i : {e.first, e.second})
        for (int k = 0; k < 3; k++)
          if (of[i][k] >= 0)
            mix[of[i][k]] += w[i][k] / 2;
      std::array<int, 3> o{-1, -1, -1};
      std::array<double, 3> q{};
      int k = 0;
      for (auto [i, s] : mix)
        o[k] = i, q[k++] = s;
      of.push_back(o), w.push_back(q), born.push_back({e.first, e.second});
    }
    auto place = [&](int i) { return i < first ? lies[i] : at(i, [&](int k) { return rest[k]; }); };
    std::vector<Tri> next;
    std::vector<int> whose;
    next.reserve(tri.size() + 4 * half.size()), whose.reserve(next.capacity());
    for (size_t t = 0; t < tri.size(); t++) {
      int v[3] = {tri[t][0], tri[t][1], tri[t][2]}, m[3], count = 0;
      for (int k = 0; k < 3; k++) {
        int a = v[k], b = v[(k + 1) % 3];
        m[k] = -1;
        if (ends[a] && ends[b])
          if (auto it = std::lower_bound(half.begin(), half.end(), Side(std::minmax(a, b))); it != half.end() && *it == Side(std::minmax(a, b)))
            m[k] = first + int(it - half.begin());
        count += m[k] >= 0;
      }
      auto add = [&](int a, int b, int c) { next.push_back({a, b, c}), whose.push_back(from[t]); };
      if (count == 0)
        add(v[0], v[1], v[2]);
      else if (count == 3)
        add(v[0], m[0], m[2]), add(m[0], v[1], m[1]), add(m[2], m[1], v[2]), add(m[0], m[1], m[2]);
      else {
        int k = 0; // one: the edge that is cut, two: the one that isn't
        while ((m[k] >= 0) != (count == 1))
          k++;
        int a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
        if (count == 1)
          add(a, m[k], c), add(m[k], b, c);
        else {
          int p = m[(k + 1) % 3], q = m[(k + 2) % 3]; // on bc and ca
          add(q, p, c);
          if (norm(place(a) - place(p)) < norm(place(b) - place(q)))
            add(a, b, p), add(a, p, q);
          else
            add(a, b, q), add(b, p, q);
        }
      }
    }
    tri.swap(next), from.swap(whose);
  }
};
} // namespace cloth
