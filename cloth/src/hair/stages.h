// SPDX-License-Identifier: MIT OR Apache-2.0
// What happens in a step, stage by stage. One text for the processor, CUDA and Metal, as strand.h.
// Hairs lie in blocks of `lanes`, sorted by length. Element c of row i of a hair in an array of C numbers a row:
// p[((off[block] + i) * C + c) * lanes + lane].
#pragma once
#include "strand.h"
#ifndef UNROLL
#define UNROLL
#endif

namespace hair {
typedef V3<float> F3;
typedef Q4<float> FQ;

enum { TOUCH = 16 }; // numbers a touch place: direction 3, where its plane is, room left, distance kept, contact anchor 3, how far `near` goes, where on its segment it is, within what distance `near` has all, itself after `begin` in the frame that goes with the skin 3, face touched
enum { NEAR = 12 };  // triangles that it remembers
enum { ROUNDS = 24 }; // at most in a step
HAIR_FN bool another(int rounds, float far, float enough) { return rounds < ROUNDS && !(far < enough); }
// The card counts each active guide once per round. Low and high
// words share the tally, skipping word 6 used to clear a Metal grid.
enum { ROUND_HIGH = 7 };
HAIR_FN void countRound(THERE int *tally) {
  if (ADD(tally, 1) == -1) ADD(tally + ROUND_HIGH, 1);
}
enum { AROUND = 192 }; // triangles near a segment that `guard` looks at again and again
enum { WALLS = 8 };  // that `guard` turns a segment away from in a step, at most
enum { BLOCKED = 1, CAUGHT = 2 }; // mark: a wall in this pass, a hair caught at any check in this call
enum { MOMENTS = 6 };
enum { SUMS = 8 };
enum { CELL = 8 };  // numbers a cell: push 3, mean speed 3, share of room, hold

struct GuideLaw {
  int rootCondition;
  float air, cling, rub, grips, fast;
};
struct World {
  int hairs, blocks, rows, lanes, touches, graded;
  const THERE GuideLaw *law;
  THERE float *loss, *spring;
  const THERE int *springFirst;
  // Of a block: its first row. Of a hair: how many rows.
  const THERE int *off;
  const THERE int *count;
  THERE float *countf;
  // Rows that stay as they are.
  THERE float *length, *weight, *mass, *bend, *rest, *stay, *home; // weight: of the segment, mass: of the point, kg
  const THERE int *touch, *touchN; // first touch place of the segment, how many
  const THERE int *of;       // of a touch place: hair and row
  const THERE int *spots;    // how many volume places it has
  THERE float *room;         // of a segment: how much hair all fibres it stands for hold in each volume place, over a cell's room
  THERE float *usual;        // of a segment: share of room it is used to
  // Rows that move.
  THERE float *x, *old, *v, *q, *spin, *pull, *was, *target, *force, *firm, *work, *field, *breeze, *slow, *slope; // breeze: wind of its own at each point, m/s
  THERE float *trial; // unprojected shear and its Coulomb limit (4 per point), fixed during a solve
  THERE float *shear; // elastic part of the load against other fibres, N
  // Hairs.
  const THERE float *root0, *root1, *turn0, *turn1; // 3, 4: the skin at the start and the end of the call; interleaved like one row
  const THERE float *skin;   // 4: frame at the root as drawn
  const THERE int *own;      // twice the piece of a body that it grows on, one more if it leaves that on the back of its faces; -1: none
  THERE float *place;        // TOUCH a touch place
  THERE float *grip;         // carried deflection and source face, until side() chooses the support
  THERE float *near;         // NEAR a touch place: numbers of triangles, as floats like all that a saved state holds
  THERE int *mark;           // of a hair: BLOCKED, CAUGHT
  THERE float *lean;         // 4 a hair: how far its root is turned aside from where the groom has it
  THERE float *clear;        // of a hair: 1 once all of it has been outside
  // Volume.
  THERE int *sum;            // SUMS integers per cell, plus two per cell for a mixed groom
  THERE float *cell;         // CELL a cell
  int nx, ny, nz;
  F3 low;
  float dx, common;          // what `usual` is on average: the sums count in it, or small numbers would be lost
  // Bodies.
  const THERE float *body0, *body1; // 3 a point
  const THERE int *tri;             // 3
  const THERE int *rim;             // bit k: nothing goes on past the side across from corner k; 8: its piece is open; from bit 4 on: which piece it is of
  const THERE int *binFirst, *binTri;
  THERE float *face;                // 9 a triangle: its corners at the end of this step, written by `pose`
  int bx, by, bz, bodies;
  F3 blow;
  float bdx;
  // This step.
  THERE int *tally;                // rounds, hairs left unsolved, points inside a body, turns of segments by `guard`, hairs that it couldn't keep outside, one more than the last such hair
  float enough, lost;               // m: a round that moves nothing further is the last; a hair that still goes further then isn't solved
  float h, at0, at1;               // seconds; shares of the call gone before and after it
  F3 middle; M3<float> facing;     // rows: from the world to the frame that goes with the skin, y = facing (x - middle)
  F3 middle0; M3<float> facing0;   // a step ago
  F3 gravity, wind;
  float gap, reach, fast, crawl;
  // Of the fibre: s; drag over mass, 1/s; m/s2; friction on hair and on bodies; m; Young over density, m2/s2.
  // reach: from a body further than this a touch place needs no look, nor do the pieces of hair on both sides of it
  // crawl: how far bodies move against the skin's frame in a step, m
};

// Metal takes a snapshot per dispatch. Large stages continue at the next multiple of the group size.
struct Dispatch { World world; int first, solved; };

HAIR_FN int place(const THERE World &w, int hair, int row) { return (w.off[hair / w.lanes] + row) * w.lanes + hair % w.lanes; }
// Where touch place k of the `count` of segment j is, as a share of the segment. The first of a hair lies at its root: what is near there has to be known, too.
HAIR_FN float share_of(int j, int k, int count) { return j == 1 ? k / (count - 1.f) : (k + 1.f) / count; }
HAIR_FN F3 get(const THERE float *p, const THERE World &w, int hair, int row) {
  int r = w.off[hair / w.lanes] + row, l = hair % w.lanes;
  return {p[(r * 3) * w.lanes + l], p[(r * 3 + 1) * w.lanes + l], p[(r * 3 + 2) * w.lanes + l]};
}
HAIR_FN void put(THERE float *p, const THERE World &w, int hair, int row, F3 v) {
  int r = w.off[hair / w.lanes] + row, l = hair % w.lanes;
  p[(r * 3) * w.lanes + l] = v.x, p[(r * 3 + 1) * w.lanes + l] = v.y, p[(r * 3 + 2) * w.lanes + l] = v.z;
}
HAIR_FN void putAll(const THERE World &w, int hair, int row, int l, F3 f, S3<float> K) {
  put(w.force, w, hair, row, f);
  THERE float *p = w.firm + (w.off[hair / w.lanes] + row) * 6 * w.lanes + l;
  p[0] = K.xx, p[w.lanes] = K.xy, p[2 * w.lanes] = K.xz, p[3 * w.lanes] = K.yy, p[4 * w.lanes] = K.yz, p[5 * w.lanes] = K.zz;
}
HAIR_FN F3 local(const THERE World &w, F3 x) { return w.facing * (x - w.middle); }

// One hair, or a bundle of them, in the arrays.
template <class T> struct Moves {
  Strand<T> s;
  T loss;
  Rows<T> old, v, spin, stay, home, field, slow, slope;
  Rows<T> root0, root1, turn0, turn1, skin, lean;
};
template <class T> HAIR_FN Moves<T> moves(const THERE World &w, int block, int lane, int stride) {
  int r = w.off[block], l = w.lanes;
  Moves<T> m;
#define ROWS(name, C) Rows<T>{(THERE T *)(w.name + r * C * l + lane), stride}
#define HEAD(name, C) Rows<T>{(THERE T *)(w.name + block * C * l + lane), stride}
  m.s.rootCondition = w.law[block * l + lane].rootCondition;
  m.loss = HEAD(loss, 1).one(0);
  m.s.rows = w.off[block + 1] - r;
  m.s.count = HEAD(countf, 1).one(0);
  m.s.length = ROWS(length, 1), m.s.mass = ROWS(mass, 1), m.s.bend = ROWS(bend, 2), m.s.rest = ROWS(rest, 3);
  m.s.x = ROWS(x, 3), m.s.q = ROWS(q, 4), m.s.pull = ROWS(pull, 3), m.s.target = ROWS(target, 3);
  m.s.force = ROWS(force, 3), m.s.firm = ROWS(firm, 6), m.s.was = ROWS(was, 3), m.s.work = ROWS(work, WORK);
  m.old = ROWS(old, 3), m.v = ROWS(v, 3), m.spin = ROWS(spin, 4), m.stay = ROWS(stay, 1), m.home = ROWS(home, 3);
  m.field = ROWS(field, 3), m.slow = ROWS(slow, 1), m.slope = ROWS(slope, 3);
  m.root0 = HEAD(root0, 3), m.root1 = HEAD(root1, 3), m.turn0 = HEAD(turn0, 4), m.turn1 = HEAD(turn1, 4), m.skin = HEAD(skin, 4), m.lean = HEAD(lean, 4);
#undef ROWS
#undef HEAD
  return m;
}

// The step begins: the root goes with the skin, the hair on as it turned in the last step. That is where the forces are looked up.
template <class T> HAIR_FN void begin(const THERE World &w, HERE const Moves<T> &m) {
  const T one = T{} + 1, a = T{} + (1 - w.at1), b = T{} + w.at1, h = T{} + w.h;
  Q4<T> t0 = m.turn0.q4(0), t1 = m.turn1.q4(0);
  T side = pick(t0.x * t1.x + t0.y * t1.y + t0.z * t1.z + t0.w * t1.w < 0, -one, one) * b;
  Q4<T> t = unit(Q4<T>{t0.x * a + t1.x * side, t0.y * a + t1.y * side, t0.z * a + t1.z * side, t0.w * a + t1.w * side});
  M3<T> to = frame(t);
  V3<T> x = m.root0.v3(0) * a + m.root1.v3(0) * b, base = x, shift = {T{}, T{}, T{}};
  V3<T> fall = {T{} + w.gravity.x, T{} + w.gravity.y, T{} + w.gravity.z};
  Q4<T> last = m.s.q.q4(0), now = m.lean.q4(0) * (t * m.skin.q4(0));
  if (m.s.rootCondition == 1) {
    V3<T> was = m.s.x.v3(0);
    shift = m.v.v3(0) * h + (fall + m.field.v3(0)) * (h * h);
    x = was + shift;
    m.s.target.v3(0, V3<T>{T{}, T{}, T{}});
    T held = m.stay.one(0) * m.s.mass.one(0);
    m.slope.v3(0, (base + to * m.home.v3(0) - was) * held), m.slow.one(0, held * h);
  }
  m.old.v3(0, m.s.x.v3(0)), m.s.x.v3(0, x), m.s.q.q4(0, now);
  for (int i = 1; i < m.s.rows; i++) {
    Q4<T> q = m.s.q.q4(i);
    m.s.was.v3(i - 1, i == 1 && m.s.rootCondition != 0 ? V3<T>{T{}, T{}, T{}} : curl(last, q));
    last = q;
    V3<T> was = m.s.x.v3(i);
    m.old.v3(i, was);
    if (m.s.rootCondition != 1)
      m.s.target.v3(i, was + m.v.v3(i) * h + (fall + m.field.v3(i)) * (h * h));
    T held = m.stay.one(i) * m.s.mass.one(i);
    m.slope.v3(i, (base + to * m.home.v3(i) - was) * held), m.slow.one(i, held * h);
    if (i == 1 && m.s.rootCondition == 3)
      q = t * m.skin.q4(0);
    else
      q = unit(m.spin.q4(i) * q);
    if (m.s.rootCondition == 1) {
      shift = shift + swung(m.spin.q4(i), along(last)) * m.s.length.one(i);
      m.s.target.v3(i, m.v.v3(i) * h + (fall + m.field.v3(i)) * (h * h) - shift);
    }
    m.spin.q4(i, last); // the frame a step ago, until the end of this one
    m.s.q.q4(i, q);
    x = x + along(q) * m.s.length.one(i);
    m.s.x.v3(i, x);
  }
}
// far: what the last round moved. A hair that found no balance keeps the shape that it had a step ago and goes with its root.
template <class T> HAIR_FN void finish(const THERE World &w, HERE const Moves<T> &m, T far) {
  const T per = T{} + 1 / w.h, lost = T{} + w.lost, none = T{};
  V3<T> x = m.s.x.v3(0);
  for (int i = 1; i < m.s.rows; i++) {
    Q4<T> q = m.s.q.q4(i), was = m.spin.q4(i);
    if (i != 1 || m.s.rootCondition != 3)
      q = {pick(far < lost, q.x, was.x), pick(far < lost, q.y, was.y), pick(far < lost, q.z, was.z), pick(far < lost, q.w, was.w)};
    V3<T> f = m.s.pull.v3(i);
    m.s.pull.v3(i, {pick(far < lost, f.x, none), pick(far < lost, f.y, none), pick(far < lost, f.z, none)});
    x = x + along(q) * m.s.length.one(i);
    m.s.q.q4(i, q), m.s.x.v3(i, x);
  }
  for (int i = 0; i < m.s.rows; i++) {
    V3<T> v = (m.s.x.v3(i) - m.old.v3(i)) * per;
    if (m.s.rootCondition == 1) {
      V3<T> fall = {T{} + w.gravity.x, T{} + w.gravity.y, T{} + w.gravity.z};
      v = m.v.v3(i) + (fall + m.field.v3(i)) * (T{} + w.h) - m.s.target.v3(i) * per;
      if (i) {
        V3<T> root = m.v.v3(0);
        v = {pick(far < lost, v.x, root.x), pick(far < lost, v.y, root.y), pick(far < lost, v.z, root.z)};
      }
    }
    m.v.v3(i, v);
    if (i) m.spin.q4(i, unit(m.s.q.q4(i) * conj(m.spin.q4(i))));
  }
}

// Volume. Each segment lays its places into the eight cells around them.
HAIR_FN bool eight(const THERE World &w, F3 x, HERE int *c, HERE float *f) {
  F3 y = (local(w, x) - w.low) * (1 / w.dx);
  if (!(y.x >= 1 && y.y >= 1 && y.z >= 1 && y.x < w.nx - 2 && y.y < w.ny - 2 && y.z < w.nz - 2)) return false;
  int i = (int)y.x, j = (int)y.y, k = (int)y.z;
  *c = i + w.nx * (j + w.ny * k);
  f[0] = y.x - i, f[1] = y.y - j, f[2] = y.z - k;
  return true;
}
HAIR_FN float share(HERE const float *f, int e) { return (e & 1 ? f[0] : 1 - f[0]) * (e & 2 ? f[1] : 1 - f[1]) * (e & 4 ? f[2] : 1 - f[2]); }
HAIR_FN int corner(const THERE World &w, int e) { return (e & 1) + w.nx * ((e >> 1 & 1) + w.ny * (e >> 2 & 1)); }

// ADD2 adds to two neighbours, on a card as one number of 64 bits: then the second has lent one wherever the first is below zero.
#ifdef PAIRS
HAIR_FN int second(const THERE int *s) { return s[1] + (s[0] < 0); }
#else
HAIR_FN int second(const THERE int *s) { return s[1]; }
#endif
HAIR_FN int whole(float a) { return (int)(a < 0 ? a - .5f : a + .5f); }
#define ROOM 16777216.f
#define SPEED 262144.f
// Keep the range of the speed sum (8192), but also its fractional part.
// A sample of room .001 moving at 1 mm/s otherwise contributes zero.
HAIR_FN void momentum(THERE int *s, float p) {
  int high = whole(p);
  int fraction = whole((p - high) * 4096.f);
  // The low sum counts 4096ths, so a signed wrap carries 2^20
  // whole units. ADD returns the value before this contribution.
  int old = ADD(s, fraction);
  if (fraction > 0 && old > 2147483647 - fraction) high = (int)((unsigned)high + (1u << 20));
  if (fraction < 0 && old < (-2147483647 - 1) - fraction) high = (int)((unsigned)high - (1u << 20));
  ADD(s + 1, high);
}
HAIR_FN float momentum(const THERE int *s) {
  // Cancel the carry in integers before rounding either sum to float.
  int high = (int)((unsigned)s[1] + (unsigned)(s[0] / 4096));
  return (high + (s[0] % 4096) * (1.f / 4096)) * (1 / SPEED);
}

// Keep the packed room and momentum pairs aligned. A mixed groom stores
// two more words per cell after them, the local scale and the weighted
// Young/density in units of that scale.
HAIR_FN int gridWords(const THERE World &w) { return SUMS + 2 * w.graded; }
HAIR_FN THERE int *material(const THERE World &w, int c) {
  return w.sum + SUMS * w.nx * w.ny * w.nz + 2 * c;
}
// Positive finite IEEE floats have the same ordering as their integer bits.
HAIR_FN void raiseScale(THERE int *slot, float value) {
#if defined(PAIRS) || defined(__METAL_VERSION__)
  atomicMax(slot, __float_as_int(value));
#else
  int target;
  __builtin_memcpy(&target, &value, sizeof target);
  int old = __atomic_load_n(slot, __ATOMIC_RELAXED);
  while (old < target && !__atomic_compare_exchange_n(slot, &old, target, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}
HAIR_FN float scaleOf(const THERE World &w, int c) {
  int bits = material(w, c)[0];
#if defined(PAIRS) || defined(__METAL_VERSION__)
  return __int_as_float(bits);
#else
  float value;
  __builtin_memcpy(&value, &bits, sizeof value);
  return value;
#endif
}
HAIR_FN void lay(const THERE World &w, int hair, bool sizing = false) {
  int n = w.count[hair];
  F3 a = get(w.x, w, hair, 0), va = get(w.v, w, hair, 0);
  for (int j = 1; j < n; j++) {
    F3 b = get(w.x, w, hair, j), vb = get(w.v, w, hair, j);
    int p = place(w, hair, j), many = w.spots[p];
    float room = w.room[p], usual = w.usual[p] / w.common;
    for (int k = 0; k < many; k++) {
      float t = (k + .5f) / many, f[3];
      int c;
      if (!eight(w, a * (1 - t) + b * t, &c, f)) continue;
      F3 v = va * (1 - t) + vb * t;
      for (int e = 0; e < 8; e++) {
        float r = room * share(f, e);
        int slot = c + corner(w, e), amount = whole(r * ROOM);
        if (sizing) {
          if (amount) raiseScale(material(w, slot), w.law[hair].fast);
          continue;
        }
        THERE int *s = w.sum + SUMS * slot;
        float per = amount * (SPEED / ROOM);
        ADD2(s, amount, whole(r * usual * ROOM));
        momentum(s + 2, per * v.x), momentum(s + 4, per * v.y), momentum(s + 6, per * v.z);
        if (w.graded && amount) ADD(material(w, slot) + 1, whole(amount * (w.law[hair].fast / scaleOf(w, slot))));
      }
    }
    a = b, va = vb;
  }
}

// Unpack a cell's accumulated momentum before spreading it to neighbours.
HAIR_FN void moments(const THERE World &w, int slot, HERE float *m) {
  const THERE int *s = w.sum + SUMS * slot;
  m[0] = s[0] * (1 / ROOM), m[4] = second(s) * (1 / ROOM);
  m[1] = momentum(s + 2), m[2] = momentum(s + 4), m[3] = momentum(s + 6);
  if (w.graded) m[5] = material(w, slot)[1] * (1 / ROOM);
}
HAIR_FN void spread(const THERE World &w, int slot, HERE const float *m, float f, HERE float *out) {
  for (int c = 0; c < 4; c++) out[c] += f * m[c];
  out[4] += f * m[4] * w.common;
  if (w.graded) out[5] += f * m[5] * scaleOf(w, slot);
}

HAIR_FN float smoothWeight(int a, int b, int d) { return (a ? .25f : .5f) * (b ? .25f : .5f) * (d ? .25f : .5f); }
// The sums of a cell and its 26 neighbours, 1 2 1 each way: room, speed, usual.
HAIR_FN void soft(const THERE World &w, int i, int j, int k, HERE float *out) {
  for (int c = 0; c < MOMENTS; c++) out[c] = 0; // room, its speed 3, usual
  for (int e = 0; e < 27; e++) {
    int a = e % 3 - 1, b = e / 3 % 3 - 1, d = e / 9 - 1;
    if (i + a < 0 || j + b < 0 || k + d < 0 || i + a >= w.nx || j + b >= w.ny || k + d >= w.nz) continue;
    float f = smoothWeight(a, b, d);
    int slot = i + a + w.nx * (j + b + w.ny * (k + d));
    float m[MOMENTS];
    moments(w, slot, m);
    spread(w, slot, m, f, out);
  }
}
// How hard hair of the share `phi` of the room presses where it is used to `usual`: over density, m2/s2. Van Wyk's law for masses of fibres,
// but no pressure runs faster than half a cell a step.
HAIR_FN float press(const THERE World &w, float phi, float usual, float fast) {
  if (phi <= usual) return 0;
  float c = 3 * .01f * fast * phi * phi; // w.fast: Young over density
  float top = .5f * w.dx / w.h;
  return least(c, top * top) * (phi / usual - 1);
}
HAIR_FN void settle(const THERE World &w, int c, HERE const float *o) {
  THERE float *q = w.cell + CELL * c;
  float per = 1 / most(o[0], 1e-9f);
  // The processor uses the destination itself for the incoming sums.
  F3 speed = {o[1] * per, o[2] * per, o[3] * per};
  q[7] = press(w, o[0], most(o[4] * per, .2f * w.common), w.graded ? o[5] * per : w.fast);
  q[3] = speed.x, q[4] = speed.y, q[5] = speed.z, q[6] = o[0];
}
HAIR_FN void settle(const THERE World &w, int c) { // first pass: share, mean speed and pressure of a cell
  float o[MOMENTS];
  soft(w, c % w.nx, c / w.nx % w.ny, c / w.nx / w.ny, o);
  settle(w, c, o);
}
HAIR_FN void push(const THERE World &w, int c) { // second pass: the way it is pushed, in the world
  int i = c % w.nx, j = c / w.nx % w.ny, k = c / w.nx / w.ny;
  if (i < 1 || j < 1 || k < 1 || i > w.nx - 2 || j > w.ny - 2 || k > w.nz - 2) return;
  THERE float *q = w.cell + CELL * c;
  F3 g;
  g.x = (q[7 + CELL] - q[7 - CELL]), g.y = (q[7 + CELL * w.nx] - q[7 - CELL * w.nx]), g.z = (q[7 + CELL * w.nx * w.ny] - q[7 - CELL * w.nx * w.ny]);
  g = back(w.facing, g) * (-.5f / w.dx);
  q[0] = g.x, q[1] = g.y, q[2] = g.z;
}

// Nearest place of a triangle, as shares of its corners.
HAIR_FN F3 nearest(F3 p, F3 a, F3 b, F3 c) {
  F3 ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return {1, 0, 0};
  F3 bp = p - b;
  float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return {0, 1, 0};
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { float t = d1 / (d1 - d3); return {1 - t, t, 0}; }
  F3 cp = p - c;
  float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return {0, 0, 1};
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { float t = d2 / (d2 - d6); return {1 - t, 0, t}; }
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return {0, 1 - t, t}; }
  float s = 1 / (va + vb + vc);
  return {va * s, vb * s, vc * s};
}
HAIR_FN F3 lerp3(const THERE float *a, const THERE float *b, int i, float t) {
  return F3{a[3 * i], a[3 * i + 1], a[3 * i + 2]} * (1 - t) + F3{b[3 * i], b[3 * i + 1], b[3 * i + 2]} * t;
}

HAIR_FN void pose(const THERE World &w, int t) {
  for (int k = 0; k < 3; k++) {
    F3 p = lerp3(w.body0, w.body1, w.tri[3 * t + k], w.at1);
    w.face[9 * t + 3 * k] = p.x, w.face[9 * t + 3 * k + 1] = p.y, w.face[9 * t + 3 * k + 2] = p.z;
  }
}
HAIR_FN F3 corner_(const THERE World &w, int t, int k) { const THERE float *p = w.face + 9 * t + 3 * k; return {p[0], p[1], p[2]}; }

struct Skin { float far; F3 out, on, way; int face; }; // signed distance, direction away from the body, nearest place, its way in this step
// The nearest of some triangles so far. At an edge or a corner several are as near: the one that is looked at most squarely says which side it is.
struct Best { int found; float d2, square, side; F3 at, normal, on; };
HAIR_FN bool pastRim(int rim, F3 b) {
  return ((rim & 1) && b.x <= 0) || ((rim & 2) && b.y <= 0) || ((rim & 4) && b.z <= 0);
}
// was: where the place x was a step ago. own: of its hair.
HAIR_FN float look(const THERE World &w, F3 x, F3 was, int own, int t, HERE Best &q) {
  F3 p[3] = {corner_(w, t, 0), corner_(w, t, 1), corner_(w, t, 2)};
  F3 b = nearest(x, p[0], p[1], p[2]), on = p[0] * b.x + p[1] * b.y + p[2] * b.z, d = x - on;
  float d2 = dot(d, d);
  if (d2 > q.d2 * 1.0001f + 1e-14f) return d2;
  F3 n = cross(p[1] - p[0], p[2] - p[0]);
  n = n * (1 / root(dot(n, n) + 1e-30f));
  // Past the rim of an open piece there is no inside. Elsewhere it holds hair on the side where that was a step ago, at first where it was drawn, whichever way
  // its faces look. The one that the hair grows on has an outer side, the one that it leaves its root to: what lies just under that comes out.
  int rim = w.rim[t];
  bool grows = own >= 0 && own >> 1 == rim >> 4; // on this piece
  if (grows && (own & 1)) n = n * -1.f;
  bool past = pastRim(rim, b);
  if ((rim & 8) && !past && (!grows || d2 > 9 * w.gap * w.gap)) {
    for (int k = 0; k < 3; k++) p[k] = lerp3(w.body0, w.body1, w.tri[3 * t + k], w.at0);
    F3 m = cross(p[1] - p[0], p[2] - p[0]);
    float then = dot(was - (p[0] * b.x + p[1] * b.y + p[2] * b.z), m);
    if (grows) past = (own & 1 ? -then : then) < -3 * w.gap * root(dot(m, m));
    else if (then < 0) n = n * -1.f;
  }
  float up = dot(d, n), steep = up * up;
  // At the rim itself the growth side still applies. Only a point
  // laterally beyond it can go round to the underside. Use the same
  // micrometre of geometric roundoff as the contact normal in told().
  if (past && grows && d2 <= 9 * w.gap * w.gap) {
    F3 tangent = d - n * up;
    if (dot(tangent, tangent) <= 1e-12f) past = false;
  }
  if (past && up < 0) up = -up, n = n * -1.f;
  if (d2 < q.d2 * .9999f - 1e-14f || steep > q.square) q.found = t, q.at = b, q.normal = n, q.on = on, q.square = steep, q.side = up < 0 ? -1.f : 1.f;
  q.d2 = least(q.d2, d2);
  return d2;
}
HAIR_FN Best none(float reach) { Best q; q.found = -1, q.d2 = reach * reach, q.square = 0, q.side = 1, q.at = q.normal = q.on = F3{0, 0, 0}; return q; }
HAIR_FN F3 travel(const THERE World &w, int face, F3 at) {
  F3 way = {0, 0, 0};
  for (int k = 0; k < 3; k++) {
    int v = w.tri[3 * face + k];
    float b = k == 0 ? at.x : k == 1 ? at.y : at.z;
    way = way + (lerp3(w.body0, w.body1, v, w.at1) - lerp3(w.body0, w.body1, v, w.at0)) * b;
  }
  return way;
}
HAIR_FN bool told(const THERE World &w, F3 x, HERE const Best &q, HERE Skin &s) {
  if (q.found < 0) return false;
  F3 d = x - q.on;
  float len = root(dot(d, d));
  s.out = len > 1e-6f ? d * (q.side / len) : q.normal;
  s.far = q.side * len, s.on = q.on, s.face = q.found;
  s.way = travel(w, q.found, q.at);
  return true;
}
// Among all triangles, within the width of a bin. `near`: the nearest ones, to be looked at alone until the place has gone further than `left`; all within `whole`.
HAIR_FN bool skin(const THERE World &w, F3 x, F3 was, int own, HERE Skin &s, THERE float *near, HERE float *left, HERE float *whole, int piece = -1) {
  F3 y = (local(w, x) - w.blow) * (1 / w.bdx);
  if (!w.bodies || !(y.x >= 0 && y.y >= 0 && y.z >= 0 && y.x < w.bx && y.y < w.by && y.z < w.bz)) return false;
  int c = (int)y.x + w.bx * ((int)y.y + w.by * (int)y.z), n = 0;
  Best q = none(w.bdx);
  float d[NEAR + 1];
  int who[NEAR + 1];
  for (int i = w.binFirst[c]; i < w.binFirst[c + 1]; i++) {
    int t = w.binTri[i];
    if (piece >= 0 && (w.rim[t] >> 4) != piece) continue;
    float d2 = look(w, x, was, own, t, q);
    if (!near || d2 >= w.bdx * w.bdx || (n > NEAR && d2 >= d[NEAR])) continue;
    int k = n > NEAR ? NEAR : n++;
    for (; k > 0 && d[k - 1] > d2; k--) d[k] = d[k - 1], who[k] = who[k - 1];
    d[k] = d2, who[k] = t;
  }
  if (near) {
    for (int k = 0; k < NEAR; k++) near[k] = k < n ? (float)who[k] : -1.f;
    // One that isn't among them is as far as the first left out, or a bin away.
    *whole = n > NEAR ? root(d[NEAR]) : w.bdx;
    *left = q.found < 0 ? 0 : .49f * (*whole - root(q.d2));
  }
  return told(w, x, q, s);
}
HAIR_FN bool skinOf(const THERE World &w, F3 x, F3 was, int own, HERE Skin &s, const THERE float *near) {
  Best q = none(w.bdx);
  for (int k = 0; k < NEAR && near[k] >= 0; k++) look(w, x, was, own, (int)near[k], q);
  return told(w, x, q, s);
}

// Where the straight way from a to b goes into a body at the end of this step. A hair begins outside, on its skin, and may bend round
// anything but never go through: so whatever is behind such a place is on the wrong side, however near another face of a thin body may be.
struct Wall { float in, out; F3 on, normal, off, away; int entry, exit; }; // shares of the way: in at `in` through the face at `on`, out again at `out` through that at `off`; 2: nowhere
HAIR_FN bool neighbours(const THERE World &w, int a, int b);
HAIR_FN void pierce(const THERE World &w, F3 a, F3 d, int t, float from, bool leaves, HERE Wall &q, int support = -1) {
  if (t == support) return;
  F3 p[3] = {corner_(w, t, 0) - a, corner_(w, t, 1) - a, corner_(w, t, 2) - a};
  F3 n = cross(p[1] - p[0], p[2] - p[0]);
  float down = dot(d, n), size = dot(n, n);
  if (!(down * down > 1e-14f * size * dot(d, d))) return;
  float s = dot(p[0], n) / down;
  if (!(s >= from && s <= 1)) return;
  F3 x = d * s;
  // A little wider than it is, or a way through an edge could miss both its faces.
  if (dot(cross(p[1] - p[0], x - p[0]), n) < -1e-4f * size || dot(cross(p[2] - p[1], x - p[1]), n) < -1e-4f * size || dot(cross(p[0] - p[2], x - p[2]), n) < -1e-4f * size) return;
  bool open = w.rim[t] & 8;
  n = n * (1 / root(size));
  // At a shared edge the same supporting plane belongs to both
  // triangles. Keep testing folds and separate sheets, however close.
  if (support >= 0 && neighbours(w, support, t)) {
    F3 v = corner_(w, support, 0);
    F3 m = cross(corner_(w, support, 1) - v, corner_(w, support, 2) - v);
    F3 bend = cross(n, m);
    if (dot(bend, bend) <= 1e-12f * dot(m, m)) return;
  }
  // Follow the same piece, with its front chosen at entry for a two-sided sheet.
  int piece = w.rim[t] >> 4;
  if (!leaves && (down < 0 || open) && s < q.in) {
    q.in = s, q.on = a + x, q.normal = down < 0 ? n : n * -1.f;
    q.entry = 2 * t + (down > 0);
  }
  if (leaves && piece == (w.rim[q.entry >> 1] >> 4) && s < q.out) {
    if (q.entry & 1) n = n * -1.f, down = -down;
    if (down > 0) q.out = s, q.off = a + x, q.away = n, q.exit = t;
  }
}
// Search the bins for the first entry or exit past `from`. A bin has all that is within its own width of it.
HAIR_FN void crossing(const THERE World &w, F3 a, F3 b, float from, bool leaves, HERE Wall &q, int support = -1) {
  F3 d = b - a;
  int parts = 1 + (int)(root(dot(d, d)) / (1.5f * w.bdx));
  for (int k = 0; k < parts; k++) {
    F3 y = (local(w, a + d * ((k + .5f) / parts)) - w.blow) * (1 / w.bdx);
    if (!(y.x >= 0 && y.y >= 0 && y.z >= 0 && y.x < w.bx && y.y < w.by && y.z < w.bz)) continue;
    int c = (int)y.x + w.bx * ((int)y.y + w.by * (int)y.z);
    for (int i = w.binFirst[c]; i < w.binFirst[c + 1]; i++) pierce(w, a, d, w.binTri[i], from, leaves, q, support);
  }
}
HAIR_FN bool wall(const THERE World &w, F3 a, F3 b, bool through, HERE Wall &q) {
  q.in = q.out = 2;
  if (!w.bodies) return false;
  crossing(w, a, b, 0.f, false, q);
  if (through && q.in <= 1) crossing(w, a, b, q.in, true, q);
  return q.in <= 1;
}
// Is there a wall, where the nearest triangles of two places are known to be all that could be in the way.
HAIR_FN bool wall(const THERE World &w, F3 a, F3 b, const THERE float *some, const THERE float *more, HERE Wall &q) {
  q.in = q.out = 2;
  for (int leaves = 0; leaves < 2; leaves++) {
    for (int k = 0; k < NEAR && some[k] >= 0; k++) pierce(w, a, b - a, (int)some[k], leaves ? q.in : 0.f, leaves, q);
    if (more) for (int k = 0; k < NEAR && more[k] >= 0; k++) pierce(w, a, b - a, (int)more[k], leaves ? q.in : 0.f, leaves, q);
    if (q.in > 1) return false;
  }
  return true;
}
// Where the way from a root begins: on the outer side of its skin, also where rounding has it a hair's breadth below.
HAIR_FN F3 above(const THERE World &w, int hair, bool told_) { // told_: its first touch place has been looked up in this step
  F3 x = get(w.x, w, hair, 0);
  int own = w.own[hair];
  if (own < 0) return x;
  Skin s;
  if (!(told_ ? skinOf(w, x, x, own, s, w.near + NEAR * w.touch[place(w, hair, 1)]) : skin(w, x, x, own, s, 0, 0, 0))) return x;
  if ((w.rim[s.face] >> 4) != (own >> 1)) {
    // Another surface can crowd the scalp out of the cache. Correct a root
    // just inside its scalp, but never lift an exposed root through that surface.
    if (!skin(w, x, x, own, s, 0, 0, 0, own >> 1) || s.far > 0) return x;
  }
  if (s.far > .02f * w.gap || s.far < -.3f * w.gap) return x;
  // Where told() uses the face normal, lift along that normal. The
  // barycentric point can be a few ulps to one side of the root.
  if (s.far * s.far <= 1e-12f) s.on = x + s.out * dot(s.on - x, s.out);
  // Even a second sheet farther away than the scalp can lie in the
  // offset. Start at the exposed root or just outside its scalp and
  // stop short of the first obstruction along the proposed lift.
  F3 start = s.far > 0 ? x : s.on, lifted = s.on + s.out * (.02f * w.gap);
  Wall g;
  g.in = 2;
  // The lift goes away from this very face. Roundoff in the plane
  // test can put it a fraction of the lift ahead of its own surface.
  crossing(w, start, lifted, 1e-5f, false, g, s.face);
  return g.in > 1 ? lifted : (start + g.on) * .5f;
}

// Carry grip across the mesh at an edge or vertex, never across a fold
// just because both layers belong to one garment.
HAIR_FN bool neighbours(const THERE World &w, int a, int b) {
  if (a == b) return true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      if (w.tri[3 * a + i] == w.tri[3 * b + j]) return true;
  return false;
}
HAIR_FN F3 towards(F3 a) { return a * (1 / root(dot(a, a) + 1e-30f)); }
// Follow the same material edge and normal before and after the step.
// The next contact can be on a neighbour with a different first edge.
HAIR_FN M3<float> surfaceFrame(const THERE World &w, int t, int edge, bool old) {
  F3 p[3];
  for (int k = 0; k < 3; k++)
    p[k] = old ? lerp3(w.body0, w.body1, w.tri[3 * t + k], w.at0) : corner_(w, t, k);
  F3 a = p[edge], b = p[(edge + 1) % 3], c = p[(edge + 2) % 3];
  F3 x = towards(b - a), z = towards(cross(x, c - a));
  return {x, cross(z, x), z};
}
// A fold can open without turning its crest. Use the same bisector
// as side() on both ends of the step, with the shared edge as x.
HAIR_FN M3<float> crestFrame(M3<float> f, F3 normal) {
  F3 z = towards(normal);
  return {f.a, cross(z, f.a), z};
}
HAIR_FN F3 rotationShift(const THERE World &w, int t, F3 u, int edge = 0, int other = -1) {
  M3<float> was = surfaceFrame(w, t, edge, true), now = surfaceFrame(w, t, edge, false);
  if (other >= 0) {
    F3 then = surfaceFrame(w, other, 0, true).c;
    F3 before = was.c + then, after = now.c + surfaceFrame(w, other, 0, false).c;
    // A shut fold has opposite normals. Their difference still gives
    // the bisector across the edge, oriented by the opening side.
    if (dot(before, before) <= .25f)
      before = cross(was.a, was.c - then) * (dot(now.b, after) < 0 ? 1.f : -1.f);
    was = crestFrame(was, before), now = crestFrame(now, after);
  }
  M3<float> change = {now.a - was.a, now.b - was.b, now.c - was.c};
  return back(change, was * u);
}
// The material point under today's sample came from on - way. Carry the
// old sample's offset from that point too, or a turning plate drags it sideways.
HAIR_FN F3 anchorAt(const THERE World &w, int t, F3 old, F3 on, F3 way, int edge = 0, int other = -1) {
  return old + way + rotationShift(w, t, (old - on) + way, edge, other);
}
// Where a body is in this step for a touch place of a hair, at its place after `begin`: a plane.
HAIR_FN void touch(const THERE World &w, int i) {
  int hair = w.of[2 * i], j = w.of[2 * i + 1], p = place(w, hair, j);
  float t = share_of(j, i - w.touch[p], w.touchN[p]);
  F3 x = get(w.x, w, hair, j - 1) * (1 - t) + get(w.x, w, hair, j) * t, o = get(w.old, w, hair, j - 1) * (1 - t) + get(w.old, w, hair, j) * t;
  THERE float *q = w.place + TOUCH * i, *near = w.near + NEAR * i;
  F3 y = local(w, x), went = y - F3{q[12], q[13], q[14]}; // since it was here a step ago
  float far = root(dot(went, went)) + w.crawl, left = q[9] - far, whole = q[11] - far;
  float prior = q[10];
  q[4] -= far, q[10] = t, q[12] = y.x, q[13] = y.y, q[14] = y.z;
  if (q[4] > 0) { q[3] = -1e30f, q[9] = left, q[11] = whole; return; }
  Skin s;
  bool there = left > 0 ? skinOf(w, x, o, w.own[hair], s, near) : skin(w, x, o, w.own[hair], s, near, &left, &whole);
  q[9] = left, q[11] = whole;
  if (!there) { q[4] = w.bdx - w.reach, q[3] = -1e30f, q[15] = -1; return; }
  // Carry the tangential deflection of the last contact, up to the Coulomb
  // limit. Resetting the spring every step turns a steady load into creep.
  F3 anchor = anchorAt(w, s.face, o, s.on, s.way);
  THERE float *grip = w.grip + 4 * i;
  grip[3] = -1;
  if (q[3] > -1e29f) {
    // On a ridge the previous contact could be between sampling points.
    F3 before = get(w.old, w, hair, j - 1) * (1 - prior) + get(w.old, w, hair, j) * prior;
    F3 n = {q[0], q[1], q[2]};
    float deep = q[5] - (dot(n, before) - q[3]);
    if (deep > 0) {
      F3 u = before - F3{q[6], q[7], q[8]};
      u = u - n * dot(n, u);
      // The nearest facet is provisional. Keep the spring before
      // projection so that a ridge can take it straight from its source.
      float limit = w.law[hair].grips * deep;
      F3 carried = u * least(1.f, limit / (root(dot(u, u)) + 1e-9f));
      grip[0] = carried.x, grip[1] = carried.y, grip[2] = carried.z, grip[3] = q[15];
      if (neighbours(w, (int)q[15], s.face)) {
        u = u + rotationShift(w, (int)q[15], u);
        u = u - s.out * dot(s.out, u);
        anchor = anchor - u * least(1.f, limit / (root(dot(u, u)) + 1e-9f));
      }
    }
  }
  q[4] = s.far - w.reach, q[15] = (float)s.face;
  q[0] = s.out.x, q[1] = s.out.y, q[2] = s.out.z, q[3] = dot(s.out, s.on), q[6] = anchor.x, q[7] = anchor.y, q[8] = anchor.z;
}
// Is there a wall between a touch place at `x` and the one before it on its hair, at `from`? What is in the way lies within half of it of one of its ends, and an end
// that isn't near a body has nothing there. Mostly the triangles that both know of tell.
HAIR_FN bool barred(const THERE World &w, int i, F3 from, F3 x) {
  const THERE float *q = w.place + TOUCH * i, *o = q - TOUCH, *list = w.near + NEAR * i;
  F3 went = local(w, x) - F3{q[12], q[13], q[14]}, went_ = local(w, from) - F3{o[12], o[13], o[14]}, way = x - from; // since they looked
  float far = root(dot(went, went)), far_ = root(dot(went_, went_)), half = .5f * root(dot(way, way));
  bool near = !(q[4] > far), near_ = !(o[4] > far_);
  if (!near && !near_) return false;
  Wall g;
  if ((near && !(q[11] - far > half)) || (near_ && !(o[11] - far_ > half))) return wall(w, from, x, false, g);
  return wall(w, from, x, near ? list : list - NEAR, near && near_ ? list - NEAR : 0, g);
}
// The same where they are after `begin`, or after the solve. Place by place, as next to none has any: what follows from it is worked out for the few hairs that
// are marked.
HAIR_FN bool meets(const THERE World &w, int i, bool solved) {
  int hair = w.of[2 * i], j = w.of[2 * i + 1], p = place(w, hair, j), first = w.touch[place(w, hair, 1)];
  if (i == first) return false;
  if (solved) {
    int k = i - w.touch[p], before = k ? j : j - 1, count = w.touchN[place(w, hair, before)];
    float t = share_of(j, k, w.touchN[p]), t_ = share_of(before, k ? k - 1 : count - 1, count);
    return barred(w, i, i == first + 1 ? above(w, hair, true) : get(w.x, w, hair, before - 1) * (1 - t_) + get(w.x, w, hair, before) * t_,
                  get(w.x, w, hair, j - 1) * (1 - t) + get(w.x, w, hair, j) * t);
  }
  const THERE float *q = w.place + TOUCH * i, *o = q - TOUCH;
  // From the root itself its own skin would be in the way, if that is a single layer.
  F3 x = w.middle + back(w.facing, F3{q[12], q[13], q[14]}), from = i == first + 1 ? above(w, hair, true) : w.middle + back(w.facing, F3{o[12], o[13], o[14]}), out = {q[0], q[1], q[2]}, out_ = {o[0], o[1], o[2]};
  // Between two places that are outside by faces that look the same way there is none, but for the top of a ridge: that is left for after the solve.
  if (q[3] > -1e29f && o[3] > -1e29f && dot(out, x) >= q[3] && dot(out_, from) >= o[3] && dot(out, out_) > .5f) return false;
  return barred(w, i, from, x);
}
// The first corner of the edge in a that also belongs to b, if any.
HAIR_FN int sharedEdge(const THERE World &w, int a, int b) {
  int mask = 0;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
    if (w.tri[3 * a + i] == w.tri[3 * b + j]) mask |= 1 << i;
  return mask == 3 ? 0 : mask == 6 ? 1 : mask == 5 ? 2 : -1;
}
// The wall a hair crossed can belong to a different surface than the
// closest one. Its contact must move with that wall and release the old grip.
HAIR_FN void onWall(const THERE World &w, int hair, int j, int i, HERE const Wall &g, F3 out, float plane, bool ridge) {
  THERE float *q = w.place + TOUCH * i;
  int t = g.entry >> 1;
  if (ridge || q[3] < -1e29f || q[15] != t) {
    // The crest, rather than either crossing, is the material support.
    F3 on = ridge ? (g.on + g.off) * .5f : g.on;
    // An oblique crossing has its midpoint off the crest. Use the
    // shared material edge for both translation and rotation.
    int edge = ridge ? sharedEdge(w, t, g.exit) : -1;
    if (edge >= 0) {
      F3 a = corner_(w, t, edge), d = corner_(w, t, (edge + 1) % 3) - a;
      on = a + d * least(1.f, most(0.f, dot(on - a, d) / (dot(d, d) + 1e-30f)));
      plane = dot(out, a);
    } else if (ridge) on = on + out * (plane - dot(on, out));
    F3 at = nearest(on, corner_(w, t, 0), corner_(w, t, 1), corner_(w, t, 2));
    F3 o = get(w.old, w, hair, j - 1) * (1 - q[10]) + get(w.old, w, hair, j) * q[10];
    int other = edge >= 0 ? g.exit : -1;
    F3 anchor = anchorAt(w, t, o, on, travel(w, t, at), edge >= 0 ? edge : 0, other);
    const THERE float *grip = w.grip + 4 * i;
    if (ridge && q[3] > -1e29f && grip[3] >= 0 && neighbours(w, (int)grip[3], t)) {
      F3 u = {grip[0], grip[1], grip[2]};
      int prior = (int)grip[3];
      if (edge >= 0 && (prior == t || prior == other)) u = u + rotationShift(w, t, u, edge, other);
      else u = u + rotationShift(w, prior, u);
      anchor = anchor - (u - out * dot(out, u));
    }
    q[6] = anchor.x, q[7] = anchor.y, q[8] = anchor.z, q[15] = (float)t;
  }
  q[0] = out.x, q[1] = out.y, q[2] = out.z, q[3] = plane, q[4] = -w.reach;
}
// Place the support at the crest. If a sample separates the two hits,
// pair them only when their triangles share the edge.
HAIR_FN bool overRidge(const THERE World &w, int hair, int i, int last, F3 approach, HERE Wall &g) {
  F3 both = g.normal + g.away;
  float size = dot(both, both);
  if (size <= .25f) return false;
  int edge = sharedEdge(w, g.exit, g.entry >> 1);
  if (i != last && edge < 0) return false;
  // For inward normals, the underside is the intersection of the two
  // positive half spaces. Test the side immediately before entry. Only
  // for a hit on the shared edge does this depend on the approach.
  if (edge >= 0 && (w.rim[g.entry >> 1] & 8) && dot(g.normal, corner_(w, g.exit, (edge + 2) % 3) - g.on) > 0) {
    F3 a = corner_(w, g.exit, edge);
    float side = dot(g.away, g.on - a);
    // Reconstructing the hit can put it a few ulps beyond the edge.
    F3 leg = approach - g.on;
    if (side * side <= 1e-12f * dot(leg, leg)) side = dot(g.away, approach - a);
    if (side < 0) both = both * -1.f, g.normal = g.normal * -1.f;
  }
  both = both * (1 / root(size));
  F3 middle = (g.on + g.off) * .5f;
  float up = dot(g.normal, g.on - middle) / most(dot(g.normal, both), .1f);
  // Within one segment, express both hits in the entry interval's
  // coordinates. At a joint the intervals can have different lengths
  // and directions, so put the support on the joint itself.
  int j = w.of[2 * i + 1];
  if (j == w.of[2 * last + 1]) {
    float shift = (.5f * (g.in + g.out) - (i == last ? 1.f : .5f)) / (w.touchN[place(w, hair, j)] - (j == 1));
    w.place[TOUCH * i + 10] += shift;
  }
  onWall(w, hair, j, i, g, both, dot(both, middle) + up, true);
  return true;
}
// Then along each hair with a wall in its way: the plane of every place comes to the side that the hair comes from.
HAIR_FN void side(const THERE World &w, int hair) {
  if (w.at0 == 0) w.mark[hair] &= BLOCKED;
  if (!(w.mark[hair] & BLOCKED)) return;
  w.mark[hair] &= ~BLOCKED;
  int n = w.count[hair], first = w.touch[place(w, hair, 1)], last = place(w, hair, n - 1), end = w.touch[last] + w.touchN[last];
  F3 from = above(w, hair, true), approach = from, under = {0, 0, 0}, in = under;
  Wall g;
  bool wrong = false, keepGrip = false; // on the wrong side of the entry face
  int entered = -1;
  for (int i = first; i < end; i++) {
    THERE float *q = w.place + TOUCH * i;
    int j = w.of[2 * i + 1];
    F3 x = w.middle + back(w.facing, F3{q[12], q[13], q[14]}), out = {q[0], q[1], q[2]};
    bool there = q[3] > -1e29f, inside = there && dot(out, x) < q[3];
    F3 way = x - from;
    float half = .5f * root(dot(way, way));
    bool a = !(q[4] > 0), b = i > first && !(q[4 - TOUCH] > 0), known = (!a || q[11] > half) && (!b || q[11 - TOUCH] > half);
    const THERE float *list = w.near + NEAR * i;
    bool pair = false;
    if (i > first && !wrong && (a || b) && (known ? wall(w, from, x, a ? list : list - NEAR, a && b ? list - NEAR : 0, g) : wall(w, from, x, true, g))) {
      // pierce() widens triangles to seal cracks. Just above a convex
      // edge the two margins can be hit exit first. The crest still
      // supports the hair, but the tail is outside the body.
      if (g.out > 1 && !inside) {
        // The sample itself can split the margins. Look back one more
        // interval only along the same straight segment, never round a joint.
        crossing(w, from, x, 0.f, true, g);
        if (g.out > 1 && i > w.touch[place(w, hair, j)] + (j == 1))
          crossing(w, from, x, -1.f, true, g);
        if (g.out < g.in) {
          int edge = sharedEdge(w, g.exit, g.entry >> 1);
          if (edge < 0 || dot(g.normal, corner_(w, g.exit, (edge + 2) % 3) - g.on) >= 0) g.out = 2;
        }
      }
      wrong = true, entered = i, approach = from, pair = g.out <= 1;
      // Remember the nearest surface before onWall can replace it.
      // Only the solid we crossed can support this sample on its own.
      int rim = w.rim[g.entry >> 1];
      keepGrip = there && !(rim & 8) && (w.rim[(int)q[15]] >> 4) == (rim >> 4);
      // Keep the entry plane apart from the next crossing. Reading it
      // back from g changes which product CUDA rounds first in the dot
      // products below. A small change here can release a resting lock.
      under = g.normal, in = g.on;
    }
    else if (wrong && !inside) {
      g.out = 2;
      crossing(w, from, x, 0.f, true, g);
      if (g.out <= 1 && dot(under + g.away, under + g.away) > .25f) {
        pair = i == entered + 1 && !keepGrip;
        wrong = false;
      }
    }
    if (pair && overRidge(w, hair, entered, i, approach, g)) wrong = false;
    if (wrong) {
      if (dot(under, x - in) > 0) wrong = false; // out again on its own side
      else if (!inside || dot(out, under) < .3f) onWall(w, hair, j, i, g, under, dot(under, in), false);
    }
    if (i > first) from = x; // the first is the root
  }
}

// A guide can start in another solid and have no entry at all. Count oriented
// crossings straight up from the root. Give a shared edge to just one triangle.
HAIR_FN bool leftOf(F3 a, F3 b, double area) {
  return area > 0 || (area == 0 && (a.y < b.y || (a.y == b.y && a.x < b.x)));
}
HAIR_FN bool wound(const THERE World &w, F3 x, int own, F3 lifted) {
  if (!w.bodies) return false;
  F3 y = (local(w, x) - w.blow) * (1 / w.bdx);
  if (!(y.x >= 0 && y.y >= 0 && y.x < w.bx && y.y < w.by)) return false;
  int bin = (int)y.x + w.bx * ((int)y.y + w.by * w.bz), depth = 0;
  for (int i = w.binFirst[bin]; i < w.binFirst[bin + 1]; i++) {
    int t = w.binTri[i];
    // Only lift it off its own scalp. The lift could itself leave another solid.
    F3 p = own >= 0 && (own >> 1) == (w.rim[t] >> 4) ? lifted : x;
    F3 a = w.facing * (corner_(w, t, 0) - p), b = w.facing * (corner_(w, t, 1) - p), c = w.facing * (corner_(w, t, 2) - p);
    // Exact products of float coordinates keep opposite edges opposite even with fused multiply-add.
    double u = double(b.x) * c.y - double(b.y) * c.x, v = double(c.x) * a.y - double(c.y) * a.x, z = double(a.x) * b.y - double(a.y) * b.x;
    bool front = leftOf(b, c, u);
    if (front != leftOf(c, a, v) || front != leftOf(a, b, z)) continue;
    double height = u * a.z + v * b.z + z * c.z;
    if (front ? height > 0 : height < 0) depth += front ? 1 : -1;
  }
  return depth > 0;
}
HAIR_FN bool buried(const THERE World &w, int hair, F3 lifted) {
  return wound(w, get(w.x, w, hair, 0), w.own[hair], lifted);
}
HAIR_FN int insidePoints(const THERE World &w, int hair) {
  if (!w.bodies) return 0;
  int in = 0;
  for (int j = 1; j < w.count[hair]; j++) {
    F3 x = get(w.x, w, hair, j);
    // Open sheets have a contact side. For solids, a point can be
    // well inside even when the nearest face lies beyond the bins.
    Skin s;
    if (wound(w, x, -1, x) ||
        (skin(w, x, get(w.old, w, hair, j), w.own[hair], s, 0, 0, 0) && (w.rim[s.face] & 8) && s.far < 0)) in++;
  }
  return in;
}
HAIR_FN bool outside(const THERE World &w, int hair) { // all of it
  F3 a = above(w, hair, false);
  if (buried(w, hair, a)) return false;
  Wall g;
  for (int j = 1; j < w.count[hair]; j++) {
    F3 b = get(w.x, w, hair, j);
    if (wall(w, a, b, false, g)) return false;
    a = b;
  }
  return true;
}
// What a segment could meet, however it turns about its beginning: numbers of triangles, or -1 if they are too many for the list.
struct Around { int count; int tri[AROUND]; };
HAIR_FN void around_(const THERE World &w, F3 a, float len, HERE Around &q) {
  q.count = 0;
  F3 y = (local(w, a) - w.blow) * (1 / w.bdx);
  if (len > w.bdx) { q.count = -1; return; }
  if (!w.bodies || !(y.x >= 0 && y.y >= 0 && y.z >= 0 && y.x < w.bx && y.y < w.by && y.z < w.bz)) return;
  int c = (int)y.x + w.bx * ((int)y.y + w.by * (int)y.z);
  // One thread of a card waits long for each triangle: it asks for eight at a time.
  for (int i = w.binFirst[c], end = w.binFirst[c + 1]; i < end; i += 8) {
    int t[8];
    F3 p[24];
    UNROLL for (int k = 0; k < 8; k++) t[k] = w.binTri[i + k < end ? i + k : i];
    UNROLL for (int k = 0; k < 24; k++) p[k] = corner_(w, t[k / 3], k % 3) - a;
    UNROLL for (int k = 0; k < 8; k++) {
      F3 m = (p[3 * k] + p[3 * k + 1] + p[3 * k + 2]) * (1 / 3.f), d = p[3 * k] - m, e = p[3 * k + 1] - m, f = p[3 * k + 2] - m;
      float far = most(dot(d, d), most(dot(e, e), dot(f, f))), near = root(dot(m, m)) - len;
      if (i + k >= end || (near > 0 && near * near > far)) continue;
      if (q.count == AROUND) { q.count = -1; return; }
      q.tri[q.count++] = t[k];
    }
  }
}
HAIR_FN bool wall(const THERE World &w, F3 a, F3 b, HERE const Around &some, HERE Wall &q) {
  if (some.count < 0) return wall(w, a, b, false, q);
  q.in = q.out = 2;
  for (int k = 0; k < some.count; k++) pierce(w, a, b - a, some.tri[k], 0.f, false, q);
  return q.in <= 1;
}
// Orient a crease independently of face order. At 45 degrees a few
// ulps can exchange the largest components. Prefer X, then Y, then Z.
HAIR_FN F3 orientCrease(F3 edge) {
  edge = towards(edge);
  float x = edge.x * edge.x, y = edge.y * edge.y, z = edge.z * edge.z;
  float largest = most(x, most(y, z));
  float axis = x + 1e-6f >= largest ? edge.x : y + 1e-6f >= largest ? edge.y : edge.z;
  return axis < 0 ? edge * -1.f : edge;
}
// A segment of length `len` from a, whose way begins at `from`, wants to go along d and would go in. The direction next to it that stays outside, a hair's
// breadth above what it meets. free: where there may be room if no way is found, one after the other. Returns whether there is one.
HAIR_FN bool aside(const THERE World &w, F3 from, F3 a, float len, HERE const F3 *free, int frees, HERE F3 &d) {
  Wall g;
  F3 walls[WALLS + 3], d0 = d;
  bool crease = false;
  float rise[WALLS]; // how steep it has to go away from each, or may at most go towards it
  Around some;
  around_(w, from, len * 1.05f, some);
  for (int again = 0; wall(w, from, a + d * len, some, g);) {
    if (again == WALLS) {
      // Alternating projections can stay in the plane of the two
      // normals forever. A free pivot has no scalp normal. Use the
      // planes that actually blocked it to find the crease.
      int planes = WALLS;
      walls[planes++] = g.normal;
      F3 clear = {};
      for (int i = 0; i < frees; i++) {
        F3 u = free[i];
        if (dot(u, u) < .5f) continue;
        if (!wall(w, from, a + u * len, some, g)) { clear = u; break; }
        if (i == frees - 1) { // root normal and the wall blocking it
          walls[planes++] = u;
          walls[planes++] = g.normal;
        }
      }
      if (dot(clear, clear) < .5f) {
        float best = -2;
        // Projections often revisit a wall. Test each ordered pair of
        // normals once, in its original order so ties still break the same way.
        int previous[WALLS + 3];
        for (int i = 0; i < planes; i++) {
          previous[i] = -1;
          for (int j = 0; j < i; j++)
            if (walls[i].x == walls[j].x && walls[i].y == walls[j].y && walls[i].z == walls[j].z) previous[i] = j;
        }
        // A short lip can be the first hit without bounding the exit.
        for (int i = 1; i < planes; i++) for (int j = 0; j < i; j++) {
          if (previous[j] >= 0 || previous[i] >= j) continue;
          F3 edge = cross(walls[j], walls[i]);
          if (dot(edge, edge) < 1e-8f) continue;
          edge = orientCrease(edge);
          for (int side = 0; side < 2; side++) {
            float score = dot(d0, edge);
            // At right angles a few ulps in a normal can favour the
            // opposite end. Keep the canonical direction on a tie.
            if (score * score < 1e-12f) score = 0;
            if (score > best) {
              // A crease tangent to the scalp ends exactly on it.
              // Give the tip the same lift as the start of the path.
              F3 lift = from - a, trial = edge;
              float up = dot(edge, lift);
              if (up * up < 1e-12f * dot(lift, lift)) trial = towards(edge * len + lift);
              if (!wall(w, from, a + trial * len, some, g)) best = score, clear = trial;
            }
            edge = edge * -1.f;
          }
        }
      }
      if (dot(clear, clear) < .5f) return false;
      d = clear;
      crease = true;
      break;
    }
    // A straight segment can graze a convex ridge with both ends
    // outside. Try its supporting plane through the start and ridge
    // before extrapolating the entry face all the way to the tip.
    // The plane is valid for a single unobstructed graze. A lifted
    // root has a different pivot, and in a crease all walls matter.
    if (!again && dot(from - a, from - a) == 0) {
      crossing(w, a, a + d * len, g.in, true, g);
      if (g.out <= 1 && dot(g.normal + g.away, g.normal + g.away) > .25f) {
        float in = dot(g.normal, a - g.on), out = dot(g.away, g.off - a);
        F3 normal = towards(g.normal * out + g.away * in);
        F3 side = d - normal * dot(normal, d);
        float up = .02f * w.gap / len;
        // Check the projection before normalising it. Only a graze
        // retains nearly the whole direction. On a head-on hit the
        // tangent can reverse across zero, so use the entry face below.
        if (in > 0 && out > 0 && up < 1 && dot(side, side) > .99f) {
          F3 trial = towards(side) * root(1 - up * up) + normal * up;
          Wall check;
          if (!wall(w, a, a + trial * len, some, check)) { d = trial; return true; }
        }
      }
    }
    // The end goes as far as the face, a little higher each time, for hollows.
    walls[again] = g.normal, rise[again] = least((.02f * w.gap * (1 << (again / 2)) - dot(g.normal, a - g.on)) / len, .98f), again++;
    // Between two faces it can only go along both: to each in turn, until all are content.
    for (int more = 0, content = 0; more < 60 && content < again; more++) {
      int k = more % again;
      float up = dot(d, walls[k]);
      if (up >= rise[k] - 1e-5f) { content++; continue; }
      content = 0;
      F3 side = d - walls[k] * up;
      float size = root(dot(side, side));
      if (size < 1e-3f) { // straight at it: any way
        side = cross(walls[k], walls[k].x * walls[k].x < .5f ? F3{1, 0, 0} : F3{0, 1, 0}), size = root(dot(side, side));
      }
      d = side * (root(1 - rise[k] * rise[k]) / size) + walls[k] * rise[k];
    }
  }
  // An infinite plane can lift the tip far past the edge, even when
  // there is no exit hit (open rim or overlapping triangle margins).
  F3 lift = (d - d0) * len;
  if (crease || (dot(from - a, from - a) == 0 && dot(lift, lift) > w.gap * w.gap)) {
    float in = 0, out = 1;
    for (int e = 0; e < 7; e++) {
      float half = .5f * (in + out);
      F3 trial = towards(d0 * (1 - half) + d * half);
      // Opposite directions cancel at the midpoint. A zero-length segment is not a clear path.
      (dot(trial, trial) < .5f || wall(w, from, a + trial * len, some, g) ? in : out) = half;
    }
    d = towards(d0 * (1 - out) + d * out);
  }
  return true;
}
HAIR_FN bool blocked(const THERE World &w, int hair, int j, F3 from, F3 a, F3 b) { // the way of segment j, by its touch places
  int p = place(w, hair, j), first = w.touch[p], count = w.touchN[p];
  F3 end = from;
  for (int k = j == 1; k < count; k++) {
    float t = share_of(j, k, count);
    F3 x = a * (1 - t) + b * t;
    if (barred(w, first + k, end, x)) return true;
    end = x;
  }
  return false;
}
HAIR_FN Q4<float> bring(F3 a, F3 b) { // the shortest turn from one direction to another
  F3 c = cross(a, b);
  float cosine = dot(a, b), scalar = 1 + cosine;
  if (scalar < 1e-4f) { // Back along a straight segment. 1 + cos loses precision, and at a half turn any perpendicular axis works.
    scalar = dot(c, c) / (1 - cosine);
    if (scalar < 1e-14f) c = cross(a, a.x * a.x < .5f ? F3{1, 0, 0} : F3{0, 1, 0});
  }
  return unit(Q4<float>{c.x, c.y, c.z, scalar});
}
HAIR_FN Q4<float> get4(const THERE float *p, const THERE World &w, int r, int l) { return {p[r * 4 * w.lanes + l], p[(r * 4 + 1) * w.lanes + l], p[(r * 4 + 2) * w.lanes + l], p[(r * 4 + 3) * w.lanes + l]}; }
HAIR_FN void put4(THERE float *p, const THERE World &w, int r, int l, Q4<float> q) { p[r * 4 * w.lanes + l] = q.x, p[(r * 4 + 1) * w.lanes + l] = q.y, p[(r * 4 + 2) * w.lanes + l] = q.z, p[(r * 4 + 3) * w.lanes + l] = q.w; }

// Where the way that a hair leaves its root would lead into skin, because that folds or is rounder than the hair's first segment is short, its root leans aside
// for as long as that lasts: a clamp that holds it into a wall would be fought by `guard` for ever.
HAIR_FN void lean(const THERE World &w, int hair, F3 from) {
  int b = hair / w.lanes, l = hair % w.lanes, r = w.off[b];
  Q4<float> by = get4(w.lean, w, b, l), now = conj(by) * get4(w.q, w, r, l), to = {0, 0, 0, 1};
  F3 a = get(w.x, w, hair, 0), d0 = along(now), d = d0, up = towards(from - a);
  float len = w.length[place(w, hair, 1)];
  if (blocked(w, hair, 1, from, a, a + d * len)) to = aside(w, from, a, len, &up, 1, d) ? bring(d0, d) : by;
  put4(w.lean, w, b, l, to);
}

// Near a joint, rotating the outgoing link clear of a ridge can swing
// its tip a long way. Try lifting the joint instead, rotating the link
// before it onto the plane through the ridge parallel to the outgoing link.
HAIR_FN bool liftJoint(const THERE World &w, int hair, int j, F3 a, F3 b, F3 correction, HERE F3 &tip) {
  float cost = dot(correction, correction);
  Wall g;
  if (cost <= w.gap * w.gap || !wall(w, a, b, true, g) || g.out > 1 ||
      dot(g.normal + g.away, g.normal + g.away) <= .25f) return false;
  F3 d = b - a, p = get(w.x, w, hair, j - 2);
  // Combine the two face equations with weights that cancel along d.
  F3 enter = g.normal * dot(d, g.away), leave = g.away * -dot(d, g.normal);
  float scale = 1 / root(dot(enter + leave, enter + leave) + 1e-30f);
  F3 n = (enter + leave) * scale;
  float len = w.length[place(w, hair, j - 1)];
  float up = ((dot(g.on - p, enter) + dot(g.off - p, leave)) * scale + w.gap) / len;
  F3 side = towards(a - p - n * dot(a - p, n));
  if (up * up >= 1 || dot(side, side) < .99f) return false;
  int row = w.off[hair / w.lanes] + j - 1, l = hair % w.lanes;
  Q4<float> q = get4(w.q, w, row, l);
  q = unit(bring(along(q), side * root(1 - up * up) + n * up) * q);
  F3 at = p + along(q) * len, lift = at - a;
  if (2 * dot(lift, lift) >= cost || wall(w, j == 2 ? above(w, hair, true) : p, at, false, g) ||
      wall(w, at, at + d, false, g)) return false;
  put4(w.q, w, row, l, q);
  put(w.x, w, hair, j - 1, at);
  tip = at + d;
  return true;
}

// After the solve, for the hairs with a wall in their way: from the root on each segment that would go in is turned, no further than
// it takes to stay outside, and what comes after it moves along. Lengths stay as they are. Returns the number of turns and marks a hair with no way round.
// Speeds stay those of the solve: hair that is put beside a wall isn't thrown off it.
HAIR_FN int guard(const THERE World &w, int hair) {
  bool inside = w.bodies && buried(w, hair, above(w, hair, true));
  if (inside) w.mark[hair] |= CAUGHT;
  bool hit = w.mark[hair] & BLOCKED;
  bool leans = w.lean[(hair / w.lanes * 4 + 3) * w.lanes + hair % w.lanes] < 1;
  if (!w.law[hair].rootCondition && w.clear[hair] > 0 && (leans || hit)) lean(w, hair, above(w, hair, true));
  if (!hit) { if (!inside) w.clear[hair] = 1; return 0; }
  w.mark[hair] &= ~BLOCKED;
  if (!(w.clear[hair] > 0)) { w.mark[hair] |= CAUGHT; return 0; } // it comes out as it does by itself
  int n = w.count[hair], lastTurn = -1, turns = 0, l = hair % w.lanes, first = w.off[hair / w.lanes];
  F3 a = get(w.x, w, hair, 0), from = above(w, hair, true);
  for (int j = 1; j < n; j++) {
    float len = w.length[place(w, hair, j)];
    F3 b = turns ? a + along(get4(w.q, w, first + j, l)) * len : get(w.x, w, hair, j);
    if (blocked(w, hair, j, from, a, b)) {
      // When a joint has run into a crease, turning at that joint alone
      // folds the hair back on itself. Bend from further up the hair until
      // the obstructed length can pass the wall without doubling back.
      float span = 0;
      int chosen = 0, fixed = w.law[hair].rootCondition == 3 ? 1 : 0;
      F3 best = {};
      for (int k = j; k > fixed; k--) {
        span += w.length[place(w, hair, k)];
        F3 p = get(w.x, w, hair, k - 1), start = k == 1 ? above(w, hair, true) : p;
        F3 u = along(get4(w.q, w, first + k - 1, l));
        F3 d = towards(b - p);
        if (dot(d, d) < .5f) d = u;
        F3 before = get(w.old, w, hair, j) - get(w.old, w, hair, k - 1);
        F3 free[2] = {towards(back(w.facing, w.facing0 * before)), towards(start - p)};
        // A strand already doubled back can graze a wall on the way
        // back. Keep that bend if the exit still follows the segment.
        bool folded = k == j && dot(u, d) < 0;
        if (aside(w, start, p, span, free, 2, d) && (k == 1 || dot(u, d) >= 0 || (folded && dot(d, b - p) > 0))) {
          if (chosen) {
            // Both segments hit. The first correction can place the
            // pivot right at the lip. Check the displacement of both
            // points before swinging the second about that pivot.
            F3 single = a + best * len - b;
            F3 joint = p + d * w.length[place(w, hair, k)] - a;
            F3 tip = p + d * span - b;
            if (dot(single, single) <= dot(joint, joint) + dot(tip, tip)) break;
          }
          chosen = k, best = d;
          if (k < j || lastTurn != j - 1) break;
        } else if (chosen) break;
      }
      if (chosen == j && j > fixed + 1 && liftJoint(w, hair, j, a, b, a + best * len - b, b)) {
        turns++, lastTurn = j - 1;
      } else if (chosen) {
        F3 p = get(w.x, w, hair, chosen - 1);
        for (int i = chosen; i <= j; i++) {
          int row = first + i;
          Q4<float> q = get4(w.q, w, row, l);
          q = unit(bring(along(q), best) * q);
          put4(w.q, w, row, l, q), p = p + along(q) * w.length[place(w, hair, i)];
          if (i < j) put(w.x, w, hair, i, p);
          turns++;
        }
        b = p;
        lastTurn = j;
      } else w.mark[hair] |= CAUGHT;
    }
    if (turns) put(w.x, w, hair, j, b);
    a = from = b;
  }
  return turns;
}

// Integrate relative slip up to the Coulomb limit. Keep the spring load
// from the completed step. The new step can change the slip in each sweep.
// A spring of m/(2h)^2 can exchange momentum over two steps.
HAIR_FN void fibreLoad(const THERE World &w, int hair, int j, F3 slip, float limit, F3 force, float slow) {
  int p = place(w, hair, j);
  F3 load = back(w.facing, w.facing0 * get(w.shear, w, hair, j));
  float rate = .25f / w.h;
  F3 change = slip * rate;
  load = load + change;
  load = load * least(1.f, limit / root(dot(load, load) + 1e-35f));
  put(w.shear, w, hair, j, load);
  F3 trial = load + change;
  put4(w.trial, w, w.off[hair / w.lanes] + j, hair % w.lanes, {trial.x, trial.y, trial.z, limit});
  put(w.slope, w, hair, j, get(w.slope, w, hair, j) + force);
  w.slow[p] += slow;
}

// What the hair meets there of other hairs and air: a slope and a resistance at each point.
HAIR_FN void meet(const THERE World &w, int hair) {
  int n = w.count[hair];
  F3 a = get(w.x, w, hair, 0), va = get(w.v, w, hair, 0), wa = w.wind + get(w.breeze, w, hair, 0);
  F3 fa = {0, 0, 0}, slipA = fa;
  float ka = 0, limitA = 0;
  for (int j = 1; j < n; j++) {
    F3 b = get(w.x, w, hair, j), vb = get(w.v, w, hair, j), wb = w.wind + get(w.breeze, w, hair, j), fb = {0, 0, 0};
    F3 slipB = {0, 0, 0};
    float kb = 0, limitB = 0;
    int p = place(w, hair, j), many = w.spots[p];
    float m = w.weight[p] / many;
    for (int k = 0; k < many; k++) {
      float t = (k + .5f) / many, f[3];
      F3 x = a * (1 - t) + b * t, v = va * (1 - t) + vb * t, go = {0, 0, 0}, mean = v;
      float phi = 0, over = 0;
      int c;
      if (eight(w, x, &c, f)) {
        mean = {0, 0, 0};
        for (int e = 0; e < 8; e++) {
          const THERE float *q = w.cell + CELL * (c + corner(w, e));
          float s = share(f, e);
          go = go + F3{q[0], q[1], q[2]} * s, mean = mean + F3{q[3], q[4], q[5]} * s, phi += q[6] * s, over += q[7] * s;
        }
      }
      // Drag is relative to the air. Only friction is relative to the other hairs: a lock moving as one still feels drag.
      F3 wind = wa * (1 - t) + wb * t, r = v - mean;
      float limit = w.law[hair].rub * (over / w.dx + w.law[hair].cling * least(phi / .01f, 1.f));
      float ma = m * (1 - t), mb = m * t;
      slipA = slipA + r * ma, slipB = slipB + r * mb;
      limitA += limit * ma, limitB += limit * mb;
      F3 g = (go + wind * w.law[hair].air) * m;
      fa = fa + g * (1 - t), fb = fb + g * t, ka += m * w.law[hair].air * (1 - t), kb += m * w.law[hair].air * t;
    }
    if (j > 1 || w.law[hair].rootCondition == 1) fibreLoad(w, hair, j - 1, slipA, limitA, fa, ka);
    slipA = slipB, limitA = limitB;
    a = b, va = vb, wa = wb, fa = fb, ka = kb;
  }
  fibreLoad(w, hair, n - 1, slipA, limitA, fa, ka);
}

// Spring gradient at the current iterate. Under compression only the axial
// part of the tangent is positive. A stitch has zero push.
HAIR_FN void springs(const THERE World &w, int p, F3 x, F3 old, HERE F3 &f, HERE S3<float> &K) {
  if (!w.spring) return;
  for (int i = w.springFirst[p]; i < w.springFirst[p+1]; i++) {
    const THERE float *s = w.spring + 10*i;
    if (w.at1 >= s[9]) continue;
    F3 from = {s[3], s[4], s[5]}, to = {s[6], s[7], s[8]};
    F3 d = from + (to - from) * w.at1 - x;
    float length = root(dot(d, d)), gap = length - s[2], k = gap < 0 ? s[1] : s[0];
    if (!s[2]) {
      f = f + d * k;
      K = K + same(k);
    } else if (k > 0) {
      // Continue the previous direction at coincidence. As for cloth
      // struts, a link born collapsed pushes the free point along +X.
      F3 axis = length > 0 ? d : from + (to - from) * w.at0 - old;
      float span = root(dot(axis, axis));
      F3 n = span > 0 ? axis * (1.f / span) : F3{-1, 0, 0};
      float across = length > 0 ? most(0.f, k * (gap / length)) : 0.f;
      f = f + n * (k * gap);
      K = K + same(across) + outer(n, k - across);
    }
  }
}

HAIR_FN void pointLoad(const THERE World &w, int hair, int j, F3 x, F3 old, HERE F3 &f, HERE S3<float> &K) {
  int p = place(w, hair, j), l = hair % w.lanes;
  float per = 1 / (w.h * w.h);
  float slow = w.slow[p] / w.h;
  F3 previous = get(w.v, w, hair, j) * w.h;
  F3 moved = x - old, change = moved - previous;
  if (w.law[hair].rootCondition == 1) {
    // As in finish(), a free rod can change velocity by less than
    // one position ulp. Its target is relative to the current iterate.
    change = (w.gravity + get(w.field, w, hair, j)) * (w.h * w.h) - get(w.target, w, hair, j);
    moved = previous + change;
  }
  f = get(w.slope, w, hair, j) - moved * slow;
  // Include the change in velocity before projecting the spring onto
  // the friction ball. Keep the air and groom forces outside that limit.
  Q4<float> q0 = get4(w.trial, w, w.off[hair / w.lanes] + j, l);
  float k0 = .25f * w.mass[p] * per;
  F3 load = F3{q0.x, q0.y, q0.z} + change * k0;
  float fraction = least(1.f, q0.w / root(dot(load, load) + 1e-35f));
  f = f - load * fraction;
  K = same(slow + k0 * fraction);
  springs(w, p, x, old, f, K);
}

// The forces of all that at x, before each sweep.
HAIR_FN void weigh(const THERE World &w, int hair) {
  int n = w.count[hair], l = hair % w.lanes;
  F3 a = get(w.x, w, hair, 0), fa = {0, 0, 0};
  S3<float> Ka = same(0.f);
  const float per = 1 / (w.h * w.h), out_ = w.h * 1.f; // hair that starts inside comes out at 1 m/s
  if (w.law[hair].rootCondition == 1) {
    pointLoad(w, hair, 0, a, get(w.old, w, hair, 0), fa, Ka);
  }
  for (int j = 1; j < n; j++) {
    F3 b = get(w.x, w, hair, j), ob = get(w.old, w, hair, j);
    int p = place(w, hair, j), first = w.touch[p], count = w.touchN[p];
    F3 fb;
    S3<float> Kb;
    pointLoad(w, hair, j, b, ob, fb, Kb);
    float firm = 40 * w.weight[p] / (j == 1 ? count - 1 : count) * per;
    for (int k = 0; k < count; k++) {
      const THERE float *q = w.place + TOUCH * (first + k);
      if (q[3] < -1e29f) continue;
      float t = q[10];
      F3 out = {q[0], q[1], q[2]}, x = a * (1 - t) + b * t;
      F3 was = {q[6], q[7], q[8]}, u = x - was; // u: its way over the body
      float deep = least(q[5], dot(out, was) - q[3] + out_) - (dot(out, x) - q[3]);
      if (deep <= 0) continue;
      float N = firm * deep, kn = firm;
      u = u - out * dot(out, u);
      float kt = least(firm, w.law[hair].grips * N / (root(dot(u, u)) + 1e-9f));
      F3 f = out * N - u * kt;
      S3<float> K = same(kt) + outer(out, kn - kt);
      fa = fa + f * (1 - t), fb = fb + f * t, Ka = Ka + K * (1 - t), Kb = Kb + K * t;
    }
    if (j > 1 || w.law[hair].rootCondition == 1) putAll(w, hair, j - 1, l, fa, Ka);
    a = b, fa = fb, Ka = Kb;
  }
  putAll(w, hair, n - 1, l, fa, Ka);
}
} // namespace hair
