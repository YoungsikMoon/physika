// SPDX-License-Identifier: MIT OR Apache-2.0
// The small contact checks use the same operations on all three devices.
// Each has one guide. Return measurements in the otherwise unused work rows.
HAIR_FN void plateStep(const THERE World &w) {
  pose(w, 0);
  touch(w, 0);
  w.work[0] = w.place[6], w.work[1] = w.place[7];
  // Off the axis a relaxed spring starts at (r,0). The plate takes
  // that material point to (0,r) while the guide stays at (r,0).
  w.x[0] = w.place[6] = .0001f, w.place[7] = 0;
  touch(w, 0);
  w.work[2] = w.place[6], w.work[3] = w.place[7];
}

HAIR_FN void ridgeStep(const THERE World &w) {
  pose(w, 0), pose(w, 1), side(w, 0);
  THERE float *end = w.place + TOUCH;
  w.work[0] = end[10], w.work[1] = end[6], w.work[2] = end[7];
  // A 50 um spring along the ridge turns from x into y. The tip finds
  // the exit facet first. Returning to the ridge must keep the load.
  end[2] = 1, end[3] = .001f, end[4] = 0, end[5] = .001f;
  end[6] = -.00005f, end[7] = 0, end[8] = 0;
  end[9] = end[11] = 1, end[10] = .5f, end[15] = 0;
  w.mark[0] = BLOCKED;
  touch(w, 1);
  w.work[3] = end[15], w.work[4] = end[7];
  side(w, 0);
  w.work[5] = end[15], w.work[6] = end[7];
}

HAIR_FN void marginStep(const THERE World &w) {
  for (int t = 0; t < w.bodies; t++) pose(w, t);
  for (int i = 0; i < w.touches; i++) {
    w.place[TOUCH*i + 3] = -1e30f;
    touch(w, i);
  }
  w.work[5] = w.place[TOUCH + 15];
  side(w, 0);
  THERE float *end = w.place + TOUCH*(w.touches - 1);
  w.work[0] = end[2], w.work[1] = end[0]*w.x[3] + end[2]*w.x[5] - end[3];
  THERE float *middle = w.place + TOUCH;
  w.work[2] = middle[2], w.work[3] = middle[2]*w.x[5] - middle[3], w.work[4] = middle[10];
}

// The shared edge stays put while the two faces move.
HAIR_FN void crestStep(const THERE World &w) {
  pose(w, 0), pose(w, 1);
  THERE float *end = w.place + TOUCH;
  end[2] = 1, end[3] = end[5] = .001f;
  end[9] = end[11] = 1, end[10] = .5f, end[15] = 0;
  w.mark[0] = BLOCKED;
  touch(w, 1);
  w.work[0] = end[15];
  side(w, 0);
  w.work[1] = end[15], w.work[2] = end[6], w.work[3] = end[7], w.work[4] = end[8];
  w.work[5] = end[10], w.work[6] = end[3];
}

HAIR_FN void finStep(const THERE World &w) {
  pose(w, 0), pose(w, 1);
  THERE float *end = w.place + TOUCH;
  // Cross a thin fin instead. Contact can no longer be shared between
  // these nearly opposite faces even though they meet along an edge.
  end[0] = 1, end[1] = end[2] = end[3] = end[4] = 0;
  end[6] = 0, end[7] = .00195f, end[8] = 0;
  end[10] = end[11] = end[15] = 1;
  w.mark[0] = BLOCKED;
  side(w, 0);
  w.work[0] = end[7], w.work[1] = end[15];
}

HAIR_FN void creaseStep(const THERE World &w) {
  F3 a = {}, d = {1,0,0}, up = towards(F3{1,0,-1});
  bool free = aside(w, a, a, .006f, &up, 1, d);
  // A blocked previous pose is a direction of travel, not a wall normal.
  F3 choices[] = {towards(F3{1,0,1}), up}, next = {1,0,0};
  bool again = aside(w, a, a, .006f, choices, 2, next);
  w.work[0] = free && again ? 1.f : 0.f;
  w.work[1] = d.x, w.work[2] = d.y, w.work[3] = d.z;
  w.work[4] = dot(next, d), w.work[5] = dot(d, d);
  // Either component of a diagonal crease can round up by one ulp.
  w.work[6] = least(orientCrease(F3{1,-1.0000001f,0}).x, orientCrease(F3{-1.0000001f,1,0}).x);
  // Y ties both X and Z but X falls short of Z. Prefer Y over Z.
  w.work[7] = orientCrease(F3{.5773497f,.57735035f,-.5773508f}).y;
}

HAIR_FN void grazingStep(const THERE World &w) {
  F3 a = {-.003f,0,-.00001f}, d = {1,0,0};
  Wall g;
  bool clear = aside(w, a, a, .006f, &d, 0, d) && !wall(w, a, a + d * .006f, false, g);
  w.work[0] = clear ? 1.f : 0.f;
  w.work[1] = d.z, w.work[2] = dot(d, d), w.work[3] = d.x;
}

HAIR_FN void wedgeStep(const THERE World &w) {
  F3 a = {w.work[0],0,w.work[1]}, d = towards(F3{w.work[2],0,w.work[3]});
  float length = w.work[4];
  Wall g;
  bool clear = aside(w, a, a, length, &d, 0, d) && !wall(w, a, a + d * length, false, g);
  w.work[0] = clear ? 1.f : 0.f;
  w.work[1] = d.x, w.work[2] = d.y, w.work[3] = d.z;
}

HAIR_FN void jointStep(const THERE World &w) {
  guard(w, 0);
  Wall g;
  F3 a = get(w.x, w, 0, 0), b = get(w.x, w, 0, 1), c = get(w.x, w, 0, 2);
  w.work[0] = c.z - w.old[8];
  w.work[1] = !(w.mark[0] & CAUGHT) && !wall(w, a, b, false, g) && !wall(w, b, c, false, g) ? 1.f : 0.f;
}

HAIR_FN void pileStep(const THERE World &w) {
  // Trial displacement from rest in a gust, then 2 s below the
  // friction limit and 32 substeps above it.
  meet(w, 0);
  if (w.law[0].rootCondition == 1) {
    // The same update at a world offset greater than its float precision.
    // Only the free rod's residual records the accepted displacement.
    w.old[0] = w.x[0] = w.old[3] = w.x[3] = 10000.f;
    w.target[0] = w.target[3] = -.1f * w.h;
    w.x[0] += .1f * w.h;
  }
  w.x[3] += .1f * w.h;
  weigh(w, 0);
  w.work[0] = -w.force[3];
  if (w.law[0].rootCondition == 1) { w.work[3] = -w.force[0]; return; }
  w.x[3] = w.old[3];
  float drift = 0;
  for (int i = 0; i < 800; i++) {
    w.slow[1] = w.slope[3] = 0;
    meet(w, 0);
    float load = i < 768 ? .3f : 1.2f;
    w.x[3] = w.old[3] + w.v[3] * w.h;
    weigh(w, 0);
    w.x[3] = w.old[3];
    w.v[3] += w.h * (load + w.force[3] / w.mass[1]);
    if (i >= 384 && i < 768) drift += w.v[3] * w.h;
  }
  w.work[1] = drift, w.work[2] = w.v[3];
}

HAIR_FN void translationStep(const THERE World &w) {
  lay(w, 0), settle(w, 62);
  w.work[0] = w.cell[62 * CELL + 3];
}

HAIR_FN void carryStep(const THERE World &w) {
  w.work[0] = momentum(w.sum) * SPEED * 4096;
  for (int i = 0; i < 2; i++) {
    THERE int *p = w.sum + 2 + 2 * i;
    // Start just short of a signed wrap, then cross it in each direction.
    for (int j = 0; j < 8; j++) momentum(p, i ? -.5f : .5f);
    w.work[1+i] = momentum(p);
  }
  countRound(w.tally);
}

#ifdef STAGE
STAGE(testPlate) { ITEM if (!item) plateStep(w); }
STAGE(testFin) { ITEM if (!item) finStep(w); }
STAGE(testRidge) { ITEM if (!item) ridgeStep(w); }
STAGE(testMargin) { ITEM if (!item) marginStep(w); }
STAGE(testCrest) { ITEM if (!item) crestStep(w); }
STAGE(testCrease) { ITEM if (!item) creaseStep(w); }
STAGE(testGrazing) { ITEM if (!item) grazingStep(w); }
STAGE(testWedge) { ITEM if (!item) wedgeStep(w); }
STAGE(testJoint) { ITEM if (!item) jointStep(w); }
STAGE(testPile) { ITEM if (!item) pileStep(w); }
STAGE(testTranslation) { ITEM if (!item) translationStep(w); }
STAGE(testCarry) { ITEM if (!item) carryStep(w); }
#endif
