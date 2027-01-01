// SPDX-License-Identifier: MIT OR Apache-2.0
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Geometry/EPAPenetrationDepth.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <physika/sweep.h>
#include <array>
#include <cstdio>
#include <random>

using namespace JPH;

// Both thin triangles contain the origin. The first edge improves
// squared distance by zero or one float step. Neither proves separation.
static bool stalled_edges() {
  for (float length : {100000.f, 2800.f}) {
    float x = length == 2800.f ? -.0001f : -1.f;
    TriangleConvexSupport triangle(Vec3::sAxisX(), Vec3(x, length, 0), Vec3(0, -length, 0));
    GJKClosestPoint gjk;
    Vec3 axis = Vec3::sAxisX(), a, b;
    if (gjk.GetClosestPoints(triangle, PointConvexSupport{Vec3::sZero()}, .0001f, Square(.005f),
                             axis, a, b) != 0) return false;
    Vec3 y[4], p[4], q[4];
    uint count;
    gjk.GetClosestPointsSimplex(y, p, q, count);
    if (count < 2) return false;
  }
  return true;
}

// A slender tetrahedron contains the origin, but the first perpendicular
// support point rounds back to an endpoint of the initial edge.
static bool extreme_contacts() {
  PointConvexSupport origin{Vec3::sZero()};
  Vec3 axis = Vec3::sAxisX(), a, b;
  std::array<Vec3, 4> vertices = {Vec3(1, 0, -.5f), Vec3(-1, 16384, -.5f),
                                  Vec3(0, -8192, .25f), Vec3(0, -8192, .75f)};
  PolygonConvexSupport hull(vertices);
  EPAPenetrationDepth epa;
  if (!epa.GetPenetrationDepth(hull, hull, 0.f, origin, AddConvexRadius(origin, 1.e-8f),
                               1.e-8f, .0001f, .0001f, axis, a, b)) return false;

  // Squaring the first support point overflows. No simplex is available for EPA.
  PointConvexSupport far_point{Vec3(2.e19f, 0, 0)};
  for (float reach : {.1f, 3.e19f}) {
    axis = Vec3::sAxisX();
    if (epa.GetPenetrationDepthStepGJK(far_point, reach, origin, 0.f, .0001f, axis, a, b)
        != EPAPenetrationDepth::EStatus::NotColliding) return false;
  }

  // The near end of the tilted capsule is 1.5 units from the sphere surface.
  RefConst<Shape> sphere = new SphereShape(.25f);
  RefConst<Shape> capsule = new CapsuleShape(16384.f, .25f);
  CollideShapeSettings settings;
  settings.mMaxSeparationDistance = 3;
  ClosestHitCollisionCollector<CollideShapeCollector> hit;
  Mat44 pose = Mat44::sRotationTranslation(Quat::sRotation(Vec3::sAxisZ(), -1.f / 8192), Vec3(0, 16384, 0));
  CollisionDispatch::sCollideShapeVsShape(sphere, capsule, Vec3::sOne(), Vec3::sOne(),
      Mat44::sIdentity(), pose, {}, {}, settings, hit);
  return hit.HadHit() && std::abs(hit.mHit.mPenetrationDepth + 1.5f) < .01f;
}

// At grazing contact a wrong normal selects the opposite face of a slab,
// or a side face between nearly level cubes. Both give the position solver
// a penetration comparable to the whole box instead of a fraction of a mm.
static bool pile_normals() {
  RefConst<Shape> cube = new BoxShape(Vec3::sReplicate(.05f), .0001f);
  RefConst<Shape> slab = new BoxShape(Vec3(3.427486f, .1f, 3.427486f), .0001f);
  CollideShapeSettings settings;
  settings.mMaxSeparationDistance = .005f;
  std::mt19937 rng(713);
  auto unit = [&] { return float(rng() >> 8) / 8388608.f - 1; };
  for (int i = 0; i < 4096; ++i) {
    float x = unit(), y = unit(), z = unit();
    Vec3 axis = Vec3(x, y, z).Normalized();
    float angle = unit() * JPH_PI;
    float tilt = unit() * .06f;
    float dx = unit(), dy = unit(), dz = unit();
    auto vertical = [&](const Shape *support, Quat q, Vec3 p) {
      ClosestHitCollisionCollector<CollideShapeCollector> hit;
      CollisionDispatch::sCollideShapeVsShape(cube, support, Vec3::sOne(), Vec3::sOne(),
          Mat44::sRotationTranslation(q, p), Mat44::sIdentity(), {}, {}, settings, hit);
      return hit.HadHit() && hit.mHit.mPenetrationAxis.Normalized().GetY() < -.99f;
    };
    Quat q = Quat::sRotation(axis, angle);
    float extent = (q.Conjugated() * Vec3::sAxisY()).Abs().Dot(Vec3::sReplicate(.05f));
    if (!vertical(slab, q, Vec3(3 * dx, .1f + extent + .0005f * dy, 3 * dz))) return false;
    q = Quat::sRotation(Vec3::sAxisY(), angle) * Quat::sRotation(axis, tilt);
    if (!vertical(cube, q, Vec3(.02f * dx, .1f + .002f * dy, .02f * dz))) return false;
  }
  return true;
}

int main() {
  RegisterDefaultAllocator();
  Factory::sInstance = new Factory;
  RegisterTypes();
  std::mt19937 rng(713);
  auto unit = [&] { return float(rng() >> 8) / 8388608.f - 1; };
  auto vector = [&] { return Vec3(unit(), unit(), unit()); };
  unsigned hits = 0, missed = 0, rejected = 0;
  {
    RefConst<Shape> rod = new BoxShape(Vec3(5, .05f, .05f), 0);
    Quat start = Quat::sRotation(Vec3::sAxisZ(), .7f);
    float pad = sweep_padding(*rod, start, start * Vec3(.5f, 0, 0));
    std::printf("axial spin padding %.6f m\n", pad);
    // On 15 cm centres an axial cast must miss the next parallel rod.
    if (pad >= .05f) return 1;
  }
  for (float size : {1.f, 50.f, 1000.f}) {
    RefConst<Shape> shot = new SphereShape(.02f * size);
    RefConst<Shape> bar = new BoxShape(size * Vec3(.5f, .03f, .08f), 0);
    StaticCompoundShapeSettings assembly;
    assembly.AddShape(Vec3::sZero(), Quat::sIdentity(), bar);
    assembly.AddShape(Vec3(size, 0, 0), Quat::sRotation(Vec3::sAxisZ(), .8f), bar);
    RefConst<Shape> pair = assembly.Create().Get();
    for (auto target : {bar, pair}) for (int i = 0; i < 3000; ++i) {
      Vec3 origin = size * vector(), translation = size * vector();
      Quat start = Quat::sRotation(vector().Normalized(), unit() * JPH_PI);
      Vec3 axis = vector().Normalized();
      float angle = unit() * 2 * JPH_PI;
      AABox bounds = target->GetWorldSpaceBounds(Mat44::sRotationTranslation(start, origin), Vec3::sOne());
      // The CCD batch observes integrated orientations and cached start bounds.
      Quat end = (Quat::sRotation(axis, angle) * start).Normalized();
      float pad = sweep_padding(*target, end, axis * angle);
      // The projectile and target share this translation. The ray in the
      // target's translating frame is the same at every turn fraction.
      Vec3 travel = 4 * size * vector().Normalized();
      Vec3 launch = origin + size * vector() * .55f - .5f * travel;
      ShapeCast cast(shot, Vec3::sOne(), Mat44::sTranslation(launch), (travel + translation) - translation);
      float entry = sweep_entry(bounds, pad, cast.mShapeWorldBounds.GetCenter(),
                                cast.mShapeWorldBounds.GetExtent(), cast.mDirection);
      rejected += entry > 1;
      for (float f : {0.f, .5f + .5f * unit(), 1.f}) {
        Mat44 pose = Mat44::sRotationTranslation(Quat::sRotation(axis, angle * f) * start, origin);
        ClosestHitCollisionCollector<CastShapeCollector> result;
        CollisionDispatch::sCastShapeVsShapeWorldSpace(cast, ShapeCastSettings(), target, Vec3::sOne(),
            ShapeFilter(), pose, SubShapeIDCreator(), SubShapeIDCreator(), result);
        if (result.HadHit()) {
          ++hits;
          if (entry > result.mHit.mFraction) ++missed;
        }
      }
    }
  }
  std::printf("%u full hits, %u falsely rejected, %u culled rays\n", hits, missed, rejected);
  bool normals = pile_normals() && stalled_edges() && extreme_contacts();
  UnregisterTypes();
  delete Factory::sInstance;
  Factory::sInstance = nullptr;
  return !normals || missed || hits < 1000 || !rejected;
}
