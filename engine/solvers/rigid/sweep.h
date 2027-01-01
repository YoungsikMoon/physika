// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <Jolt/Geometry/RayAABox.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhase.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/TransformedShape.h>

JPH_NAMESPACE_BEGIN

// In the translating COM frame the speed of each point on the arc is
// constant. Bound |turn x point| componentwise over the local box. This
// excludes length along the spin axis even for an off-centre compound.
inline float sweep_padding(const Shape &shape, QuatArg orientation, Vec3Arg turn) {
  if (turn == Vec3::sZero() || shape.GetSubType() == EShapeSubType::Sphere) return 0;
  AABox box = shape.GetLocalBounds();
  Vec3 r = Vec3::sMax(-box.mMin, box.mMax);
  Vec3 w = (orientation.Conjugated() * turn).Abs();
  Vec3 arc(w.GetY()*r.GetZ() + w.GetZ()*r.GetY(),
           w.GetZ()*r.GetX() + w.GetX()*r.GetZ(),
           w.GetX()*r.GetY() + w.GetY()*r.GetX());
  float radius = r.Length();
  return min(arc.Length(), radius * min(2.f, turn.Length())) + 16 * FLT_EPSILON * radius * (1 + turn.Length());
}

// An off-centre impact can redirect translation into rotation during the
// solve. Once a point can leave the speculative shell in a step, include
// that shell at the end of the motion as well. Beyond the inner radius
// the existing linear cast handles the translation.
struct MeshStep {
  float linear = 0, angular = 0;
  float travel() const { return linear + angular; }
};

inline float mesh_reach(const Body &body, float dt, float shell, MeshStep &step) {
  if (!body.IsDynamic()) return shell;
  step.linear = dt * body.GetLinearVelocity().Length();
  if (step.linear > body.GetShape()->GetInnerRadius()) return shell;
  step.angular = sweep_padding(*body.GetShape(), body.GetRotation(), dt * body.GetAngularVelocity());
  return step.travel() > shell ? step.travel() + shell : shell;
}

// Jolt applies the turn before casting the remaining translation. A
// static solid covering a mesh must be allowed to stop that turn, even
// if the centre does not move. Require overlap in the rotated pose,
// so a long translation past unrelated slabs cannot admit those pairs.
inline bool turns_into(const Body &body, const AABox &target, float dt) {
  Vec3 turn = body.GetAngularVelocity() * dt;
  float angle = turn.Length();
  if (angle <= 1.e-6f) return false;
  Quat end = Quat::sRotation(turn / angle, angle) * body.GetRotation();
  RMat44 pose = RMat44::sRotationTranslation(end, body.GetCenterOfMassPosition());
  return body.GetShape()->GetWorldSpaceBounds(pose, Vec3::sOne()).Overlaps(target);
}

// The rotation axis has the same local coordinates at either end of
// the turn. Jolt has integrated orientation but still caches the start
// box. Keep that box for the relative ray and duplicate ownership.
inline float widen_sweep(BroadPhase &tree, Body &body, BodyID id, float dt) {
  // Kinematic poses advance for the whole step, even after impact.
  // Preserve Jolt's native candidate and cast clock for these targets.
  if (!body.IsDynamic()) return 0;
  Vec3 turn = body.GetAngularVelocity() * dt;
  Vec3 travel = body.GetLinearVelocity() * dt;
  float pad = sweep_padding(*body.GetShape(), body.GetRotation(), turn);
  if (pad > 0 || travel != Vec3::sZero()) {
    AABox start = body.GetWorldSpaceBounds();
    AABox swept = start;
    swept.Translate(travel);
    swept.Encapsulate(start);
    swept.ExpandBy(Vec3::sReplicate(pad));
    body.SetSweepBounds(swept);
    tree.NotifyBodiesAABBChanged(&id, 1, false);
    body.SetSweepBounds(start);
  }
  if (body.GetMotionProperties()->GetMotionQuality() != EMotionQuality::LinearCast)
    pad += travel.Abs().ReduceMax();
  return pad;
}

inline float sweep_entry(const AABox &start, float padding, Vec3Arg center, Vec3Arg extent, Vec3Arg relative) {
  Vec3 reach = extent + Vec3::sReplicate(padding);
  return RayAABox(center, RayInvDirection(relative), start.mMin - reach, start.mMax + reach);
}

inline bool skip_duplicate_cast(const Body &a, const Body &b, const AABox &start, Vec3Arg da, Vec3Arg db) {
  // Only one absolute sweep may reach the other body's initial
  // bounds. Mirror Jolt's broad phase before breaking a tie by
  // the contribution along relative motion.
  auto reaches = [](const AABox &box, const Body &to, Vec3Arg delta) {
    const AABox &target = to.GetWorldSpaceBounds();
    return RayAABox(box.GetCenter(), RayInvDirection(delta),
                    target.mMin - box.GetExtent(), target.mMax + box.GetExtent()) <= 1;
  };
  bool prefer_b = a.GetID() > b.GetID();
  if (min(a.GetShape()->GetInnerRadius(), b.GetShape()->GetInnerRadius()) <= cDefaultCollisionTolerance) {
    // da·(da-db) - db·(db-da) = |da|² - |db|².
    float x = da.LengthSq(), y = db.LengthSq();
    if (x != y) prefer_b = x < y;
  }
  // If the preferred cast reaches, or the other one misses, the
  // reverse test cannot change which cast wins. Reuse A's cast box.
  bool ab = reaches(start, b, da);
  if (ab && !prefer_b) return false;
  if (!ab && prefer_b) return true;
  return reaches(b.GetShape()->GetWorldSpaceBounds(b.GetCenterOfMassTransform(), Vec3::sOne()), a, db);
}

// A speculative tangent can cut across a trajectory that clears an edge.
// Pose alone can't tell whether we'll defer the contact to a sweep.
inline bool sphere_sweep_pair(const Body &a, const Body &b, const PhysicsSettings &settings, float dt) {
  auto type = a.GetShape()->GetType();
  bool stationary = b.IsStatic() || (b.IsKinematic() && b.GetLinearVelocity() == Vec3::sZero() &&
                                     b.GetAngularVelocity() == Vec3::sZero());
  return stationary && a.IsDynamic() && (a.GetShape()->GetSubType() == EShapeSubType::Sphere ||
         type == EShapeType::Compound || type == EShapeType::Decorated) &&
         a.GetMotionProperties()->GetMotionQuality() == EMotionQuality::LinearCast &&
         (a.GetLinearVelocity() * dt).LengthSq() > Square(settings.mLinearCastThreshold * a.GetShape()->GetInnerRadius());
}

// Test a distant patch over the same time interval as the speculative
// constraint. Even when the supporting planes meet, the finite triangle
// can leave the footprint first. Work in the body's starting frame and
// include the angular excursion in the bounds.
inline bool swept_patch(const Body &a, const CollideShapeResult &hit, Vec3Arg travel, Vec3Arg turn) {
  if (hit.mShape2Face.size() != 3) return true;
  Quat inv = a.GetRotation().Conjugated();
  AABox box = a.GetShape()->GetLocalBounds();
  float padding = sweep_padding(*a.GetShape(), a.GetRotation(), turn);
  // With no plane crossing there is no tangent to invalidate. Keep
  // the point available if other constraints redirect the motion.
  if (travel.Dot(hit.mPenetrationAxis.Normalized()) + padding < -hit.mPenetrationDepth) return true;
  box.ExpandBy(Vec3::sReplicate(padding + cDefaultCollisionTolerance));
  Vec3 v[3];
  AABox triangle;
  for (int i = 0; i < 3; ++i) {
    v[i] = inv * hit.mShape2Face[i] - box.GetCenter();
    triangle.Encapsulate(v[i]);
  }
  Vec3 delta = inv * travel, extent = box.GetExtent();
  if (RayAABox(Vec3::sZero(), RayInvDirection(delta), triangle.mMin - extent, triangle.mMax + extent) > 1)
    return false;

  // Intersect the times of overlap on the box axes, triangle normal
  // and the cross products of each pair of edges (including a diagonal
  // ledge). A zero axis imposes no restriction.
  float begin = 0, end = 1;
  auto overlap = [&](Vec3Arg axis) {
    float x = axis.Dot(v[0]), y = axis.Dot(v[1]), z = axis.Dot(v[2]);
    float radius = axis.Abs().Dot(extent), speed = axis.Dot(delta);
    float low = min(x, min(y, z)) - radius, high = max(x, max(y, z)) + radius;
    if (speed == 0) return low <= 0 && high >= 0;
    if (speed < 0) std::swap(low, high);
    begin = max(begin, low / speed);
    end = min(end, high / speed);
    return begin <= end;
  };
  if (!overlap((v[1] - v[0]).Cross(v[2] - v[0]))) return false;
  for (Vec3 axis : {Vec3::sAxisX(), Vec3::sAxisY(), Vec3::sAxisZ()}) {
    if (!overlap(axis)) return false;
    for (int i = 0; i < 3; ++i)
      if (!overlap(axis.Cross(v[(i + 1) % 3] - v[i]))) return false;
  }
  return true;
}

// Restitution is decided before the other constraints can stop the
// approach. Defer to the cast if a nearer solid already covers this hit.
inline bool occluded(const NarrowPhaseQuery &query, const Body &a, const Body &b, const CollideShapeResult &hit) {
  struct Blocker final : BodyFilter {
    const Body &body;
    explicit Blocker(const Body &source) : body(source) {}
    bool ShouldCollideLocked(const Body &other) const override {
      return other.IsStatic() && !other.IsSensor() && body.GetCollisionGroup().CanCollide(other.GetCollisionGroup());
    }
  };
  RayCastResult first;
  RRayCast ray(a.GetCenterOfMassPosition() + hit.mContactPointOn1, hit.mContactPointOn2 - hit.mContactPointOn1);
  return query.CastRay(ray, first, SpecifiedBroadPhaseLayerFilter(b.GetBroadPhaseLayer()),
                                                   {}, Blocker(a)) && first.mBodyID != b.GetID();
}

inline bool defer_to_sweep(const Body &a, const Body &b, const CollideShapeResult &hit,
                           const PhysicsSettings &settings, float dt) {
  if (hit.mPenetrationDepth >= -settings.mPenetrationSlop || !sphere_sweep_pair(a, b, settings, dt))
    return false;

  // Jolt rotates before casting the remaining translation. Resolve the
  // sphere in that frame, including a compound child's offset and scale.
  SubShapeID id = hit.mSubShapeID1, rest;
  auto *leaf = a.GetShape()->GetLeafShape(id, rest);
  if (!leaf || leaf->GetSubType() != EShapeSubType::Sphere) return false;
  Vec3 offset = Vec3::sZero(), scale = Vec3::sOne();
  Quat rotation = a.GetRotation();
  for (auto *shape = a.GetShape(); shape != leaf;) {
    auto child = shape->GetSubShapeTransformedShape(id, offset, rotation, scale, rest);
    if (!child.mShape || child.mShape == shape) return false;
    offset = child.mShapePositionCOM;
    rotation = child.mShapeRotation;
    scale = child.GetShapeScale();
    shape = child.mShape;
    id = rest;
  }
  float radius = leaf->GetInnerRadius() * scale.Abs().ReduceMin();
  Vec3 turn = a.GetAngularVelocity() * dt;
  float angle = turn.Length();
  Vec3 rotated = angle > 1.e-6f ? Quat::sRotation(turn / angle, angle) * offset : offset;

  // Check support where the sphere would reach the tangent plane.
  // Testing only the original polygon would truncate a flat slide if
  // the impact lies across a seam or on another compound child.
  Vec3 normal = hit.mPenetrationAxis.Normalized();
  float closing = a.GetLinearVelocity().Dot(normal);
  float gap = -hit.mPenetrationDepth - (rotated - offset).Dot(normal);
  // Rotation alone reaches the plane before the translation cast.
  if (gap <= 0 || closing * dt < gap) return false;
  Vec3 travel = a.GetLinearVelocity() * (gap / closing);
  Quat inv = b.GetRotation().Conjugated();
  Vec3 center = inv * (Vec3(a.GetCenterOfMassPosition() - b.GetCenterOfMassPosition()) + rotated + travel);
  // Allow transform roundoff only. A different ledge can lie inside
  // penetration slop without touching the sphere anywhere on its path.
  float error = min(settings.mPenetrationSlop, 8 * FLT_EPSILON * (center.Abs().ReduceMax() + radius));
  RayCast ray(center, (inv * normal) * (radius + error));
  RayCastResult support;
  return !b.GetShape()->CastRay(ray, SubShapeIDCreator(), support) ||
         support.mFraction * (radius + error) < radius - error;
}

JPH_NAMESPACE_END
