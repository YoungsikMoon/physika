// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include <Jolt/Physics/Constraints/TwoBodyConstraint.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include "world/field_record.h"
#include <cfenv>
#include <Jolt/Geometry/RayAABox.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>

namespace physika::rigid {
// Gather once before applying any program. Every target reads the same
// substep snapshot. Programs accumulate in manifest order without atomics.
void Solver::State::apply_programs(float time, float dt) {
  std::vector<float> snapshot(8*ids.size()), loads(6*ids.size());
  for (size_t i=0; i<ids.size(); ++i) {
    Vec3 p;
    auto v = glue->sample(i, p);
    for (int j=0; j<3; ++j) {
      snapshot[8*i+j] = p[j];
      snapshot[8*i+4+j] = v[j];
    }
    if (glue->receiver(i)) snapshot[8*i+3] = 1 / bodies[i].mass;
  }
  for (auto &program : programs) {
    size_t n = program.targets.size();
    parallel_ranges("Force program", n, std::min<size_t>(n,jobs.GetMaxConcurrency()),
                    [&](size_t begin, size_t end) {
      world::evaluate(program,snapshot.data(),ids.size(),time,dt,begin,end,loads.data());
    });
  }
  for (size_t i=0; i<ids.size(); ++i) {
    if (!snapshot[8*i+3]) continue;
    auto f = loads.data()+6*i;
    Vec3 force(f[0],f[1],f[2]), torque(f[3],f[4],f[5]);
    if (!std::isfinite(force.LengthSq()) || !std::isfinite(torque.LengthSq()))
      throw core::Error("rigid.program", "Non-finite force or torque", "Check input scales and division by zero.");
    if (force!=Vec3::sZero() || torque!=Vec3::sZero())
      glue->apply(i, force, torque);
  }
}
// A free sweep can turn at a passive wall. Bound the travel between
// feedback samples by the same quarter-cell error as the pose ring,
// rounding up to a divisor of the authored clock. Unconstrained flight
// needs no extra samples. Driven obstacles can reverse within the tick.
int Solver::contactSteps(size_t piece,float h) const {
  const auto &s=settings();
  int n=s.substeps;
  if(n==1 || !(h>0) || !state->programs.empty() || !state->fields.empty() ||
     !state->resizing.empty()) return n;
  const auto &locks=state->sys.GetBodyLockInterfaceNoLock();
  const auto &body=*locks.TryGetBody(state->ids[piece]);
  float dt=n*s.step_seconds();
  auto local=body.GetShape()->GetLocalBounds();
  float radius=(local.GetCenter().Abs()+local.GetExtent()).Length();
  float spin=body.GetAngularVelocity().Length()*radius*dt;
  Vec3 travel=body.GetLinearVelocity()*dt;
  Vec3 fall=Vec3(s.gravity[0],s.gravity[1],s.gravity[2])*(dt*dt);
  auto start=body.GetWorldSpaceBounds(),sweep=start;
  sweep.Encapsulate(AABox(start.mMin+travel,start.mMax+travel));
  sweep.ExpandBy(fall.Abs()+Vec3::sReplicate(spin+state->sys.GetPhysicsSettings().mSpeculativeContactDistance));
  bool contact=false;
  for(size_t j=0;j<state->ids.size();++j) if(j!=piece) {
    auto id=state->ids[j];
    if(id.IsInvalid() || !state->sys.GetBodyInterfaceNoLock().IsAdded(id)) continue;
    auto &other=*locks.TryGetBody(id);
    if(!other.IsStatic()) return n;
    contact |= sweep.Overlaps(other.GetWorldSpaceBounds());
  }
  if(!contact) return 1;
  // Under constant acceleration the last n/k semi-implicit steps
  // carry the largest gravity increment. Bound that slice separately
  // from the initial speed so a reversal cannot cancel the estimate.
  float distance=travel.Length()+spin, drop=fall.Length();
  for(int k=1;k<n;++k)
    if(n%k==0 && (distance+drop*(1.f-.5f/k+.5f/n))/k<=.25f*h) return k;
  return n;
}

Mobility Solver::mobility(size_t piece) const {
  Mobility result{};
  auto id=state->ids.at(piece);
  if (id.IsInvalid() || !state->sys.GetBodyInterfaceNoLock().IsAdded(id)) {
    result.retired=true;
    return result;
  }
  auto &body=*state->sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
  Vec3 center;
  auto velocity=state->glue->sample(unsigned(piece),center);
  auto spin=body.GetAngularVelocity();
  auto p=body.GetPosition();
  auto q=body.GetRotation();
  (void)state->glue->pose(unsigned(piece),body,p,q);
  result.orientation={q.GetX(),q.GetY(),q.GetZ(),q.GetW()};
  for(int a=0;a<3;++a) {
    result.center[a]=center[a];
    result.linear[a]=velocity[a];
    result.angular[a]=spin[a];
  }
  auto bounds=body.GetShape()->GetLocalBounds();
  result.radius=Vec3::sMax(bounds.mMin.Abs(),bounds.mMax.Abs()).Length();
  if (!body.IsDynamic()) {
    // prepare_water has composed MoveKinematic from the accepted
    // parent and the sampled local target for this exact drift.
    if(body.IsKinematic() && piece<state->bodies.size()) {
      for(int j=state->bodies[piece].parent;j>=0;j=state->bodies[j].parent) {
        auto parent=state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[j]);
        if(!parent || !parent->IsKinematic()) {
          result.follower=parent && parent->IsDynamic();
          break;
        }
      }
    }
    return result;
  }
  result.group=id.GetIndex();
  result.inverseMass=body.GetMotionProperties()->GetInverseMass();
  auto arm=center-body.GetCenterOfMassPosition();
  auto inertia=body.GetInverseInertia();
  for(int a=0;a<3;++a) {
    result.arm[a]=arm[a];
    for(int b=0;b<3;++b) result.inverseInertia[a][b]=inertia(a,b);
  }
  result.radius+=arm.Length();
  auto pin=[&](Vec3 offset,int mask) {
    for(int a=0;a<3;++a) if(mask&(1<<a)) {
      auto moment=offset.Cross(a==0 ? Vec3::sAxisX() : a==1 ? Vec3::sAxisY() : Vec3::sAxisZ());
      Mobility::Row row{0,0,0,moment[0],moment[1],moment[2]};
      row[a]=1;
      result.constrain(row);
    }
  };
  pin(body.GetPosition()-body.GetCenterOfMassPosition(),state->bodies[piece].locks);
  // Sample each live support once, from its first dynamic endpoint.
  // A dry partner still has a receiver. A prescribed partner has no
  // incremental velocity, whether it is static or following a track.
  const auto &slots=state->support_slots;
  auto from=std::lower_bound(slots.begin(),slots.end(),std::make_pair(id.GetIndex(),size_t(0)));
  for(auto it=from;it!=slots.end() && it->first==id.GetIndex();++it) {
    const auto &c=state->cons[it->second];
    if(!c.live || (c.a!=id && c.b!=id)) continue;
    auto &joint=*static_cast<TwoBodyConstraint *>(c.c.GetPtr());
    bool first=c.a==id;
    auto partner=first ? joint.GetBody2():joint.GetBody1();
    if(!joint.GetEnabled() || (!first && partner->IsDynamic())) continue;
    uint32_t peer=partner->IsDynamic() ? partner->GetID().GetIndex():core::absent;
    auto frame=first ? joint.GetConstraintToBody1Matrix():joint.GetConstraintToBody2Matrix();
    auto other=first ? joint.GetConstraintToBody2Matrix():joint.GetConstraintToBody1Matrix();
    auto r=body.GetRotation()*frame.GetTranslation();
    auto s=partner->GetRotation()*other.GetTranslation();
    auto axes=joint.GetBody1()->GetRotation();
    auto basis=joint.GetConstraintToBody1Matrix();
    Vec3 directions[]={axes*basis.GetAxisX(),axes*basis.GetAxisY(),axes*basis.GetAxisZ()};
    // Translational slider rows use body 2's anchor on both bodies.
    bool slider=c.type=="SLIDER";
    bool six=joint.GetSubType()==EConstraintSubType::SixDOF;
    auto locked=[&](int k) {
      return slider ? k!=0 : static_cast<SixDOFConstraint &>(joint).IsFixedAxis(SixDOFConstraint::EAxis(k));
    };
    if(slider || (six && !(locked(0) && locked(1) && locked(2)))) {
      Vec3 delta=Vec3(partner->GetCenterOfMassPosition()-body.GetCenterOfMassPosition());
      if(first) r=delta+s;
      else s=r-delta;
    }
    Vec3 linear=partner->GetLinearVelocity(),angular=partner->GetAngularVelocity();
    auto difference=linear+angular.Cross(s)-body.GetLinearVelocity()-body.GetAngularVelocity().Cross(r);
    auto support=[&](Vec3 dir,bool spin,bool unilateral=false) {
      auto row=[&](Vec3 offset,Vec3 axis) -> Mobility::Row {
        auto force=spin ? Vec3::sZero():axis;
        auto torque=spin ? axis:offset.Cross(axis);
        return {force[0],force[1],force[2],torque[0],torque[1],torque[2]};
      };
      double deficit=dir.Dot(spin ? angular-body.GetAngularVelocity():difference);
      result.constrain(row(r,dir),peer,row(s,-dir),unilateral,deficit);
    };
    // Jolt measures body 2 relative to body 1. At the upper stop
    // a compressive reaction acts along the axis on body 1 and
    // against it on body 2. Reverse that row at the lower stop.
    auto stop=[&](float x,float lo,float hi,bool spin) {
      if(x>lo && x<hi) return;
      // A hinge can pass the angle wrap while outside the interval.
      // Choose the same end as HingeConstraint::IsMinLimitClosest.
      bool lower=spin ? std::abs(CenterAngleAroundZero(x-lo))<std::abs(CenterAngleAroundZero(x-hi))
                      : x<=lo;
      support(first==lower ? -directions[0]:directions[0],spin,true);
    };
    // Match Jolt's SwingTwistConstraintPart. Tight limits count as
    // locks, in the frame after swing and before twist.
    auto rotation=[&](Quat relative,Vec3 lo,Vec3 hi) {
      Quat swing,twist;
      relative.GetSwingTwist(swing,twist);
      auto world=axes*basis.GetQuaternion()*swing;
      constexpr float eps=DegreesToRadians(.5f);
      Vec3 axis[]={world.RotateAxisX(),world.RotateAxisY(),world.RotateAxisZ()};
      for(int k=0;k<3;++k)
        if((six && locked(k+3)) || (lo[k]>-eps && hi[k]<eps)) support(axis[k],true);
    };
    if(slider || six) {
      for(int k=0;k<3;++k) if(locked(k)) support(directions[k],false);
      if(slider) {
        for(auto axis:directions) support(axis,true);
        auto &link=static_cast<SliderConstraint &>(joint);
        if(link.HasLimits()) stop(link.GetCurrentPosition(),link.GetLimitsMin(),link.GetLimitsMax(),false);
      } else {
        auto &link=static_cast<SixDOFConstraint &>(joint);
        rotation(link.GetRotationInConstraintSpace(),link.GetRotationLimitsMin(),link.GetRotationLimitsMax());
      }
      continue;
    }
    if(c.type=="DISTANCE") {
      auto &link=static_cast<DistanceConstraint &>(joint);
      Vec3 delta=Vec3((partner->GetCenterOfMassPosition()+s)-(body.GetCenterOfMassPosition()+r));
      float length=delta.Length();
      auto lo=link.GetMinDistance(),hi=link.GetMaxDistance();
      if(length>0 && (length<=lo || length>=hi))
        support((length>=hi ? delta:-delta)/length,false,lo!=hi);
      continue;
    }
    for(auto axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()}) support(axis,false);
    if(c.type=="FIXED") {
      for(auto axis:{Vec3::sAxisX(),Vec3::sAxisY(),Vec3::sAxisZ()}) support(axis,true);
    } else if(c.type=="CONE_TWIST") {
      auto &cone=static_cast<SwingTwistConstraint &>(joint);
      float y=cone.GetPlaneHalfConeAngle(),z=cone.GetNormalHalfConeAngle();
      rotation(cone.GetRotationInConstraintSpace(),Vec3(cone.GetTwistMinAngle(),-y,-z),
               Vec3(cone.GetTwistMaxAngle(),y,z));
    } else if(c.type=="HINGE") {
      // Jolt's constraint X axis is the hinge axis.
      auto &link=static_cast<HingeConstraint &>(joint);
      if(link.HasLimits()) stop(link.GetCurrentAngle(),link.GetLimitsMin(),link.GetLimitsMax(),true);
      for(auto axis:{other.GetAxisY(),other.GetAxisZ()})
        support(partner->GetRotation()*axis,true);
    }
  }
  return result;
}

dust::XYZ Solver::local_center(size_t piece) const {
  auto com = state->glue->local_center(unsigned(piece));
  auto& b = state->bodies.at(piece);
  dust::XYZ local{com.GetX(),com.GetY(),com.GetZ()};
  // The collider pose interpolates scale. Compound children are already
  // expressed in metres and have a unit parent scale.
  if (b.shape->kind != "COMPOUND")
    for (int a=0;a<3;++a) if (b.xf.s[a]!=0) local[a]/=b.xf.s[a];
  return local;
}

size_t Solver::blast_count() const { return state->ids.size(); }

// Snapshot individual compound leaves so the outlet alone is transparent.
std::vector<Solver::Pose> Solver::blast_poses() const {
  std::vector<Pose> poses(state->ids.size());
  for (size_t i=0;i<poses.size();++i) {
    auto id=state->ids[i];
    if (id.IsInvalid()) continue;
    auto body=state->sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
    if (!body || !body->IsInBroadPhase()) continue;
    auto p=body->GetPosition();
    auto q=body->GetRotation();
    (void)state->glue->pose(i,*body,p,q);
    Vec3 center;
    (void)state->glue->sample(i,center);
    poses[i]={{center[0],center[1],center[2]},{q.GetX(),q.GetY(),q.GetZ(),q.GetW()}};
  }
  return poses;
}

// A cube face partitions solid angle without a pole. Split only beams
// overlapping the swept bounds, retaining all unspent children for later
// shells. A shield cannot give back intercepted energy by moving away.
bool Solver::blast(Front& wave,const std::vector<Pose>& before,double begin,double end,
                   const Hit& hit,float samples,uint64_t budget,uint64_t first_hit_bytes) const {
  if (end<=begin) return true;
  auto vec=[](dust::XYZ p) { return Vec3(p[0],p[1],p[2]); };
  auto rot=[](Pose p) { auto q=p.rotation; return Quat(q[0],q[1],q[2],q[3]); };
  Vec3 origin=vec(wave.origin);
  float inner=float(std::max(0.,begin-wave.start)*wave.speed);
  float outer=float((end-wave.start)*wave.speed);
  float start=float(std::max(0.,(wave.start-begin)/(end-begin)));
  struct Target {
    size_t i;
    const Shape* shape;
    Vec3 a,b;
    Quat qa,qb;
    AABox box;
    float width,reach,lo,hi;
  };
  // Include both pose arrays, candidate lists along the recursion stack
  // and transient vector growth while replacing the old frontier.
  auto admit=[&](uint64_t bytes) {
    if (bytes>budget) throw core::Error("world.memory","Blast front exceeds the host budget",
                                        "Increase the host memory budget.");
  };
  uint64_t poses=(before.size()+state->ids.size())*sizeof(Pose);
  if (wave.open.empty()) {
    if (wave.open.capacity()<6) {
      admit(6*sizeof(Beam));
      wave.open.reserve(6);
      budget-=6*sizeof(Beam);
    }
    for (int f=0;f<6;++f) wave.open.push_back({f,0,0,1});
  }
  admit(poses);
  std::vector<Target> targets;
  bool further=false;
  auto after=blast_poses();
  for (size_t i=0;i<after.size();++i) {
    if (i==wave.outlet || after[i].rotation==Pose{}.rotation) continue;
    auto body=state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
    auto shape=state->glue->collider(i,*body);
    auto old=i<before.size() && before[i].rotation!=Pose{}.rotation ? before[i] : after[i];
    Vec3 b=vec(after[i].center)-origin;
    Vec3 a=(1-start)*(vec(old.center)-origin)+start*b;
    auto qb=rot(after[i]),qa=rot(old).SLERP(qb,start);
    auto box=shape->GetWorldSpaceBounds(Mat44::sRotationTranslation(qa,a),Vec3::sOne());
    box.Encapsulate(shape->GetWorldSpaceBounds(Mat44::sRotationTranslation(qb,b),Vec3::sOne()));
    auto local=shape->GetLocalBounds();
    auto extent=local.GetExtent();
    // A rotating corner can leave the union of the endpoint boxes.
    float radius=(local.GetCenter().Abs()+extent).Length();
    box.ExpandBy(Vec3::sReplicate(radius*std::max(0.f,1-std::abs(qa.Dot(qb)))));
    float far=(box.GetCenter().Abs()+box.GetExtent()).Length();
    further |= far>outer;
    if (far<inner || box.GetSqDistanceTo(Vec3::sZero())>outer*outer) continue;
    // Resolve the smaller transverse dimension of flat plates and rods.
    float dimensions[]={extent[0],extent[1],extent[2]};
    std::sort(dimensions,dimensions+3);
    if (!(dimensions[1]>0)) continue;
    if (inner==0 && box.Contains(Vec3::sZero())) {
      // Test solid leaves even in wrappers and authored compounds.
      // A triangle sheet only blocks rays at a surface intersection.
      struct Enclosed final : AnyHitCollisionCollector<CollidePointCollector> {
        const Shape* root;
        explicit Enclosed(const Shape* shape) : root(shape) {}
        void AddHit(const CollidePointResult& result) override {
          SubShapeID rest;
          if (root->GetLeafShape(result.mSubShapeID2,rest)->GetType()==EShapeType::Convex)
            AnyHitCollisionCollector::AddHit(result);
        }
      } inside(shape);
      shape->CollidePoint(qa.Conjugated()*(-a),{},inside);
      if (inside.HadHit()) return false;
    }
    // A rigid rotation makes the local ray curved. Over normalized time
    // its second derivative is bounded by theta² |r| + 2 theta |dr|.
    // Subdivide until the chord error fits the angular quadrature scale.
    float theta=2*std::acos(std::min(1.f,std::abs(qa.Dot(qb))));
    float curvature=theta*(theta*(outer+std::max(a.Length(),b.Length()))+
                           2*(outer-inner+(b-a).Length()));
    float tolerance=dimensions[1]/samples;
    double segments=std::max(1.,std::ceil(std::sqrt(double(curvature)/(8*tolerance))));
    if (!(segments<=UINT32_MAX)) throw core::Error("world.memory","Blast sweep exceeds addressable storage","Reduce spin per substep.");
    admit(poses+3*(targets.size()+uint64_t(segments))*sizeof(Target));
    for (uint64_t k=0;k<uint64_t(segments);++k) {
      float lo=float(k/segments), hi=float((k+1)/segments);
      auto p=(1-lo)*a+lo*b,q=(1-hi)*a+hi*b;
      auto from=qa.SLERP(qb,lo),to=qa.SLERP(qb,hi);
      float reach=std::min(far,inner+hi*(outer-inner));
      float step=std::min(1.f,2*dimensions[1]/reach)/samples;
      targets.push_back({i,shape,p,q,from,to,box,step,reach,lo,hi});
    }
  }
  if (targets.empty()) return further;
  uint64_t scratch=poses+targets.capacity()*sizeof(Target)+targets.size()*sizeof(Target*);
  std::vector<Beam> open;
  auto keep=[&](Beam beam,uint64_t active) {
    if (open.size()==open.capacity()) admit(active+3*(open.size()+1)*sizeof(Beam));
    open.push_back(beam);
  };
  RayCastSettings settings;
  settings.mBackFaceModeTriangles=EBackFaceMode::CollideWithBackFaces;
  auto trace=[&](auto&& self,Beam beam,const std::vector<const Target*>& possible,uint64_t active)->void {
    int face=beam.face;
    float u=beam.u,v=beam.v,h=beam.half;
    int z=face/2,x=(z+1)%3,y=(z+2)%3;
    float sign=face%2 ? -1.f : 1.f;
    Vec3 dir=Vec3::sZero();
    dir.SetComponent(z,sign); dir.SetComponent(x,u); dir.SetComponent(y,v);
    dir=dir.Normalized();
    auto localRay=[&](const Target& t) {
      Vec3 a=t.qa.Conjugated()*((inner+t.lo*(outer-inner))*dir-t.a);
      Vec3 b=t.qb.Conjugated()*((inner+t.hi*(outer-inner))*dir-t.b);
      return RayCast(a,b-a);
    };
    std::vector<const Target*> overlap;
    float step=2;
    for (auto t:possible) {
      auto lo=t->box.mMin,hi=t->box.mMax;
      float l=std::max(0.f,sign>0 ? lo[z] : -hi[z]), r=sign>0 ? hi[z] : -lo[z];
      auto outside=[&](int axis,float c) {
        return lo[axis]>(c+h)*((c+h)>0 ? r : l) || hi[axis]<(c-h)*((c-h)>0 ? l : r);
      };
      if (r<=0 || outside(x,u) || outside(y,v)) continue;
      // Cull long, oblique bounds in the same local frame as the cast.
      // Normalizing the cube direction cannot enlarge its angular chord.
      auto local=t->shape->GetLocalBounds();
      auto pad=Vec3::sReplicate(1.414214f*h*t->reach);
      auto ray=localRay(*t);
      if (RayAABox(ray.mOrigin,RayInvDirection(ray.mDirection),local.mMin-pad,local.mMax+pad)>1) continue;
      if (overlap.size()==overlap.capacity())
        admit(active+open.capacity()*sizeof(Beam)+3*(overlap.size()+1)*sizeof(Target*));
      overlap.push_back(t);
      step=std::min(step,t->width);
    }
    if (overlap.empty()) { keep(beam,active); return; }
    active+=overlap.capacity()*sizeof(Target*);
    if (2*h>step && h>std::numeric_limits<float>::epsilon()) {
      auto firstChild=open.size();
      for (float du:{-.5f,.5f}) for (float dv:{-.5f,.5f})
        self(self,{face,u+du*h,v+dv*h,h*.5f},overlap,active);
      // Recombine untouched directions. Only interception boundaries
      // need persistent refinement when the shell advances.
      if (open.size()==firstChild+4 && open[firstChild].half==h*.5f &&
          open[firstChild+1].half==h*.5f && open[firstChild+2].half==h*.5f &&
          open[firstChild+3].half==h*.5f) {
        open.resize(firstChild);
        open.push_back(beam);
      }
      return;
    }
    const Target* first=nullptr;
    float fraction=2,localTime=0;
    Vec3 normal=Vec3::sZero();
    for (auto t:overlap) {
      // Transform both endpoints into the moving receiver's frame.
      if (t->lo>=fraction) continue;
      auto ray=localRay(*t);
      ClosestHitCollisionCollector<CastRayCollector> closest;
      t->shape->CastRay(ray,settings,{},closest);
      if (!closest.HadHit()) continue;
      float time=t->lo+closest.mHit.mFraction*(t->hi-t->lo);
      if (time>=fraction) continue;
      first=t;
      fraction=time;
      localTime=closest.mHit.mFraction;
      if (localTime>0)
        normal=t->shape->GetSurfaceNormal(closest.mHit.mSubShapeID2,ray.GetPointOnRay(localTime));
    }
    if (!first) { keep(beam,active); return; }
    if (localTime<=0) return;
    auto n=first->qa.SLERP(first->qb,localTime)*normal;
    float d=inner+fraction*(outer-inner);
    // Exact rectangle solid angle. The authored falloff has a 1 m soft radius.
    auto area=[](double x,double y) { return std::atan2(x*y,std::sqrt(1+x*x+y*y)); };
    double omega=area(u+h,v+h)-area(u+h,v-h)-area(u-h,v+h)+area(u-h,v-h);
    float weight=float(wave.strength*omega/(4*JPH_PI))*(d*d/(1+d*d))*std::max(0.f,-dir.Dot(n));
    if (!weight) return;
    Vec3 j=-weight*n;
    Vec3 m=(d*dir-((1-localTime)*first->a+localTime*first->b)).Cross(j);
    if (first_hit_bytes) {
      // The receiver buffer first overlaps trace scratch at this callback.
      admit(first_hit_bytes);
      budget-=first_hit_bytes;
      first_hit_bytes=0;
      admit(active+open.capacity()*sizeof(Beam));
    }
    hit(first->i,d,{j[0],j[1],j[2]},{m[0],m[1],m[2]});
  };
  std::vector<const Target*> all;
  admit(scratch);
  all.reserve(targets.size());
  for (auto& t:targets) all.push_back(&t);
  for (auto beam:wave.open) trace(trace,beam,all,scratch);
  wave.open.swap(open);
  return further && !wave.open.empty();
}

void Solver::pressure(size_t piece, std::array<float,3> impulse, std::array<float,3> moment, double closing, double magnitude,
                      dust::XYZ blast, dust::XYZ spin_load) {
  state->glue->pressure(unsigned(piece), Vec3(impulse[0],impulse[1],impulse[2]),
                        Vec3(moment[0],moment[1],moment[2]), closing, magnitude,
                        Vec3(blast[0],blast[1],blast[2]), Vec3(spin_load[0],spin_load[1],spin_load[2]));
}

void Solver::State::apply_fields(int frame, const HostSampler &sample_host) {
  std::vector<size_t> targets;
  std::vector<uint64_t> receiver;
  std::vector<float> positions, velocities;
  auto append = [](auto &column, Vec3 v) {
    column.insert(column.end(), {v.GetX(), v.GetY(), v.GetZ()});
  };
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!glue->receiver(i)) continue;
    if (std::any_of(fields.begin(), fields.end(), [&](const auto &entry) {
          auto owner = entry.second.owner;
          return owner < bodies.size() && bodies[owner].id == bodies[i].id;
        })) continue;
    targets.push_back(i);
    receiver.push_back(bodies[i].id);
    Vec3 p;
    append(velocities, glue->sample(i, p));
    append(positions, p);
  }
  if (targets.empty()) return;
  std::vector<float> force(3 * targets.size());
  size_t jobs_count = std::min<size_t>(jobs.GetMaxConcurrency(), targets.size());
  for (auto &entry : fields) {
    const auto &f = entry.second;
    if (f.type == "NONE") continue;
    world::Forces packed{};
    auto payload = world::bind_field(packed, f, frame);
    auto sources = uint32_t(f.points() ? f.geometry.size()/2 : 1);
    std::vector<float> samples;
    auto run = [&](world::BatchMode mode, std::vector<float> &output) {
      parallel_ranges("Fields", targets.size(), jobs_count, [&](size_t begin, size_t end) {
        size_t offset = 4ull * sources * begin;
        world::ForceInputs<const void *> input{receiver.data()+begin,positions.data()+3*begin,
                                               velocities.data()+3*begin,
                                               samples.empty() ? nullptr : samples.data()+offset};
        auto base = mode == world::BatchMode::query ? offset : 3*begin;
        world::evaluate_batch(packed,payload,input,uint32_t(end-begin),output.data()+base,mode,sources);
      });
    };
    if (f.type != "TEXTURE" && f.type != "FLUID_FLOW") {
      run(world::BatchMode::accumulate, force);
      continue;
    }
    if (sources && targets.size() > UINT32_MAX / 4 / sources)
      throw std::runtime_error("field sample count exceeds shader range");
    std::vector<float> queries(4ull * sources * targets.size());
    run(world::BatchMode::query, queries);
    std::vector<std::array<float, 3>> points;
    for (size_t j=0; j<queries.size(); j+=4)
      if (queries[j+3]) points.push_back({queries[j],queries[j+1],queries[j+2]});
    if (points.empty()) continue;
    auto values = [&] {
      struct Restore {
        std::fenv_t env;
        ~Restore() { std::fesetenv(&env); }
      };
      std::fenv_t env;
      if (std::fegetenv(&env)) throw std::runtime_error("cannot save floating-point environment");
      Restore restore{env};
      return sample_host(frame, entry.first, points);
    }();
    samples.resize(queries.size());
    size_t cursor = 0;
    for (size_t j=0; j<queries.size(); j+=4)
      if (queries[j+3]) std::copy_n(values.at(cursor++).data(),4,samples.data()+j);
    run(world::BatchMode::sampled, force);
  }
  for (size_t i=0; i<targets.size(); ++i) {
    Vec3 value(force[3*i],force[3*i+1],force[3*i+2]);
    if (!std::isfinite(value.LengthSq())) throw std::runtime_error("non-finite field force");
    if (value != Vec3::sZero()) glue->apply(targets[i], value, Vec3::sZero());
  }
}
} // namespace physika::rigid
