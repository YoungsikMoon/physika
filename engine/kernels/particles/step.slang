// SPDX-License-Identifier: MIT OR Apache-2.0
// All streams are packed scalars, including xyz on Metal.
[[vk::binding(0,0)]] StructuredBuffer<uint> cfg;
[[vk::binding(1,0)]] StructuredBuffer<float> pos;
[[vk::binding(2,0)]] StructuredBuffer<float> vel;
[[vk::binding(3,0)]] StructuredBuffer<float> life;
[[vk::binding(4,0)]] StructuredBuffer<float> sizes;
[[vk::binding(5,0)]] StructuredBuffer<float> faces;
[[vk::binding(6,0)]] StructuredBuffer<uint> rules;
[[vk::binding(7,0)]] StructuredBuffer<uint> records;
[[vk::binding(8,0)]] StructuredBuffer<uint> payload;
[[vk::binding(9,0)]] StructuredBuffer<uint> ordinals;
[[vk::binding(10,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(11,0)]] RWStructuredBuffer<uint> speeds;
[[vk::binding(12,0)]] RWStructuredBuffer<float> flight;
[[vk::binding(13,0)]] RWStructuredBuffer<uint> errors;
[[vk::binding(14,0)]] StructuredBuffer<uint> nodes;
[[vk::binding(15,0)]] StructuredBuffer<float> emitter;
#define PARTICLE_RECEIVERS
#define PARTICLE_DYNAMICS
// Only analytic records are accepted by the particle stream.
#define samples pos
#include "../field_eval.slang"
#undef samples

float f(uint j) { return asfloat(cfg[j]); }
float3 pointAt(uint i) { return float3(pos[i*3],pos[i*3+1],pos[i*3+2]); }
float3 speedAt(uint i) { return float3(vel[i*3],vel[i*3+1],vel[i*3+2]); }
float3 faceAt(uint i) { return float3(faces[i],faces[i+1],faces[i+2]); }
float3 cap(float3 v,float m) { float l=length(v); return l>m ? v*(m/l) : v; }
void fail(uint code) {
#ifdef PHYSIKA_CPP
    errors[0]=max(errors[0],code);
#else
    uint old; InterlockedMax(errors[0],code,old);
#endif
}

#include "../laws/particles.slang"
float3 dragAcceleration(float3 velocity,float coefficient) {
    return coefficient==0 ? float3(0) : velocity*(-coefficient*length(velocity));
}

// TwoSum residual of the rounded addition s=a+b.
float3 sumTail(float3 a,float3 b,float3 s) {
    precise float3 e=s-a;
    precise float3 tail=(a-(s-e))+(b-e);
    return tail;
}

// Flight and penetration corrections update the same position.
void addPosition(inout float3 p,inout float3 low,float3 dx,float3 residual) {
    precise float3 q=p+dx;
    precise float3 r=sumTail(p,dx,q)+(low+residual);
    precise float3 high=q+r;
    low=sumTail(q,r,high);
    p=high;
}

struct Motion {
    float3 v,acc;
    float3 bend(float t) { return acc*(.5*t*t); }
    float3 travel(float t) {
        return v*t+bend(t);
    }
    // Keep the low bits between successive impacts. Only the final
    // stored point is rounded to a single float per coordinate.
    void advance(inout float3 p,inout float3 low,float t) {
        precise float3 dx=v*t;
        addPosition(p,low,dx,bend(t)+fma(v,float3(t),-dx));
    }
    float3 velocity(float t) { return v+acc*t; }
};
struct Hit { float t,depth; float3 n,wall; int face; float3 rate; bool interior; uint anchor; };
void edgeWeight(float3 a,float3 b,float3 u,float3 v,inout float best,inout float3 w) {
    float3 d=b-a;
    float t=dot(d,d)>0 ? saturate(-dot(a,d)/dot(d,d)) : 0;
    float3 r=a+d*t;
    if(dot(r,r)<best) { best=dot(r,r); w=lerp(u,v,t); }
}
// Test each edge from its two endpoints relative to the particle. The
// cyclic edge functions are opposite on a shared edge. Include the
// rounding interval on both sides (also covers a shared vertex).
float edgeSide(float3 a,float3 b,float3 axis) {
    float3 l=a.yzx*b.zxy,r=a.zxy*b.yzx;
    float e=dot(l-r,axis);
    float error=8*1.192093e-7*dot(abs(l)+abs(r),abs(axis));
    return abs(e)<=error ? 0 : e;
}
bool projected(float3 a,float3 b,float3 c,float3 axis,out float3 w) {
    w=float3(edgeSide(b,c,axis),edgeSide(c,a,axis),edgeSide(a,b,axis));
    float sum=w.x+w.y+w.z;
    if(any(w<0) || sum<=0) return false;
    w/=sum;
    return true;
}
float3 boundary(float3 a,float3 b,float3 c) {
    float3 x=float3(1,0,0),y=x.zxy,z=x.yzx,w=x;
    float best=dot(a,a);
    edgeWeight(a,b,x,y,best,w);
    edgeWeight(b,c,y,z,best,w);
    edgeWeight(c,a,z,x,best,w);
    return w;
}
// Cancel the common motion before discarding the low bits of
// p-x. One float of clearance can disappear in that subtraction.
float3 sheetGap(float3 p,float3 x,float3 speed,float time,float3 low,float clockTail) {
    precise float3 d=p-x;
    return (fma(-speed,float3(time),d)+sumTail(p,-x,d))-speed*clockTail+low;
}
float upperFloat(float x) {
    return asfloat(x==0 ? 1u : asuint(x)+(x<0 ? 0xffffffffu : 1u));
}
// Reuse exactly the same coordinates for the incident-face query.
struct SheetSample {
    float3 p,v,bend;
    float start,t,clockTail;
    float3 low;
    float3 offset(float3 x,float3 speed) {
        return sheetGap(p,x,speed,start,low,clockTail)+((v-speed)*t+bend);
    }
};
// A fused cross product can leave a spurious normal component when
// two large products cancel. Include the rounded product's residual.
float3 sheetArea(float3 a,float3 b) {
    float3 q=a.zxy*b.yzx;
    return fma(a.yzx,b.zxy,-q)-fma(a.zxy,b.yzx,-q);
}
// Project from the vertex with the least cancellation. A distant
// corner can hide a resolvable gap in the sweep or at storage.
float3 planeOrigin(float3 axis,float3 a,float3 b,float3 c,inout uint anchor) {
    float3 scale=abs(axis);
    uint off=anchor;
    if(dot(scale,abs(b))<dot(scale,abs(a))) { a=b; anchor=off+3; }
    if(dot(scale,abs(c))<dot(scale,abs(a))) { a=c; anchor=off+6; }
    return a;
}

// A moving vertex can round differently in the BVH and the sweep.
// Use the same broad-phase allowance when looking up support.
static const float sweepPadding=1e-5;
// A rim is not exposed where the orthogonal projection is covered by
// another incident coplanar face. Test at the candidate time, before
// comparing TOIs: independently rotating face bounds can differ by ULPs.
bool covered(SheetSample atTime,float3 axis,uint off,float3 witness,float radius) {
    float3 center=atTime.p+(atTime.v*atTime.t+atTime.bend);
    float time=atTime.start+atTime.t;
    for(uint node=0;node<cfg[28];) {
        uint base=9*node;
        float3 lo=asfloat(uint3(nodes[base],nodes[base+1],nodes[base+2]));
        float3 hi=asfloat(uint3(nodes[base+3],nodes[base+4],nodes[base+5]));
        if(any(center+radius<lo) || any(center-radius>hi)) {
            node=nodes[base+8];
            continue;
        }
        node++;
        for(uint j=nodes[base+6];j<nodes[base+7];j++) {
            uint other=21*j;
            if(other==off && any(witness!=0)) continue;
            float3 a=faceAt(other),b=faceAt(other+3),c=faceAt(other+6);
            float3 va=faceAt(other+9),vb=faceAt(other+12),vc=faceAt(other+15);
            float3 normal=unit(sheetArea(a-b+(va-vb)*time,a-c+(va-vc)*time));
            if(length(cross(normal,axis))>2e-6 || !any(normal!=0)) continue;
            float3 w;
            if(!projected(atTime.offset(a,va),atTime.offset(b,vb),atTime.offset(c,vc),normal,w)) continue;
            // For a departing point the projected face has to be
            // the support crossed by rounding, not just parallel.
            if(!any(witness!=0)) {
                // The departure face already passed this test at its
                // chosen anchor. Vertex zero may be much farther away.
                if(other==off) return true;
                // A nearly parallel neighbour may still be tilted.
                // Test its plane, oriented toward the departure side.
                if(dot(normal,axis)<0) normal=-normal;
                float3 gap=planeOrigin(normal,sheetGap(atTime.p,a,va,time,float3(0),0),
                    sheetGap(atTime.p,b,vb,time,float3(0),0),sheetGap(atTime.p,c,vc,time,float3(0),0),other);
                if(dot(normal,gap)<0 && dot(normal,gap+atTime.low)>=0) return true;
                continue;
            }
            // Every endpoint of the witness must be incident. Sharing
            // a distant vertex does not cover an otherwise exposed edge.
            bool incident=true;
            for(uint i=0;i<9;i+=3) {
                if(witness[i/3]==0) continue;
                float3 x=faceAt(off+i),v=faceAt(off+9+i);
                if(!((all(x==a) && all(v==va)) || (all(x==b) && all(v==vb)) ||
                   (all(x==c) && all(v==vc)))) incident=false;
            }
            if(incident) return true;
        }
    }
    return false;
}
// When the next substep no longer has the departure normal,
// rounding the stored centre must not put it behind its support.
// Even a finite radius can be smaller than one position ULP.
void storeOnSide(inout float3 p,Hit h,float time,float3 low) {
    float3 a=faceAt(h.anchor),v=faceAt(h.anchor+9);
    float3 gap=sheetGap(p,a,v,time,float3(0),0);
    float depth=-dot(h.n,gap);
    if(depth<=0) return;
    if(any(low!=0)) {
        // No edge witness here. The point may have moved over a
        // neighbour on the same sheet or left the sheet entirely.
        if(dot(h.n,gap+low)<0) return;
        SheetSample end={p,float3(0),float3(0),time,0,0,low};
        if(!covered(end,h.n,uint(h.face),float3(0),length(low)+sweepPadding)) return;
    }
    // The dominant normal may point along either the finest or
    // the coarsest coordinate. Compare outward-rounded corrections
    // along the three axes and take the shortest. Start at least
    // one float away, even when adding the deficit rounds back to p.
    float3 stored=p;
    float best=asfloat(0x7f800000u);
    for(uint k=0;k<3;k++) if(h.n[k]!=0) {
        float signN=h.n[k]<0 ? -1. : 1.;
        float x=signN*p[k], n=abs(h.n[k]);
        precise float y=max(upperFloat(x),x+depth/n);
        // Test the rounded coordinate as the next sweep will read
        // it. Comparing two rounded distances can hide a crossing.
        float3 q=p;
        q[k]=signN*y;
        if(dot(h.n,sheetGap(q,a,v,time,float3(0),0))<=0) y=upperFloat(y);
        if(y-x<best) {
            best=y-x;
            stored=p;
            stored[k]=signN*y;
        }
    }
    p=stored;
}
// Prefer the supporting face over a simultaneous rim. Resolve exact
// ties by geometry, motion and material, independent of BVH traversal.
bool precedes(Hit h,float t,bool interior,uint off) {
    if(h.face<0 || t<h.t) return true;
    if(t>h.t) return false;
    if(h.interior!=interior) return interior;
    for(uint i=0;i<21;i++) {
        uint x=asuint(faces[off+i]),y=asuint(faces[uint(h.face)+i]);
        if(x!=y) return x<y;
    }
    return false;
}
// Minimum normal component of the quadratic support over [0,span].
float lowerScale(float along,float bend,float span) {
    float t=bend>0 ? clamp(-.5*along/bend,0.,span) : span;
    return min(1.,1+t*(along+bend*t));
}

// For a boundary witness a vertex can enter the supporting plane.
// Its initial slack scales by 1+scale*t; bound the remaining terms
// after cancellation of the linear velocity by the plane gradient.
float vertexDrift(float3 offset,float3 relative,float3 linear,float3 quad,float span) {
    return dot(quad,offset)+dot(linear,relative)+min(0.,span*dot(quad,relative));
}

// Outward rounding for a separating plane. TwoSum and the fused
// product residual tell us when round-to-nearest fell short. Widen
// by one ULP only then, so exactly representable tangencies survive.
float sumUp(float a,float b) {
    precise float s=a+b;
    precise float t=s-a;
    precise float residual=(a-(s-t))+(b-t);
    return residual>0 ? upperFloat(s) : s;
}
float productUp(float a,float b) {
    precise float product=a*b;
    return fma(a,b,-product)>0 ? upperFloat(product) : product;
}
float dotUp(float3 a,float3 b) {
    return sumUp(sumUp(productUp(a.x,b.x),productUp(a.y,b.y)),productUp(a.z,b.z));
}

float3 offsetUp(float3 speed,float time,float3 x) {
    return float3(sumUp(productUp(speed.x,time),-x.x),sumUp(productUp(speed.y,time),-x.y),
                  sumUp(productUp(speed.z,time),-x.z));
}

// Pick a fixed axis normal to the swept rim at the candidate time.
// Bound the interval on which it separates ALL three moving vertices.
// Its construction need not be exact. The verification rounds outward,
// including subtraction in the moving frame. For 0 <= s <= dt,
// vertex approach <= initial + s*(speed + max(0,-n.acc)*dt/2).
// A distant vertex may enter the slab later. Advance to that interval
// and recompute the support instead of treating it as a hit now.
float rimHorizon(SheetSample launch,Motion m,float dt,float radius,uint off,float3 axis,float t) {
    float squared=dotUp(axis,axis);
    if(!(squared>0)) return 0;
    float norm=sqrt(squared);
    if(fma(-norm,norm,squared)>0) norm=upperFloat(norm);
    float load=productUp(max(0.,dotUp(-m.acc,axis)),.5*dt);
    float extent=productUp(radius,norm);
    float3 orient=sign(axis),b=m.v*orient;
    float until=dt;
    bool clear=true;
    for(uint j=0;j<9;j+=3) {
        float3 a=faceAt(off+j+9)*orient;
        float3 relative=float3(sumUp(a.x,-b.x),sumUp(a.y,-b.y),sumUp(a.z,-b.z));
        float speed=dotUp(relative,abs(axis));
        // Bound the same starting separation as SheetSample.offset.
        float3 origin=offsetUp(a,launch.start,launch.p*orient);
        float3 residual=offsetUp(a,launch.clockTail,launch.low*orient);
        float shift=sumUp(dotUp(origin,abs(axis)),dotUp(residual,abs(axis)));
        float initial=sumUp(dotUp(faceAt(off+j),axis),sumUp(shift,extent));
        float inward=sumUp(speed,load);
        float bound=sumUp(initial,productUp(dt,max(0.,inward)));
        // Equality at the end of an inward flight is a real impact.
        if(bound<0 || (bound==0 && speed<=0 && load==0)) continue;
        if(!(initial<0 && inward>0)) return 0;
        clear=false;
        float end=min(dt,-initial/inward);
        // Verify the quotient too, independently of division rounding.
        if(sumUp(initial,productUp(end,inward))>=0) end=t+.5*(end-t);
        if(!(sumUp(initial,productUp(end,inward))<0)) return 0;
        until=min(until,end);
    }
    return clear ? upperFloat(dt) : until;
}

// Conservative advancement against the separating plane of a moving
// triangle. Re-evaluate all three vertex speeds after every safe step.
// previous: the face that it comes from, -1: none, `glance`: none, and what it can't resolve is no fault, since nobody goes there yet.
static const int glance=-2;
Hit traceSheet(float3 p,Motion m,float start,float dt,float finish,float radius,int previous,float3 side,
               float3 low=float3(0),float clockTail=0) {
    Hit h={dt,0,float3(0),float3(0),-1,float3(0),false,0};
    if(dt<=0) return h;
    // A failed bound beyond the first impact belongs to a trajectory
    // we will discard. Retain the earliest unresolved time until the
    // complete reduction so traversal order cannot decide a refusal.
    float unresolved=dt+1;
    float3 end=p,endLow=low;
    m.advance(end,endLow,dt);
    float inflate=radius+length(m.acc)*dt*dt/8+sweepPadding;
    for(uint node=0;node<cfg[28];) {
        uint a0=9*node;
        float3 lo=asfloat(uint3(nodes[a0],nodes[a0+1],nodes[a0+2]));
        float3 hi=asfloat(uint3(nodes[a0+3],nodes[a0+4],nodes[a0+5]));
        if(any(max(p,end)+inflate<lo) || any(min(p,end)-inflate>hi)) {
            node=nodes[a0+8];
            continue;
        }
        node++;
        for(uint j=nodes[a0+6];j<nodes[a0+7];j++) {
            uint off=21*j;
            float3 va=faceAt(off+9),vb=faceAt(off+12),vc=faceAt(off+15);
            float3 pa=faceAt(off),pb=faceAt(off+3),pc=faceAt(off+6);
            bool translation=all(va==vb) && all(va==vc);
            float t=0;
            float3 separating=0;
            bool endpoint=false;
            for(uint iter=0;iter<=128;iter++) {
                if(iter==128) { unresolved=min(unresolved,t); break; }
                float3 bend=m.bend(t),v=m.velocity(t);
                float time=endpoint ? finish : start+t;
                // Subtract velocities before integrating. Common motion
                // must not inflate the plane's uncertainty or erase a gap.
                float3 relative=(m.v-va)*t;
                SheetSample atTime={p,m.v,bend,start,t,clockTail,low};
                if(endpoint) {
                    atTime.p=end; atTime.start=time;
                    atTime.t=0; atTime.bend=0;
                    atTime.clockTail=0; atTime.low=0;
                }
                float3 a=atTime.offset(pa,va),b=atTime.offset(pb,vb),c=atTime.offset(pc,vc);
                float3 ab=pa-pb+(va-vb)*time,ac=pa-pc+(va-vc)*time;
                float3 area=sheetArea(ab,ac);
                float3 axis=unit(area);
                uint anchor=off;
                float3 origin=a;
                if(translation) origin=planeOrigin(axis,a,b,c,anchor);
                float plane=dot(axis,origin);
                // A conservative bound beyond the step only admits
                // a hit if the stored endpoint actually reaches the
                // moving plane, including on a deforming triangle.
                if(endpoint && plane*dot(axis,separating)>0) break;
                float3 w;
                bool interior=projected(a,b,c,axis,w);
                // Until slab entry, the swept face plane separates the
                // entire triangle. Advance to that same time on both sides
                // of a seam, even if the projection crosses it in flight.
                float planeError=4.768372e-7*(radius+dot(abs(axis),abs(relative)+abs(bend)+abs(va)*start+abs(origin)));
                if(endpoint) planeError=max(planeError,abs(plane));
                bool support=interior || (dot(area,area)>0 && (radius==0 || abs(plane)>radius+planeError));
                if(!support) w=boundary(a,b,c);
                else if(!interior && !translation) {
                    // Affine continuation of the moving plane. These
                    // weights need not be positive and never drive a hit.
                    float s=dot(cross(-a,ac),area)/dot(area,area);
                    float u=dot(cross(ab,-a),area)/dot(area,area);
                    w=float3(1-s-u,s,u);
                }
                float3 delta=support ? axis*plane : a*w.x+b*w.y+c*w.z;
                float d=support ? abs(plane) : length(delta);
                // A point can round onto or just past the plane at impact.
                // Keep the last proven side inside the rounding envelope.
                float3 wall=translation ? va : va*w.x+vb*w.y+vc*w.z;
                // At a point crossing, evaluate the edge functions at
                // the plane root within the conservative advancement interval.
                // Apply even sub-ULP time corrections in relative space.
                if(!endpoint && radius==0 && t>0 && support && d<=planeError) {
                    float vn=dot(axis,v-wall);
                    if(vn!=0) {
                        float shift=-plane/vn;
                        // A resolvable interval still needs conservative
                        // advancement. A tangent extrapolation over it
                        // could invent an impact on a turning trajectory.
                        float timeError=4.768372e-7*t;
                        // For uniform relative motion the root is exact.
                        // Re-advancing by the residual can repeat forever
                        // when the vertex offsets round back to the same float.
                        bool linear=translation && all(m.acc==0);
                        if(!linear && t<dt && shift>timeError && dot(axis,separating)*vn<0) {
                            planeError=0;
                        } else if((linear || abs(shift)<=timeError) && shift<=dt-t && shift>=-t) {
                            float3 refined;
                            interior=projected(a+(v-va)*shift,b+(v-vb)*shift,c+(v-vc)*shift,axis,refined);
                            if(interior) {
                                w=refined;
                                wall=translation ? va : va*w.x+vb*w.y+vc*w.z;
                            }
                        }
                    }
                }
                float3 direction=support ? (plane<0 ? -axis : axis) : (d>0 ? delta/d : separating);
                // A point has no cylindrical rim. A plane crossing outside
                // the triangle starts a new interval on the departure side.
                if((d==0 && t==0) || (support && !interior && d<=planeError)) {
                    // A zero-radius contact can persist across a frame or
                    // restart. Use the departure side, or oppose the load
                    // when there is no normal motion.
                    direction=unit(area);
                    float departure=dot(direction,v-wall);
                    if(departure<0 || (departure==0 &&
                        (interior ? dot(direction,m.acc)>0 : dot(direction,m.acc)<0)))
                        direction=-direction;
                }
                float tolerance=planeError;
                if(!support) {
                    // Bound the projected rounding of the convex combination
                    // at the witness. Eight float epsilons cover 16 unit
                    // roundoffs (offset, interpolation and dot, including
                    // cancellation in the starting offset). A vertex with
                    // zero weight contributes no uncertainty.
                    float3 extent=abs(a)*w.x+abs(b)*w.y+abs(c)*w.z;
                    float3 motion=abs(va)*w.x+abs(vb)*w.y+abs(vc)*w.z;
                    float3 driftDistance=abs(m.v-va)*w.x+abs(m.v-vb)*w.y+abs(m.v-vc)*w.z;
                    tolerance=9.536744e-7*(radius+dot(abs(direction),
                        extent+2*(motion*start+driftDistance*t+abs(bend))));
                }
                float3 n=direction;
                // A rounded contact centre can still overlap another
                // triangle on the same rim or seam. If the correction
                // rounds straight back to p, only discard the depth.
                // Sweep with this triangle's own speed, load and normal
                // so an approach or a later return still produces a hit.
                if(t==0 && previous>=0 && d<radius && dot(n,side)>0 &&
                   all(p+n*(radius-d)==p)) d=radius;
                if(t==0 && previous>=0 && (int(off)==previous ||
                    (interior && d<=tolerance && abs(dot(axis,side))>.999999))) {
                    // Carry only the side of a supporting face. Its own
                    // normal must determine both response and clearance.
                    n=interior ? (dot(axis,side)<0 ? -axis : axis) : side;
                    d=max(radius,dot(n,delta));
                } else if(t>0 && (interior || !support) && d<=tolerance && dot(n,separating)<0) {
                    n=-n;
                    d=-d;
                }
                if(!(dot(n,n)>0)) { unresolved=min(unresolved,t); break; }
                float gap=max(0.,d-radius);
                // Subtract first for both advancement and response. Two
                // world-space dots can lose the closing speed to a common
                // boost and advance past the slab in a single iteration.
                float speed=max(dot(n,va-v),max(dot(n,vb-v),dot(n,vc-v)));
                float3 acc=m.acc;
                float inward=max(0.,-dot(acc,n));
                float3 rate=0;
                if(!translation && (speed>dot(n,wall-v) || (support && !interior)) && dot(area,area)>0) {
                    // Follow the moving supporting plane. For e=b-a,
                    // N(s).e(s) must have zero first derivative, likewise
                    // for c-a. The second-order term follows the face area.
                    float3 du=va-vb,dv=va-vc;
                    float3 gradient=(dot(n,-du)*cross(ac,area)
                                    +dot(n,-dv)*cross(area,ab))/dot(area,area);
                    rate=gradient-n*dot(n,gradient);
                    float3 change=cross(du,ac)+cross(ab,dv);
                    float scale=dot(area,change)/dot(area,area);
                    float3 linear=gradient+scale*n;
                    float3 quad=cross(du,dv)*(dot(n,area)/dot(area,area));
                    // Bound clearance for N(s)=n+linear*s+quad*s^2.
                    // The normal component must remain positive. Bound
                    // |N| by N.n + |N_tangent|^2/(2 N.n), including
                    // shrinking faces. Use only this bound for advancement.
                    float span=dt-t;
                    float along=dot(n,linear),bend=dot(n,quad);
                    float lower=lowerScale(along,bend,span);
                    float drift=0;
                    if(!support || (interior && !all(w>0))) {
                        if(1+scale*span<0) lower=0;
                        drift=min(0.,min(vertexDrift(a-delta,wall-va,linear,quad,span),
                                  min(vertexDrift(b-delta,wall-vb,linear,quad,span),
                                      vertexDrift(c-delta,wall-vc,linear,quad,span))));
                    }
                    if(lower>0) {
                        float3 endRate=rate+(quad-n*bend)*span;
                        float rotation=max(dot(rate,rate),dot(endRate,endRate))/lower;
                        float3 rel=v-wall;
                        float load=dot(n,acc)+min(0.,dot(linear,acc)*span)
                                     +min(0.,dot(quad,acc)*span*span);
                        float curvature=radius*rotation-2*(drift+dot(linear,rel)+min(0.,dot(quad,rel)*span))
                                        -load;
                        speed=dot(n,-rel);
                        gap*=lower;
                        inward=max(0.,curvature);
                    } else if(d<=radius+tolerance && lower<=0) {
                        unresolved=min(unresolved,t); break;
                    }
                }
                if((interior || !support) && d<=radius+tolerance) {
                    // At a boundary, retreating vertices do not accelerate
                    // the support. Only the witness drives physical response.
                    float localSpeed=dot(n,wall-v);
                    // Projection against a moving support can leave
                    // a sub-ULP inward component after adding wall speed.
                    // Do not apply the same inelastic impulse indefinitely.
                    if(t==0 && int(off)==previous && inward==0 &&
                       speed<=4.768372e-7*dot(abs(n),abs(v)+abs(wall))) break;
                    float turn=2*dot(rate,wall-v)+radius*dot(rate,rate);
                    if(d>=radius-tolerance && localSpeed<=0) {
                        // Test the minimum of the concave clearance bound
                        // in distance units. Projection roundoff can leave
                        // both velocity and acceleration nonzero at rest,
                        // with a return time smaller than one time ULP.
                        float remaining=dt-t;
                        if(speed<=0 && remaining*(speed+.5*inward*remaining)<=tolerance) break;
                        // On a translating plane a residual inward load
                        // can be projected again. A rotating support still
                        // needs a bound on its higher-order motion.
                        if(localSpeed==0 && (dot(n,acc)>=turn ||
                           (!translation && t==0 && int(off)==previous))) {
                            if(.5*inward*(dt-t)*(dt-t)>tolerance) {
                                unresolved=min(unresolved,t); break;
                            }
                            break;
                        }
                    }
                    if(localSpeed>=0 || d<radius-tolerance) {
                        // A rounding interval admits a candidate, not
                        // an impulse across a provably clear rim.
                        if(!interior && radius>0) {
                            float3 rel=v-wall;
                            float scale=max(abs(rel.x),max(abs(rel.y),abs(rel.z)));
                            if(scale>0) rel/=scale;
                            float3 edge=w.x==0 ? pb-pc+(vb-vc)*time : (w.y==0 ? ac : ab);
                            float3 test=any(w==1) ? sheetArea(rel,sheetArea(delta,rel)) : sheetArea(edge,rel);
                            if(dot(test,delta)<0) test=-test;
                            float safe=rimHorizon(atTime,m,dt,radius,off,test,t);
                            if(safe>h.t) break;
                            if(safe>t) {
                                separating=unit(test);
                                t=safe;
                                continue;
                            }
                        }
                        if(!interior && covered(atTime,axis,off,w,radius+tolerance)) break;
                        if(!precedes(h,t,interior,off)) break;
                        h.interior=interior; h.anchor=anchor;
                        h.t=t; h.depth=max(0.,radius-d); h.n=n;
                        h.wall=wall; h.face=int(off); h.rate=rate;
                        break;
                    }
                }
                if(inward==0 && speed<=0) break;
                float root=sqrt(speed*speed+2*inward*gap);
                float step= speed<0 ? (root-speed)/inward : 2*gap/(root+speed);
                if(t+step>h.t) {
                    // A point can round onto the plane when its position
                    // is stored at the substep boundary. Test that endpoint
                    // while we still know the approach side.
                    if(radius!=0 || h.t<dt || t>=dt) break;
                    float clockError=abs(finish-(start+dt));
                    float3 drift=max(abs(va),max(abs(vb),abs(vc)))*clockError;
                    float rounding=dot(abs(n),1.192093e-7*abs(end)+drift);
                    if(gap-(dt-t)*(speed+.5*inward*(dt-t))>tolerance+rounding) break;
                    endpoint=true;
                    separating=n;
                    t=dt;
                    continue;
                }
                if(!(t+step>t)) { unresolved=min(unresolved,t); break; }
                separating=n;
                t+=step;
            }
        }
    }
    if(unresolved<=h.t && previous!=glance) fail(1);
    return h;
}

// Frame boundaries are exact integers throughout the supported range.
// Subtract before clipping so nearby endpoints retain all their bits.
float localTime(uint index) { return life[index]-float(cfg[26]-1); }
bool alive(uint i,float time) { return localTime(3*i)<=time && localTime(3*i+1)>time; }
float3 memory3(uint j) { return float3(flight[j],flight[j+1],flight[j+2]); }
void remember(uint j,float3 v) {
    flight[j]=v.x; flight[j+1]=v.y; flight[j+2]=v.z;
}
// Rotation with x forward and z as near to `up` as it goes. Both have length 1.
void face(uint id,float3 x,float3 up) {
    float3 y=unit(cross(up,x));
    if(dot(y,y)==0) y=unit(cross(abs(x.z)<.9 ? float3(0,0,1) : float3(0,1,0),x));
    float3 z=cross(x,y);
    // Convert the orthonormal frame using its largest quaternion component.
    float4 diag=float4(1+x.x+y.y+z.z,1+x.x-y.y-z.z,1-x.x+y.y-z.z,1-x.x-y.y+z.z);
    float4 q=float4(diag.x,y.z-z.y,z.x-x.z,x.y-y.x);
    if(diag.y>max(diag.x,max(diag.z,diag.w))) q=float4(q.y,diag.y,x.y+y.x,x.z+z.x);
    else if(diag.z>diag.x && diag.z>diag.w) q=float4(q.z,x.y+y.x,diag.z,y.z+z.y);
    else if(diag.w>diag.x) q=float4(q.w,x.z+z.x,y.z+z.y,diag.w);
    q=normalize(q);
    flight[id]=q.x; remember(id+1,q.yzw);
}

// The birds of this step, near ones first: start(), then candidate(p,c) until it gives cfg[1], the number of all. It leaves out only
// birds whose squared distance from p is above c, and may give others that are, dead ones and the bird itself.
// Visit the nearer side first and reconsider the farther side against the
// current cutoff. The 10-million-row input limit needs at most 20 splits.
struct Search {
    uint3 pending[24];
    uint depth,lo,hi;
    [mutating] void start() { depth=0; lo=0; hi=cfg[1]; }
    [mutating] uint candidate(float3 p,float cutoff) {
        while(lo>=hi) {
            if(depth==0) return cfg[1];
            uint3 range=pending[--depth];
            if(asfloat(range.z)<=cutoff) { lo=range.x; hi=range.y; }
        }
        if(hi-lo<=12) return ordinals[lo++];
        uint mid=(lo+hi)/2,encoded=ordinals[mid],axis=encoded>>30,k=encoded&0x3fffffffu;
        float delta=p[axis]-pos[3*k+axis];
        uint2 left=uint2(lo,mid),right=uint2(mid+1,hi);
        uint2 nearRange=delta<0 ? left : right;
        if(delta*delta<=cutoff)
            pending[depth++]=uint3(delta<0 ? right : left,asuint(delta*delta));
        lo=nearRange.x; hi=nearRange.y;
        return k;
    }
};

#include "../laws/birds.slang"

// A translating, frictionless plane leaves tangential flight unchanged.
// Its quadratic Bezier hull must stay over the triangle. Bound all the
// normal excursions by the first apex and exclude other swept triangles
// before replacing the convergent series by its resting tangent.
bool clearReturns(Hit h,float3 p,float3 v,float3 a,float start,float dt,
                  float radius,float speed,float inward) {
    uint off=uint(h.face);
    if(any(faceAt(off+9)!=h.wall) || any(faceAt(off+12)!=h.wall) || any(faceAt(off+15)!=h.wall)) return false;
    float3 u=v-h.n*speed;
    float3 mid=p+u*(.5*dt),end=p+(u+(a+h.n*inward)*(.5*dt))*dt;
    float3 x0=faceAt(off),x1=faceAt(off+3),x2=faceAt(off+6);
    float3 axis=unit(sheetArea(x0-x1,x0-x2));
    for(uint k=0;k<2;k++) {
        float3 w;
        float3 q=(k==0 ? mid : end)-h.wall*(start+(k==0 ? .5*dt : dt));
        if(!projected(q-x0,q-x1,q-x2,axis,w) || any(w<=0)) return false;
    }
    float pad=radius+.5*speed*speed/inward+1e-5;
    float3 lo=min(p,min(mid,end))-pad,hi=max(p,max(mid,end))+pad;
    for(uint node=0;node<cfg[28];) {
        uint j=9*node;
        float3 low=asfloat(uint3(nodes[j],nodes[j+1],nodes[j+2]));
        float3 high=asfloat(uint3(nodes[j+3],nodes[j+4],nodes[j+5]));
        if(any(hi<low) || any(lo>high)) { node=nodes[j+8]; continue; }
        for(uint i=nodes[j+6];i<nodes[j+7];i++) {
            if(21*i==off) continue;
            // Coplanar neighbours of the same translating sheet
            // cannot interrupt flight above its supporting plane.
            bool behind=true;
            float3 lower=faceAt(21*i),upper=lower;
            for(uint k=21*i;k<21*i+9;k+=3) {
                if(any(faceAt(k+9)!=h.wall) || dotUp(faceAt(k)-x0,h.n)>0)
                    behind=false;
                float3 x=faceAt(k)+faceAt(k+9)*start,y=x+faceAt(k+9)*dt;
                lower=min(lower,min(x,y));
                upper=max(upper,max(x,y));
            }
            if(all(hi>=lower) && all(lo<=upper) &&
               (!behind || any(faceAt(21*i+18)!=faceAt(off+18)))) return false;
        }
        node++;
    }
    return true;
}

// After an inelastic projection onto n the new tangent may point
// back into a simultaneous support. Resolve both constraints along
// their intersection. A third independent face can close that line.
// A separating direction releases its support without an impulse.
float3 constrainTangent(float3 x,float3 n,float3 first,float3 second) {
    if(dot(x,first)>=0 && dot(x,second)>=0) return x;
    for(uint j=0;j<2;j++) {
        float3 wall=j==0 ? first : second;
        if(dot(x,wall)>=0) continue;
        float3 edge=cross(n,wall);
        float norm2=dot(edge,edge);
        if(norm2==0) return x;
        float3 slide=edge*(dot(edge,x)/norm2);
        if(dot(slide,j==0 ? second : first)>=0) return slide;
    }
    return float3(0);
}

[shader("compute")]
[numthreads(128,1,1)]
void particle_step(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x+cfg[33],n=cfg[1];
    if(i>=n) return;
    // Four byte-plane deltas per word. Handle planes straddling a
    // word boundary when the particle count is not a multiple of four.
    if(cfg[32]==3) {
        for(uint k=0;k<3;k++) {
            uint word=i+k*n,dp=0,dv=0;
            for(uint b=0;b<4;b++) {
                uint j=word*4+b,plane=j/n,row=j%n;
                uint src=3*row+plane/4,shift=8*(plane%4);
                uint a=asuint(pos[src])>>shift,c=asuint(vel[src])>>shift;
                if(row!=0) {
                    a-=asuint(pos[src-3])>>shift;
                    c-=asuint(vel[src-3])>>shift;
                }
                dp|=(a&255)<<(8*b);
                dv|=(c&255)<<(8*b);
            }
            result[word]=dp;
            speeds[word]=dv;
        }
        return;
    }
    if(cfg[32]==4) {
        // Mesh and map samples are in frame-one space. Place each birth
        // at its fractional source transform and inherit source velocity.
        float birth=life[3*i];
        uint j=uint(min(ceil(birth),float(cfg[35])))-1;
        for(uint axis=0;axis<3;axis++) {
            uint a=9*j+axis,b=3*i+axis;
            result[b]=asuint(pos[b]+emitter[a]+(birth-j)*emitter[a+3]);
            speeds[b]=cfg[5]!=0 ? asuint(vel[b]+emitter[a+6]) : 0;
        }
        return;
    }
    float begin=float(cfg[34])/cfg[3],end=float(cfg[34]+1)/cfg[3];
    float from=max(begin,localTime(3*i)),to=min(end,localTime(3*i+1));
    float3 p=pointAt(i),v=speedAt(i);
    if(to>from && cfg[5]!=0) {
        float start=from*f(9),finish=to*f(9);
        // Use the same rounded clock at both ends. Repeating a
        // rounded quotient can accumulate a fictitious relative gap.
        // A substep shorter than the smallest float cannot advance.
        float dt=f(9)/cfg[3]>0 ? finish-start : 0;
        float mass=f(10)*(cfg[7]!=0?max(sizes[i],1e-8):1.);
        float3 a=float3(f(17),f(18),f(19));
        if(cfg[5]==2) a=steer(i,p,v,from,start,dt);
        float3 field=0;
        if(cfg[30]>0) {
            field=evaluateFields(cfg[30],p,v,float3(0),0,i,n,0)/mass;
            a+=field;
        }
        if(cfg[5]==2) orient(i,v+a*dt,a,dt);
        float brown=cfg[5]==1 ? f(13) : 0;
        float drag=cfg[5]==1 && f(11)>0 ? dragCoefficient(f(11),sizes[i])/mass : 0;
        // Midpoint travel uses the initial acceleration. Evaluate forces
        // at the predicted half step for the full velocity update.
        Motion m={v,a+dragAcceleration(v,drag)};
        if(brown>0) {
            m.acc+=brownianForce(brown,cfg[27],i,0,dt)/mass;
            a+=brownianForce(brown,cfg[27],i,1,dt)/mass;
        }
        if(drag>0) a+=dragAcceleration(m.velocity(.5*dt),drag);
        // Damp takes a share of the velocity of the active substep. A collision
        // samples that change at the time of impact. Carry the same acceleration
        // through the remaining flight so the wall impulse is independent of it.
        float share=cfg[5]==1 && f(12)>0 ? dampedShare(f(12),dt) : 0;
        float radius=cfg[6]!=0 ? sizes[i] : 0.;
        Hit h=traceSheet(p,m,start,dt,finish,radius,-1,float3(0));
        // A field behind the first contact cannot accelerate the incoming
        // path. Evaluate once before projecting the contact response.
        if(cfg[30]>0 && cfg[5]==1) {
            float halfStep=.5*h.t;
            // Free midpoint integration uses the launch tangent. Before
            // an impact the sample must stay on the swept trajectory.
            float3 offset=h.face<0 ? v*halfStep : m.travel(halfStep);
            a+=evaluateFields(cfg[30],p+offset,m.velocity(halfStep),float3(0),3,i,n,0)/mass-field;
        }
        float3 freeVelocity=v+a*dt;
        if(share>0 && dt>0) a-=freeVelocity*(share/dt);
        float3 low=0;
        m.advance(p,low,h.t);
        // Predict the end velocity at launch. Every new impact
        // replaces that prediction with the next arc's endpoint.
        m.acc=a;
        v=freeVelocity*(1-share);
        float3 first=0,second=0,supportVelocity=0;
        float clockTail=0;
        int previous=-1;
        for(uint bounce=0;h.face>=0;bounce++) {
            // Use the sweep clock except within one time ULP of the
            // boundary. There, anchor to the next substep so repeated
            // bounces cannot put a departing point behind its wall.
            v=m.velocity(h.t);
            float remaining=dt-h.t;
            float hitTime=remaining<=upperFloat(finish)-finish ? finish-remaining : start+h.t;
            // Keep the residual of start+h.t on the same footing as
            // position. A rounded clock alone moves a fast wall by
            // more than the gap between it and the particle.
            precise float consumed=hitTime-start;
            precise float missed=(start-(hitTime-consumed))+(h.t-consumed);
            clockTail+=missed;
            // At the boundary the next query sees only the stored
            // position and time. Project against those coordinates.
            if(remaining==0) { low=0; clockTail=0; }
            if(h.interior) {
                float3 offset=sheetGap(p,faceAt(h.anchor),faceAt(h.anchor+9),hitTime,low,clockTail);
                // At a substep boundary the next sweep no longer has
                // the previous normal. Keep a rebounding point on its
                // departure side through the rounded plane evaluation.
                float clearance=radius;
                if(radius==0 && faces[h.face+18]>0 && any((abs(h.n)>0) & (abs(h.n)<1))) {
                    float error=4.768372e-7*dot(abs(h.n),abs(offset)+
                        abs(faceAt(h.anchor+9))*hitTime);
                    // The plane evaluation can lose many bits to a distant
                    // corner. Bound its correction by the rounding scale
                    // of the stored point as well as the local projection.
                    error=min(error,1.192093e-7*dot(abs(h.n),abs(p)));
                    float outgoing=(-dot(v-h.wall,h.n)-faces[h.face+20])*faces[h.face+18];
                    if(outgoing>0 && outgoing*(dt-h.t)<=error) clearance=error;
                }
                h.depth=max(0.,clearance-dot(h.n,offset));
                // A moving plane can lie between floats. If the rounded
                // projection still penetrates, round onto the departure
                // side at storage. Keep world-position uncertainty out
                // of the physical gap.
                float3 correction=h.n*h.depth;
                if(h.depth>0 && h.t==0 && dot(first,h.n)<0 &&
                   all(supportVelocity==h.wall) && all(h.rate==0)) {
                    // Correct along the previous support. A normal-only
                    // correction can alternate forever in a narrow V
                    // when its upward component rounds away.
                    float3 along=cross(first,cross(h.n,first));
                    float gain=dot(along,h.n);
                    if(gain>0) {
                        float3 shift=along*(h.depth/gain);
                        if(length(shift)<=9.536744e-7*(radius+length(p)))
                            correction=shift;
                    }
                }
                addPosition(p,low,correction,float3(0));
                if(remaining==0) low=0;
                if(h.depth>0 && remaining==0)
                    storeOnSide(p,h,hitTime,float3(0));
            } else addPosition(p,low,h.n*h.depth,float3(0));
            float3 rel=v-h.wall;
            float normal=dot(rel,h.n);
            float sticky=faces[h.face+20];
            float rebound=normal;
            if(normal<0) {
                rebound=sticky>0 ? stickyRebound(-normal,faces[h.face+18],sticky) : -normal*faces[h.face+18];
                v=h.wall+(rel-h.n*normal)*(1-faces[h.face+19])+h.n*rebound;
            }
            dt=remaining; start=hitTime;
            // A resting constraint cancels relative acceleration, including
            // drag against a moving support. Keep resolvable rebounds.
            float turn=2*dot(h.rate,h.wall-v)+(cfg[6]!=0?sizes[i]:0.)*dot(h.rate,h.rate);
            float inward=turn-dot(a,h.n);
            float outSpeed=max(0.,dot(v-h.wall,h.n));
            float resolution=1.192093e-7*dot(abs(p),abs(h.n));
            bool settle=inward>0 && outSpeed*outSpeed<=2*inward*resolution;
            // Even at the origin (zero coordinate ULP), successive
            // damped returns take finite time: sum 2*u*e^k / inward.
            float loss=1-faces[h.face+18];
            if(!settle && previous==h.face && h.interior && loss>0 && outSpeed>0 &&
               2*outSpeed<inward*dt*loss && faces[h.face+19]==0 && sticky==0)
                settle=clearReturns(h,p,v,a,start,dt,radius,outSpeed,inward);
            previous=h.face;
            if(settle) {
                v-=h.n*dot(v-h.wall,h.n);
                a+=h.n*inward;
                rebound=0;
            }
            // Combine simultaneous resting planes in their common
            // translating frame. Keep sweeping after the projection,
            // including against independently moving or rotating walls.
            bool resting=rebound==0 && h.interior && all(h.rate==0);
            if(!resting || h.t>0 || any(h.wall!=supportVelocity)) {
                first=0;
                second=0;
            }
            if(resting) {
                if(any(first!=0)) {
                    float3 tangent=v-h.wall;
                    if(dot(tangent,first)<0 || dot(tangent,second)<0) {
                        tangent=constrainTangent(tangent,h.n,first,second);
                        v=h.wall+tangent;
                    }
                    if(dot(tangent,first)>0) first=0;
                    if(dot(tangent,second)>0) second=0;
                    if(inward>=0) a=constrainTangent(a,h.n,first,second);
                }
                second=first;
                first=h.n;
                supportVelocity=h.wall;
            }
            m.v=v;
            m.acc=a;
            v=m.velocity(dt);
            if(dt<=0) break;
            if(bounce==31) { fail(2); break; }
            Hit next=traceSheet(p,m,start,dt,finish,radius,h.face,h.n,low,clockTail);
            m.advance(p,low,next.t);
            if(next.face<0 && h.interior && all(h.rate==0) && any(low!=0))
                storeOnSide(p,h,finish,low);
            h=next;
        }
    }
    if(!all(isfinite(p)) || !all(isfinite(v))) fail(4);
    for(uint j=0;j<3;j++) { result[3*i+j]=asuint(p[j]); speeds[3*i+j]=asuint(v[j]); }
}
