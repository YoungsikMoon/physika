// SPDX-License-Identifier: MIT OR Apache-2.0
struct Params {
    uint passId, start, count, leaves;
    float dt, shell, begin, frac;
    uint wallCount;
    uint vertices, solids;
    uint roundIndex, rounds, nodeLimit, fields;
    uint stride, first;
    float elapsed;
    uint laneWidth;
    float ox,oy,oz,slack;
    uint batchSize, rowBase, pairLimit, crossingBase, sheets;
};
struct Edge { uint a,b; float rest, compliance, initial, duration; uint mode,c,d; float fraction,projection,limit,maxForce,compression,tensionDamping,compressionDamping; };
[[vk::binding(0,0)]] StructuredBuffer<Params> args;
[[vk::binding(1,0)]] RWStructuredBuffer<float> pos;
[[vk::binding(2,0)]] RWStructuredBuffer<float> old;
[[vk::binding(3,0)]] RWStructuredBuffer<float> vel;
[[vk::binding(4,0)]] StructuredBuffer<float> weight;
[[vk::binding(5,0)]] StructuredBuffer<Edge> edges;
[[vk::binding(6,0)]] StructuredBuffer<uint> faces;
[[vk::binding(7,0)]] StructuredBuffer<uint2> offsets;
[[vk::binding(8,0)]] StructuredBuffer<uint> incident;
struct Bounds { float lx,ly,lz,hx,hy,hz; };
[[vk::binding(9,0)]] StructuredBuffer<uint> order;
[[vk::binding(10,0)]] RWStructuredBuffer<Bounds> tree;
[[vk::binding(11,0)]] RWStructuredBuffer<float> correction;
[[vk::binding(12,0)]] StructuredBuffer<float> dist;
[[vk::binding(13,0)]] StructuredBuffer<float> normal;
[[vk::binding(14,0)]] StructuredBuffer<float> wall;
[[vk::binding(15,0)]] StructuredBuffer<float> pinStart;
[[vk::binding(16,0)]] StructuredBuffer<float> pinEnd;
struct Node {
    float x,y,z,goal,h2;
    float farPin,farSpan,closure; uint partners;
    float anchor,span,compliance; uint chamber,first,end,patchRoot;
    float goalDamping,radius,airDrag; uint aeroCount; float pressureWeight;
};
[[vk::binding(17,0)]] StructuredBuffer<Node> rest;
struct Fabric { float density, stretch, bend, friction, shell, wx, wy, wz;
    float selfGap, selfFriction, entrainment, pressure, ax, ay, az, diffusion; uint backfaceCull; float drag,aero,ballStiff,ballDamp; uint ballCount; float contactDrag,angularDamping; uint includePartnerShell; float unresolvedSteps; float traction,fieldVelocity; };
[[vk::binding(18,0)]] StructuredBuffer<Fabric> materials;
[[vk::binding(19,0)]] StructuredBuffer<uint> owner;
float3 restAt(uint i) { return float3(rest[i].x,rest[i].y,rest[i].z); }
float3 pointAt(uint i) { return float3(pos[3*i],pos[3*i+1],pos[3*i+2]); }
float3 previousAt(uint i) { return float3(old[3*i],old[3*i+1],old[3*i+2]); }
// Accumulate projected displacement before rounding it into position.
// The two ends of a balanced impulse can have very different spacings.
[ForceInline]
void shift(uint i,float3 x,float3 delta) {
    [ForceUnroll] for(uint k=0;k<3;k++) {
        correction[3*i+k]+=delta[k];
        pos[3*i+k]=x[k]+delta[k];
    }
}
void put(uint i,float3 x) { for(uint k=0;k<3;k++) pos[3*i+k]=x[k]; }
float3 lower(Bounds b) { return float3(b.lx,b.ly,b.lz); }
float3 upper(Bounds b) { return float3(b.hx,b.hy,b.hz); }
Bounds boundsOf(float3 l,float3 h) {
    Bounds b={l.x,l.y,l.z,h.x,h.y,h.z};
    return b;
}
// Stackless traversal in a one-based binary heap. Ascend past completed
// right children and visit the next sibling, or return zero at the root.
uint afterSubtree(uint i) {
    uint next=(i+1)>>firstbitlow(i+1);
    // i+1 has a single set bit when i was on the rightmost path.
    return next==1?0:next;
}
bool nextLeaf(inout uint node,inout uint work,Params p,uint leaves,uint base,float3 lo,float3 hi,out uint face,out Bounds box,out uint target) {
    target=0; face=0; box=boundsOf(0,0);
    while(node!=0) {
        // Host walks always finish in one pass.
#ifndef PHYSIKA_CPP
        if(work==p.nodeLimit) return false;
        ++work;
#endif
        uint i=node;
        Bounds b=tree[i];
        bool3 outside=(lo>upper(b)) | (lower(b)>hi);
        bool overlap=!(outside.x | outside.y | outside.z);
        if(overlap && i<leaves) { node=i*2; continue; }
        node=afterSubtree(i);
        if(overlap) {
            target=i;
            face=order[base+i-leaves]; box=b; return true;
        }
    }
    return false;
}
[ForceInline]
float3 segment(float3 x,float3 a,float3 b) {
    float3 d=b-a;
    float h=dot(d,d);
    float u=dot(x-a,d)/(h>1e-20?h:1e-20);
    return a+d*(u>0?(u<1?u:1.):0.);
}
float3 closest(float3 x,float3 a,float3 b,float3 c) {
    float3 n=cross(b-a,c-a);
    if(dot(n,n)>1e-20) {
        // Outside an edge, the perpendicular foot is the minimum
        // over the whole triangle if it lies strictly inside the edge.
        // At corners compare all segments, including rounded endpoints.
        float3 origin,d;
        if(!(dot(cross(b-a,x-a),n)>=0)) { origin=a; d=b-a; }
        else if(!(dot(cross(c-b,x-b),n)>=0)) { origin=b; d=c-b; }
        else if(!(dot(cross(a-c,x-c),n)>=0)) { origin=c; d=a-c; }
        else return x-n*dot(n,x-a)/dot(n,n);
        float t=dot(d,x-origin),h=dot(d,d);
        if(t>0 && t<h && h>1e-20) return origin+d*(t/h);
    }
    float3 u=segment(x,a,b),v=segment(x,b,c),w=segment(x,c,a);
    if(dot(x-v,x-v)<dot(x-u,x-u)) u=v;
    return dot(x-w,x-w)<dot(x-u,x-u)?w:u;
}
// The two triples are endpoints of linear vertex trajectories over one step.
struct SweepTri { float3 a,b,c,x,y,z; };
struct WallFace { float ax,ay,az,bx,by,bz,cx,cy,cz; uint body,escape; float radius; };
struct Pose { float x,y,z,qx,qy,qz,qw; };
[[vk::binding(20,0)]] StructuredBuffer<WallFace> boundary;
[[vk::binding(21,0)]] StructuredBuffer<Pose> poses;
[[vk::binding(22,0)]] RWStructuredBuffer<SweepTri> sweptWalls;
[[vk::binding(23,0)]] RWStructuredBuffer<float4> contact;
// One cursor per lane, reused across slices. Only the final round can
// request replay. Never use atomic arrival order to choose a contact.
[[vk::binding(24,0)]] StructuredBuffer<float> loads;
struct FaceBlock { uint root, first, count, points, size; };
struct Chamber {
    uint root, first, count, size;
    float target, orientation, scale, density, freeFraction;
};
[[vk::binding(25,0)]] StructuredBuffer<FaceBlock> faceBlocks;
[[vk::binding(26,0)]] StructuredBuffer<Chamber> chambers;
[[vk::binding(27,0)]] RWStructuredBuffer<float4> partials;
[[vk::binding(28,0)]] RWStructuredBuffer<float4> gas;
[[vk::binding(29,0)]] RWStructuredBuffer<uint> visits;
[[vk::binding(30,0)]] RWStructuredBuffer<uint> elements;

// Link record layout matches Link in solve.h. Two seven-word samples.
float channel(uint row,uint field,float t) {
    return lerp(asfloat(elements[row+6+field]),asfloat(elements[row+13+field]),t);
}
float3 shapePoint(uint section,uint index,float t) {
    uint id=elements[elements[section+4]+index];
    uint row=elements[section+1]+27*(id-1);
    return float3(channel(row,4,t),channel(row,5,t),channel(row,6,t));
}
bool shaped(uint section,uint i) {
    if(section==0) return false;
    uint mapStart=elements[section+4];
    if(mapStart==0) return false;
    return elements[mapStart+i]!=0;
}
// One live anchor at a time, in declaration order. The host writes the
// predicted point followed by three mobility columns and clears the impulse.
float3 anchorVector(uint offset) {
    return asfloat(uint3(elements[offset],elements[offset+1],elements[offset+2]));
}
bool jointMultiplier(float3 d,float diagonal,float3 a,float3 b,float3 c,out float3 lambda) {
    lambda=0;
    if(all(d==0)) return true;
    a.x+=diagonal; b.y+=diagonal; c.z+=diagonal;
    float scale=max(a.x,max(b.y,c.z));
    if(!(scale>0)) return false;
    a/=scale; b/=scale; c/=scale;
    // Eliminate both triangles. Projecting damped translation and spin
    // through a joint can make the point response nonsymmetric.
    // Test loss from elimination relative to each axis. A small direct
    // compliance on a blocked axis can be exact despite large free axes.
    if(!(a.x>0)) return false;
    float l10=a.y/a.x, l20=a.z/a.x, u01=b.x/a.x, u02=c.x/a.x;
    float yy=b.y-l10*b.x, zy=b.z-u01*a.z, yz=c.y-l10*c.x;
    if(!(yy>1e-6*abs(b.y))) return false;
    float l21=zy/yy, zz=c.z-l20*c.x-l21*yz;
    if(!(zz>1e-6*abs(c.z))) return false;
    float y=d.y-l10*d.x;
    float z=(d.z-l20*d.x-l21*y)/zz;
    y=y/yy-(yz/yy)*z;
    lambda=float3(d.x/a.x-u01*y-u02*z,y,z)/scale;
    return true;
}
bool recordLink(uint row,Params p,float strength,float load,float strain) {
    uint section=elements[2],tick=elements[section];
    float forceLimit=channel(row,2,p.frac),strainLimit=channel(row,3,p.frac);
    uint cause=strength>0 && forceLimit>0 && load>=forceLimit?2:
        (strength>0 && strainLimit>0 && strain>=strainLimit?3:0);
    elements[row+23]=asuint(load);
    elements[row+24]=asuint(strain);
    if(cause!=0) {
        if(p.passId==43 || p.passId==44) {
#ifdef PHYSIKA_CPP
            // Host dispatch serializes these two passes.
            elements[section+10]=1;
#else
            uint previous;
            InterlockedOr(elements[section+10],1u,previous);
#endif
        }
        elements[row+20]=cause;
        elements[row+21]=tick;
        elements[row+22]=asuint(p.frac);
        uint steps=elements[section+5];
        elements[row+25]=uint(round(p.frac*steps));
        elements[row+26]=steps;
        return false;
    }
    return true;
}
float3 linkTarget(uint row,float t) {
    return float3(channel(row,4,t),channel(row,5,t),channel(row,6,t));
}
bool pointGoal(uint row,float t) {
    return elements[row+1]==0xffffffffu && channel(row,1,t)==0;
}
// Jacobi mass splitting for distance and point-pair rows. A point
// lends each active row 1/degree of its mass. The gather uses its full
// mass and solves all sampled coincidence goals together at that point.
void linkPoint(uint i,Params p) {
    uint section=elements[2],slot=elements[section+9]+9*i,v=elements[slot];
    if(p.passId==45) {
        if(weight[v]>0) {
            shift(v,pointAt(v),anchorVector(slot+3));
            put(v,anchorVector(slot+6));
        }
        return;
    }
    if(p.passId==42 && i==0) elements[section+10]=0;
    uint degree=0,goals=0,hard=0;
    float3 total=0,reference=0,weighted=0,fixedSum=0;
    float w=weight[v],dt2=p.dt*p.dt,stiff=0;
    float3 x=pointAt(v);
    float largest=0;
    for(uint j=elements[slot+1];j<elements[slot+2];j++) {
        uint id=elements[j],row=elements[section+1]+27*id;
        if(elements[row+20]!=0) continue;
        float strength=channel(row,0,p.frac);
        if(strength<=0) continue;
        bool goal=w>0 && pointGoal(row,p.frac);
        if(goal) {
            // Centre the sums at a target so coincident stiff springs
            // retain their small elastic gap even far from the origin.
            float3 y=linkTarget(row,p.frac);
            float c=asfloat(elements[row+4]);
            float k=c>0?strength*dt2/c:0;
            // Use the stiffest target as origin, independent of row order.
            bool earlier=y.x<reference.x || (y.x==reference.x &&
                (y.y<reference.y || (y.y==reference.y && y.z<reference.z)));
            if(goals==0 || (c==0 ? hard==0 || earlier :
                hard==0 && (k>largest || (k==largest && earlier)))) {
                weighted+=stiff*(reference-y);
                fixedSum+=hard*(reference-y);
                reference=y;
                largest=k;
            }
            goals++;
            if(c==0) {
                fixedSum+=y-reference;
                hard++;
            } else {
                stiff+=k;
                weighted+=k*(y-reference);
            }
        } else if(p.passId==42) {
            if(elements[row+2]==3) {
                uint b=elements[row+1];
                float3 other=linkTarget(row,p.frac);
                if(b!=0xffffffffu) other=pointAt(b);
                if(length(pointAt(elements[row])-other)<=channel(row,1,p.frac)) continue;
            }
            degree++;
        } else {
            uint addr=elements[section+8]+5*id;
            total+=(elements[row]==v?-1.:1.)*anchorVector(addr);
        }
    }
    // Eliminate the sampled goals before evaluating any strut.
    // The remaining rows see the constrained predictor and mobility.
    // The gather then includes their reactions in the same block.
    float3 d=x-reference+w*total;
    float3 z=hard>0?fixedSum/hard:(d+w*weighted)/(1+w*stiff);
    // Evaluate displacement about x to retain sub-ulp velocity changes.
    // For a stiff goal the position is better conditioned about its target.
    float mobility=hard>0?0:w/(1+w*stiff);
    float3 delta=hard>0?reference-x+z:mobility*(total+weighted)-(mobility*stiff)*(x-reference);
    float3 position=hard>0 || w*stiff>1?reference+z:x+delta;
    if(p.passId==42) {
        elements[slot+3]=asuint(mobility*max(degree,1u));
        for(uint k=0;k<3;k++) elements[slot+4+k]=asuint(position[k]);
        return;
    }
    if(w==0) return;
    if(goals>0) {
        float3 reaction=hard>0?((d-z)/w+weighted-stiff*z)/hard:float3(0);
        for(uint j=elements[slot+1];j<elements[slot+2];j++) {
            uint id=elements[j],row=elements[section+1]+27*id;
            if(elements[row+20]!=0 || !pointGoal(row,p.frac)) continue;
            float strength=channel(row,0,p.frac);
            if(strength<=0) continue;
            float c=asfloat(elements[row+4]),gauge=asfloat(elements[row+5]);
            float3 gap=z-(linkTarget(row,p.frac)-reference);
            float3 lambda=c==0?reaction:gap*(strength*dt2/c);
            float strain=c>0 && gauge>0?length(gap)/gauge:0.;
            recordLink(row,p,strength,length(lambda)/dt2,strain);
        }
    }
    // Keep both the displacement (for velocity) and the solved point.
    // Reconstructing either by subtracting opposing impulses loses bits.
    for(uint k=0;k<3;k++) {
        elements[slot+3+k]=asuint(delta[k]);
        elements[slot+6+k]=asuint(position[k]);
    }
}
void projectLink(uint i,Params p) {
    uint section=elements[2];
    bool live=p.passId==41;
    uint scratch=elements[section+7];
    float3 prior=0;
    if(live) {
        prior=anchorVector(scratch+15);
        elements[scratch+15]=0;
    }
    uint id=i;
    if(!live) id=elements[elements[section+3]+i];
    uint row=elements[section+1]+27*id;
    if(elements[row+20]!=0) return;
    uint a=elements[row], b=elements[row+1], kind=elements[row+2];
    bool sampled=b==0xffffffffu;
    float3 x=pointAt(a),y;
    float mobility=weight[a];
    if(live) y=anchorVector(scratch);
    else if(sampled) {
        y=linkTarget(row,p.frac);
    } else {
        y=pointAt(b);
        mobility+=weight[b];
    }
    uint impulse=0;
    if(p.passId==43) {
        if(weight[a]>0 && pointGoal(row,p.frac) && channel(row,0,p.frac)>0) return;
        impulse=elements[section+8]+5*id;
        uint u=elements[impulse+3];
        mobility=asfloat(elements[u]);
        x=anchorVector(u+1);
        if(!sampled) {
            uint v=elements[impulse+4];
            mobility+=asfloat(elements[v]);
            y=anchorVector(v+1);
        }
    }
    float3 d=x-y;
    // Two prescribed endpoints can round to the same world coordinate
    // mid-sweep. Interpolate their separation before adding any origin.
    bool prescribed=!live && weight[a]==0;
    if(!sampled) prescribed=prescribed && weight[b]==0;
    float3 startGap=0,endGap=0;
    if(prescribed) {
        for(uint k=0;k<3;k++) {
            startGap[k]=pinStart[3*a+k];
            endGap[k]=pinEnd[3*a+k];
            if(sampled) {
                startGap[k]-=asfloat(elements[row+10+k]);
                endGap[k]-=asfloat(elements[row+17+k]);
            } else {
                startGap[k]-=pinStart[3*b+k];
                endGap[k]-=pinEnd[3*b+k];
            }
        }
        d=p.frac==1?endGap:lerp(startGap,endGap,p.frac);
    }
    float l=length(d),target=channel(row,1,p.frac);
    float error=l-target;
    float gauge=target>0?target:asfloat(elements[row+5]);

    float strength=channel(row,0,p.frac);
    float dt2=p.dt*p.dt;
    float3 lambda=0;
    float compliance=asfloat(elements[row+4]);
    if(strength>0 && (mobility>0 || compliance>0 || live) && (kind!=3 || error>0)) {
        // Positive strength never softens a hard constraint, even when
        // multiplying it by the squared timestep would underflow.
        float alpha=compliance==0?0.:compliance/(strength*dt2);
        // At collapse the distance gradient is undefined. Continue along
        // the last separation, using the X axis only at exact initial overlap.
        float3 axis=d;
        if(l==0 && error!=0) {
            uint offset=p.stride>1?p.vertices:0;
            float3 prev=previousAt(offset+a);
            if(prescribed) prev=lerp(startGap,endGap,p.begin);
            else if(live) prev-=prior;
            else if(sampled) prev-=float3(channel(row,4,p.begin),channel(row,5,p.begin),channel(row,6,p.begin));
            else prev-=previousAt(offset+b);
            axis=length(prev)>0?prev:float3(1,0,0);
        }
        if(live && isfinite(alpha)) {
            float3 u=anchorVector(scratch+3),v=anchorVector(scratch+6),w=anchorVector(scratch+9);
            bool valid=true;
            if(target==0) valid=jointMultiplier(d,mobility+alpha,u,v,w,lambda);
            else if(error!=0) {
                float3 n=normalize(axis);
                mobility+=dot(n,n.x*u+n.y*v+n.z*w);
                valid=mobility+alpha>0;
                if(valid) lambda=n*(error/(mobility+alpha));
            }
            if(!valid) {
                elements[scratch+15]=asuint(1.0f);
                return;
            }
        } else if(target==0) lambda=d/(mobility+alpha);
        else if(error!=0) lambda=normalize(axis)*(error/(mobility+alpha));
    }
    float load=length(lambda)/dt2;
    // The elastic extension remaining after projection is F/k.
    // A hard link has no elastic strain, even under a large reaction.
    float strain=0;
    if(gauge>0 && strength>0 && error>0 && compliance>0)
        strain=(load*compliance/strength)/gauge;
    if(!recordLink(row,p,strength,load,strain)) return;
    if(p.passId==43) {
        for(uint k=0;k<3;k++) elements[impulse+k]=asuint(lambda[k]);
        return;
    }
    // A hard weld against a pin has an exact solution. Reconstructing
    // it from a normalized direction and inverse masses can leave the
    // two endpoints a few ulps apart and invent a pin conflict.
    if(!live && !sampled && strength>0 && target==0 && asfloat(elements[row+4])==0) {
        if(weight[a]==0 && weight[b]>0) {
            shift(b,y,d);
            put(b,x);
            return;
        }
        if(weight[b]==0 && weight[a]>0) {
            shift(a,x,-d);
            put(a,y);
            return;
        }
    }
    if(weight[a]>0) shift(a,x,-weight[a]*lambda);
    if(live) {
        for(uint k=0;k<3;k++) elements[scratch+12+k]=asuint(-lambda[k]/p.dt);
        return;
    }
    if(!sampled) {
        if(weight[b]>0) shift(b,y,weight[b]*lambda);
    }
    // Hard coincidence has a single position. Independent rounded
    // additions can leave a gap at the seam. Keep both impulses in
    // correction, but copy the position from the less mobile endpoint.
    if(target==0 && strength>0 && compliance==0) {
        if(sampled) put(a,y);
        else if(weight[a]>weight[b]) put(a,pointAt(b));
        else put(b,pointAt(a));
    }
}
bool coincidentCorner(float3 a,float3 b,float gap) {
    // Allow four float epsilons per component, capped at 1% of the gap.
    for(uint k=0;k<3;k++) {
        float scale=max(1.,max(abs(a[k]),abs(b[k])));
        if(abs(a[k]-b[k])>min(.01*gap,4.76837158e-7*scale)) return false;
    }
    return true;
}
// Masking an approaching corner also removes its incident edges. Require
// a common separating plane through the moving mate for both triangles.
// Relative coordinates interpolate linearly between sweep endpoints.
bool clearApproach(uint i,uint mate,uint3 face,uint3 other,float gap) {
    float3 d=previousAt(i)-previousAt(mate);
    uint u=other.x==mate?other.y:other.x;
    uint v=other.z==mate?other.y:other.z;
    float3 a=previousAt(u)-previousAt(mate),b=previousAt(v)-previousAt(mate);
    float3 x=pointAt(u)-pointAt(mate),y=pointAt(v)-pointAt(mate);
    float3 n=d;
    if(max(max(dot(d,a),dot(d,b)),max(dot(d,x),dot(d,y)))>0) {
        n=cross(a,b);
        if(dot(n,d)<0) n=-n;
        if(dot(n,d)<=0 || dot(n,x)>0 || dot(n,y)>0) return false;
    }
    for(uint k=0;k<3;k++) {
        uint j=face[k];
        if(j==i) continue;
        if(dot(n,previousAt(j)-previousAt(mate))<0 ||
           dot(n,pointAt(j)-pointAt(mate)) < -min(1.e-7,.01*gap)*length(n)) return false;
    }
    return true;
}
// Coincident linked corners have the same contact adjacency as a
// shared vertex until the link breaks. Still sweep independent corners.
bool joinedCorner(uint section,uint mapStart,uint count,uint i,uint3 face,uint3 other,float t,float gap) {
    uint end=elements[mapStart+i+1];
    for(uint j=elements[mapStart+i];j<end;j++) {
        uint row=elements[section+1]+27*elements[mapStart+count+1+j];
        if(elements[row+20]!=0) continue;
        uint mate=elements[row]==i?elements[row+1]:elements[row];
        if(any(other==mate) && channel(row,0,t)>0 && channel(row,1,t)==0) {
            // Only bind-coincident welds enter this map with compliance.
            // Their two copies can separate elastically before release.
            if(asfloat(elements[row+4])>0) return true;
            // A link can activate or reopen during the sweep.
            if(coincidentCorner(pointAt(i),pointAt(mate),gap) &&
               (coincidentCorner(previousAt(i),previousAt(mate),gap) ||
                clearApproach(i,mate,face,other,gap))) return true;
        }
    }
    return false;
}
#include "strands.slang"
bool suspendWalk(Params p,uint lane,uint node) {
    if(p.roundIndex+1<p.rounds) {
        visits[lane]=node;
    } else if(node!=0) {
        // CPU dispatches cover the whole tree. Only longer GPU walks
        // can need a continuation and the shared overflow reduction.
#ifndef PHYSIKA_CPP
        uint unused;
        InterlockedOr(visits[0],1u,unused);
#endif
    }
    return node!=0;
}
float3 transform(Pose a,Pose b,float t,float3 x) {
    float4 q=float4(a.qx,a.qy,a.qz,a.qw),r=float4(b.qx,b.qy,b.qz,b.qw);
    if(dot(q,r)<0) r=-r;
    float angle=acos(clamp(dot(q,r),0.,1.));
    q=normalize(angle<.001?lerp(q,r,t):sin((1-t)*angle)*q+sin(t*angle)*r);
    return lerp(float3(a.x,a.y,a.z),float3(b.x,b.y,b.z),t)
        +x+2*cross(q.xyz,cross(q.xyz,x)+q.w*x);
}
[ForceInline]
SweepTri clothFace(uint t) {
    uint a=faces[3*t],b=faces[3*t+1],c=faces[3*t+2];
    SweepTri f={previousAt(a),previousAt(b),previousAt(c),pointAt(a),pointAt(b),pointAt(c)};
    return f;
}
// Translation of the incident face over the step, including prescribed pins.
float3 travel(SweepTri f) { return ((f.x-f.a)+(f.y-f.b)+(f.z-f.c))/3; }
float3 smaller(float3 a,float3 b) { return float3(a.x<b.x?a.x:b.x,a.y<b.y?a.y:b.y,a.z<b.z?a.z:b.z); }
float3 larger(float3 a,float3 b) { return float3(a.x>b.x?a.x:b.x,a.y>b.y?a.y:b.y,a.z>b.z?a.z:b.z); }
[ForceInline]
float3 low(SweepTri f) { return smaller(smaller(f.a,f.x),smaller(smaller(f.b,f.y),smaller(f.c,f.z))); }
[ForceInline]
float3 high(SweepTri f) { return larger(larger(f.a,f.x),larger(larger(f.b,f.y),larger(f.c,f.z))); }
void nearer(inout float3 d,inout float3 witness,float3 candidate,float3 point) {
    if(dot(candidate,candidate)<dot(d,d)) { d=candidate; witness=point; }
}
// Endpoint minima are already included by the six point/triangle queries.
// Only an interior minimum on both segments can improve their distance.
void edgePair(inout float3 d,inout float3 witness,float3 a,float3 b,float3 c,float3 e) {
    float3 u=b-a,v=e-c,n=cross(u,v);
    float h=dot(n,n);
    float s=dot(cross(c-a,v),n);
    if(!(h>1e-24 && s>0 && s<h)) return;
    float t=dot(cross(c-a,u),n);
    if(t>0 && t<h)
        nearer(d,witness,n*(dot(a-c,n)/h),a+u*(s/h));
}
void againstEdges(inout float3 d,inout float3 witness,float3 a,float3 b,float3 x,float3 y,float3 z) {
    edgePair(d,witness,a,b,x,y);
    edgePair(d,witness,a,b,y,z);
    edgePair(d,witness,a,b,z,x);
}
float3 featureSeparation(float3 a,float3 b,float3 c,float3 x,float3 y,float3 z,out float3 witness) {
    float3 d=a-closest(a,x,y,z);
    witness=a;
    nearer(d,witness,b-closest(b,x,y,z),b);
    nearer(d,witness,c-closest(c,x,y,z),c);
    float3 px=closest(x,a,b,c),py=closest(y,a,b,c),pz=closest(z,a,b,c);
    nearer(d,witness,px-x,px);
    nearer(d,witness,py-y,py);
    nearer(d,witness,pz-z,pz);
    againstEdges(d,witness,a,b,x,y,z);
    againstEdges(d,witness,b,c,x,y,z);
    againstEdges(d,witness,c,a,x,y,z);
    return d;
}
float3 separation(SweepTri f,SweepTri g,float t,out float3 witness) {
    float3 a=lerp(f.a,f.x,t),b=lerp(f.b,f.y,t),c=lerp(f.c,f.z,t);
    float3 x=lerp(g.a,g.x,t),y=lerp(g.b,g.y,t),z=lerp(g.c,g.z,t);
    return featureSeparation(a,b,c,x,y,z,witness);
}
static const float skin=.0001;
static const float contactTolerance=1e-5;
// At closure the tip occupies its partner's position. A shell wider
// than the local triangles must also fit between that position and the
// next face. Keep the swept barrier even for a directly joined face.
float stitchClearance(uint i,uint3 other,float gap) {
    uint start=rest[i].partners;
    if(start==0) return gap;
    uint count=incident[start];
    for(uint k=1;k<=count;k++) {
        uint partner=incident[start+k];
        if(rest[partner].patchRoot!=rest[other.x].patchRoot) continue;
        if(any(other==partner)) return min(gap,skin);
        float3 p=restAt(partner);
        float3 a=restAt(other.x),b=restAt(other.y),c=restAt(other.z);
        gap=min(gap,max(skin,distance(p,closest(p,a,b,c))));
    }
    return gap;
}
// A shell must not push apart layers authored inside it. Local folds
// retain the normal component of their spacing, leaving tangential
// separation free to shorten under in-plane compression.
float restClearance(uint3 id,uint3 other,float gap,bool sameSheet,out bool coincident) {
    coincident=false;
    if(sameSheet) {
        for(uint k=0;k<3;k++) {
            gap=stitchClearance(id[k],other,gap);
            gap=stitchClearance(other[k],id,gap);
        }
    }
    float3 a=restAt(id.x),b=restAt(id.y),c=restAt(id.z);
    float3 x=restAt(other.x),y=restAt(other.y),z=restAt(other.z);
    if(any(smaller(a,smaller(b,c))>larger(x,larger(y,z))+gap) ||
       any(smaller(x,smaller(y,z))>larger(a,larger(b,c))+gap)) return gap;
    SweepTri f={a,b,c,a,b,c},g={x,y,z,x,y,z};
    float3 witness;
    float3 delta=separation(f,g,0,witness);
    float d=length(delta);
    // Coincident rest layers need a positive barrier once they separate.
    if(d<1e-8) {
        coincident=true;
        return min(gap,skin);
    }
    if(!sameSheet || d>=gap) return min(d,gap);
    float3 u=cross(b-a,c-a),v=cross(y-x,z-x);
    float normal=max(abs(dot(delta,u))/max(length(u),1e-20),
                     abs(dot(delta,v))/max(length(v),1e-20));
    return min(d,max(skin,normal));
}
// Interpolate displacement at the actual contact on a rotating face.
float3 coordinates(SweepTri g,float4 witness) {
    float3 a=lerp(g.a,g.x,witness.w);
    float3 u=lerp(g.b,g.y,witness.w)-a,v=lerp(g.c,g.z,witness.w)-a;
    float3 n=cross(u,v),r=witness.xyz-a;
    float h=dot(n,n);
    // Segment rows repeat b. Give its single degree of freedom the
    // full projected weight, including exactly zero at the pinned end.
    if(all(u==v)) {
        float t=saturate(dot(r,u)/max(dot(u,u),1e-30));
        return float3(1-t,t,0);
    }
    if(h<1e-20) return float3(1,1,1)/3;
    float s=dot(cross(r,v),n)/h,t=dot(cross(u,r),n)/h;
    return float3(1-s-t,s,t);
}
float3 surfaceTravel(SweepTri g,float4 witness) {
    float3 w=coordinates(g,witness);
    return w.x*(g.x-g.a)+w.y*(g.y-g.b)+w.z*(g.z-g.c);
}
float support(float3 n,float3 a,float3 b,float3 c) {
    float x=dot(n,a),y=dot(n,b),z=dot(n,c);
    float best=x>y?x:y;
    return best>z?best:z;
}
// A closest vertex/face or edge/edge distance can be positive even
// while an edge pierces a face. Require a separating axis at the start
// of a sweep before assigning the pair its first side.
bool openingAxis(SweepTri f,SweepTri g,float3 n) {
    float3 a=f.a-g.a,b=f.b-g.a,c=f.c-g.a;
    float3 x=g.b-g.a,y=g.c-g.a;
    return -support(-n,a,b,c)>support(n,0,x,y) ||
           -support(n,a,b,c)>support(-n,0,x,y);
}
bool hasSide(SweepTri f,SweepTri g) {
    float3 u=cross(f.b-f.a,f.c-f.a),v=cross(g.b-g.a,g.c-g.a);
    if(openingAxis(f,g,u) || openingAxis(f,g,v)) return true;
    float3 a[3]={f.b-f.a,f.c-f.b,f.a-f.c};
    float3 b[3]={g.b-g.a,g.c-g.b,g.a-g.c};
    for(uint i=0;i<3;i++) {
        // Coplanar triangles also need the in-plane edge normals.
        if(openingAxis(f,g,cross(a[i],u)) || openingAxis(f,g,cross(b[i],v))) return true;
        for(uint j=0;j<3;j++) if(openingAxis(f,g,cross(a[i],b[j]))) return true;
    }
    return false;
}
// Along linear paths a signed tetrahedron volume is cubic. A pair
// that starts pierced can change incidence only at a vertex/face or
// edge/edge coplanarity. Split each cubic into monotone intervals,
// then bracket sign changes to the precision of a float time.
float volumeAt(float4 c,float t) { return ((c.w*t+c.z)*t+c.y)*t+c.x; }
void events(float3 a,float3 b,float3 c,float3 x,float3 y,float3 z,
            inout float times[46],inout uint count) {
    x-=a; y-=b; z-=c;
    float3 u=cross(a,b),v=cross(a,y)+cross(x,b),w=cross(x,y);
    float4 q=float4(dot(u,c),dot(v,c)+dot(u,z),dot(w,c)+dot(v,z),dot(w,z));
    float roots[3];
    uint n=0;
    float A=3*q.w,B=q.z,C=q.y;
    float disc=B*B-A*C;
    if(A!=0 && disc>0) {
        float p=-B-(B<0?-1.:1.)*sqrt(disc);
        float l=p/A,r=C/p;
        roots[n++]=saturate(min(l,r));
        roots[n++]=saturate(max(l,r));
    } else if(A==0 && B!=0) roots[n++]=saturate(-.5*C/B);
    roots[n++]=1;
    float begin=0;
    for(uint j=0;j<n;j++) {
        float lo=begin,hi=roots[j];
        begin=hi;
        if(lo>=hi) continue;
        float left=volumeAt(q,lo),right=volumeAt(q,hi);
        if(right==0 && left!=0) lo=hi;
        else if((left<0 && right>0) || (left>0 && right<0)) {
            // Nonnegative float bit patterns are ordered. Halve the
            // representable interval so distinct early roots remain
            // distinct even within the first 2^-24 of a sweep.
            for(uint k=0;k<30 && asuint(hi)-asuint(lo)>1;k++) {
                float t=asfloat((asuint(lo)+asuint(hi))>>1);
                if((volumeAt(q,t)<0)==(left<0)) lo=t;
                else hi=t;
            }
        } else continue;
        float t=.5*(lo+hi);
        uint i=count++;
        while(i>0) {
            if(times[i-1]<=t) break;
            times[i]=times[i-1];
            --i;
        }
        times[i]=t;
    }
}
SweepTri suffix(SweepTri f,float t) {
    f.a=lerp(f.a,f.x,t);
    f.b=lerp(f.b,f.y,t);
    f.c=lerp(f.c,f.z,t);
    return f;
}
float firstOpening(SweepTri f,SweepTri g) {
    float3 a[3]={f.a,f.b,f.c},b[3]={g.a,g.b,g.c};
    float3 x[3]={f.x,f.y,f.z},y[3]={g.x,g.y,g.z};
    // Six vertex/face and nine edge/edge events, three roots each.
    float times[46];
    uint count=0;
    for(uint i=0;i<3;i++) {
        events(g.b-g.a,g.c-g.a,a[i]-g.a,g.y-g.x,g.z-g.x,x[i]-g.x,times,count);
        events(f.b-f.a,f.c-f.a,b[i]-f.a,f.y-f.x,f.z-f.x,y[i]-f.x,times,count);
        uint k=(i+1)%3;
        for(uint j=0;j<3;j++) {
            uint l=(j+1)%3;
            events(a[k]-a[i],b[l]-b[j],b[j]-a[i],x[k]-x[i],y[l]-y[j],y[j]-x[i],times,count);
        }
    }
    times[count]=1;
    float previous=0;
    for(uint k=0;k<=count;k++) {
        float t=.5*(previous+times[k]);
        if(t>previous && t<times[k] && hasSide(suffix(f,t),suffix(g,t))) return t;
        previous=times[k];
    }
    return 1;
}
uint acquiredAt(Params p,uint entry) {
    return elements[p.crossingBase+p.leaves]+(entry-p.crossingBase-p.leaves-1);
}
uint initialPair(Params p,uint i,uint j) {
    uint row=p.crossingBase+min(i,j),other=max(i,j);
    uint first=elements[row],end=elements[row+1];
    for(uint k=first;k<end && elements[k]<=other;k++)
        if(elements[k]==other) return acquiredAt(p,k);
    return 0;
}
bool behindFace(SweepTri query,SweepTri wall,float3 normal) {
    return support(normal,query.a-wall.a,query.b-wall.a,query.c-wall.a)<0;
}
// Nonincident triangles of a flat triangulation often have overlapping
// boxes. Try the centroid axis before computing nearest features. All
// corner projections vary linearly, so separation at both ends along
// this same axis proves separation throughout the sweep.
[ForceInline]
bool separated(SweepTri f,SweepTri g,float gap,float3 n) {
    float magnitude=length(n);
    if(!(magnitude>0)) return false;
    float threshold=(gap+skin)*magnitude;
    return -support(-n,f.a-g.a,f.b-g.a,f.c-g.a)-support(n,0,g.b-g.a,g.c-g.a)>threshold &&
           -support(-n,f.x-g.x,f.y-g.x,f.z-g.x)-support(n,0,g.y-g.x,g.z-g.x)>threshold;
}
// At each iterate the nearest features define a separating plane. Advance
// only to the first possible closure of its projected interval. The end
// correction preserves the last separating plane even for a through-hit.
float4 impact(SweepTri f,SweepTri g,float gap,float radius,bool coincident,out float4 witness,out float4 touching,out float3 contactPoint) {
    contactPoint=0;
    touching=0;
    witness=0;
    const float tolerance=contactTolerance;
    float t=0;
    for(uint k=0;k<12;k++) {
        float3 d,point=0;
        if(radius>0) {
            float3 center=lerp(g.a,g.x,t);
            d=closest(center,lerp(f.a,f.x,t),lerp(f.b,f.y,t),lerp(f.c,f.z,t))-center;
        } else d=separation(f,g,t,point);
        float l=length(d);
        if(l==0 || (l<1e-8 && !coincident)) return 0;
        float3 n=d/l;
        l-=radius;
        // Never expand the numerical barrier beyond the opening
        // already achieved by a pair with coincident rest faces.
        // A thin material can be narrower than skin. It still needs
        // to recover compression relative to its authored clearance.
        if(k==0 && coincident)
            gap=min(gap,l);
        // A tilted or compressed pair can carry a backing reaction
        // at just one corner. transmit() checks finite coverage and
        // whether the lift actually closes the gap at that corner.
        if(k==0 && l<=gap+tolerance && !coincident)
            touching=float4(n,l);
        // Near a grazing edge, the closest axis can rotate for the
        // whole sweep without closing the face-normal gap. Certify the
        // fixed plane before extrapolating the last edge direction.
        if(k==0 && radius==0 && gap>0) {
            float3 axis=cross(g.b-g.a,g.c-g.a);
            if(dot(axis,d)<0) axis=-axis;
            // Substep integration of a common translation rounds the two
            // endpoints independently. Allow the projection's float error.
            float limit=gap*length(axis)*(1.-32.*1.1920929e-7);
            // Only a different axis can certify a grazing edge. On the
            // face normal itself, even a sub-tolerance compression must
            // transmit the load to the next layer.
            float3 scale=abs(d.yzx*axis.zxy)+abs(d.zxy*axis.yzx);
            // Do not round away a real closing speed on a loaded face.
            float approach=support(-axis,f.x-f.a,f.y-f.b,f.z-f.c)+support(axis,g.x-g.a,g.y-g.b,g.z-g.c);
            if(approach<=32.*1.1920929e-7*limit && any(abs(cross(d,axis))>2.*1.1920929e-7*scale) && limit>0 &&
               -support(-axis,f.a-g.a,f.b-g.a,f.c-g.a)-support(axis,0,g.b-g.a,g.c-g.a)>=limit &&
               -support(-axis,f.x-g.x,f.y-g.x,f.z-g.x)-support(axis,0,g.y-g.x,g.z-g.x)>=limit) return 0;
        }
        float end=-support(-n,f.x,f.y,f.z)-support(n,g.x,g.y,g.z)-radius;
        if(end>=gap) return 0;

        float speed=support(-n,f.x-f.a,f.y-f.b,f.z-f.c)+support(n,g.x-g.a,g.y-g.b,g.z-g.c);
        // A contact that started inside the shell must also recover
        // existing compression, including a stationary edge contact.
        float compression=max(0.,gap-l);
        if(speed<=0 && compression==0) return 0;
        // Floating point noise in a grazing normal can make a long wall's
        // remote corners project past the contact. Only the remaining travel
        // of the active features can contribute to penetration.
        if(l<=gap+tolerance || k==11) {
            contactPoint=point;
            witness=float4(point-d,t);
            return float4(n,min(gap-end,compression+speed*(1-t)));
        }
        // A through-hit at zero gap has no normal at exact
        // contact. Stop inside the convergence tolerance while the
        // witness is still separated. Keep the physical gap unchanged.
        t+=(l-max(gap,.5*tolerance))/speed;
        if(t>1) return 0;
    }
    return 0;
}
// A sweep plane can require motion at a hard attachment even when
// the attachment is clear of the finite target. Rotate the separator
// toward the closest axis between the prescribed edge (or point) and
// the target. Each pinned endpoint must clear all three target corners.
// Convex combinations of unit normals have length <= 1, so enforcing
// the gap before normalization preserves at least that clearance.
float4 attachedPlane(float4 hit,SweepTri f,SweepTri g,uint3 id,float gap) {
    bool3 held=bool3(weight[id.x]==0,weight[id.y]==0,weight[id.z]==0);
    if(!any(held) || all(held)) return hit;
    float3 a=held.x?f.x:(held.y?f.y:f.z);
    float3 b=held.z?f.z:(held.y?f.y:a);
    float3 n=hit.xyz;
    if(min(dot(n,a),dot(n,b))-support(n,g.x,g.y,g.z)>=gap) return hit;
    float3 axis=a-closest(a,g.x,g.y,g.z),point=a;
    nearer(axis,point,b-closest(b,g.x,g.y,g.z),b);
    float3 edge=b-a;
    float scale=max(dot(edge,edge),1e-30);
    for(uint k=0;k<3;k++) {
        float3 v=k==0?g.x:(k==1?g.y:g.z);
        float3 u=a+edge*saturate(dot(v-a,edge)/scale);
        nearer(axis,point,u-v,u);
    }
    againstEdges(axis,point,a,b,g.x,g.y,g.z);
    float l=length(axis);
    if(l<=gap) return hit;
    axis/=l;
    float turn=0;
    for(uint k=0;k<6;k++) {
        float3 d=(k<3?a:b)-(k%3==0?g.x:(k%3==1?g.y:g.z));
        float deficit=gap-dot(n,d);
        if(deficit>0) turn=max(turn,deficit/max(deficit,dot(axis-n,d)));
    }
    float3 tilted=lerp(n,axis,turn);
    if(dot(tilted,n)<=0) return hit;
    n=normalize(tilted);
    return float4(n,gap+support(n,g.x,g.y,g.z)+support(-n,f.x,f.y,f.z));
}
#include "friction.slang"
#include "projection.slang"
// Opposite backing normals cancel in the interpolated support direction.
// Each corner can still yield only along its own available directions.
float2 supportResponse(float3 w,float3 inverseMass,float3 alignment) {
    float3 blocked=saturate(alignment);
    return float2(saturate(dot(w,alignment)),dot(w,inverseMass*(1.-blocked*blocked)));
}
// A mobile face can be hit exactly on a pinned feature. There is
// then no second free mass to share the correction. Apply the full
// shortfall once and project against the backing, just as for a fixed
// surface. Dividing it by sin²(angle) instead turns a trapped layer
// into an unbounded lateral launch as the planes become parallel.
// At a mixed witness the portion borne by pins still cannot account
// for more than the complete shortfall. Bound that portion continuously
// as the barycentric location approaches a pin or a clamped edge.
float supportedDepth(float depth,float opening,float into,float inverse,float mobility,float pinned) {
    if(mobility==0) return depth;
    float response=(depth-opening*into)*inverse/(mobility+inverse*(1.-into*into));
    if(pinned>0 && response*pinned>depth) return depth/pinned;
    return response;
}
float3 supportedDrag(float3 drag,float3 held,float3 normal,float opening) {
    float into=dot(drag,held);
    if(into<=opening) return drag;
    // After closing the opening, only the common tangent remains. For
    // parallel planes that is the whole tangent plane. Remove roundoff
    // along the support instead of normalizing a vanishing cross product.
    // Independent normalization can round parallel directions differently.
    // Bound cancellation in each cross product component by the size of
    // its two products. A small uncancelled term still defines a wedge.
    // Cross the difference of nearby directions to keep fused products
    // from introducing a transverse component into a shallow wedge.
    float3 axis=cross(held,dot(held,normal)<0?normal+held:normal-held);
    float3 scale=abs(held.yzx*normal.zxy)+abs(held.zxy*normal.yzx);
    float length2=dot(axis,axis);
    const float epsilon=1.1920929e-7;
    if(length2==0 || all(abs(axis)<=2*epsilon*scale)) return drag-held*(into-opening);
    float3 freeDrag=axis*(dot(drag,axis)/length2);
    return lerp(freeDrag,drag,opening/into);
}
// Keep the blocking half-spaces of each corner separately. A query
// can stop at a traversal boundary, so the entire manifold is resumable.
struct Corner {
    float4 plane, surface, second;
    // The secondary key is the impact time for mobile pairs and the
    // prescribed-motion indicator for supported pairs.
    float time, opening, secondSpeed, secondKey;
};
// A crease needs one common dividing plane. Use the largest swept-start
// face, with vertex IDs breaking area ties independently of incidence order.
bool earlierFace(uint a,uint b) {
    for(uint k=0;k<3;k++) {
        uint u=faces[3*a+k],v=faces[3*b+k];
        if(u!=v) return u<v;
    }
    return false;
}
bool oppositeSides(uint i,float3 a,float3 b) {
    float3 n=0;
    uint best=0;
    for(uint j=offsets[i].x;j<offsets[i].y;j++) {
        uint t=3*incident[j];
        float3 x=previousAt(faces[t]);
        float3 axis=cross(previousAt(faces[t+1])-x,previousAt(faces[t+2])-x);
        if(dot(axis,axis)>dot(n,n) ||
           (dot(axis,axis)==dot(n,n) && earlierFace(t/3,best))) {
            best=t/3;
            n=axis;
        }
    }
    return (dot(a,n)<0)!=(dot(b,n)<0);
}
// Resolve ties between opposing planes by their normal and speed.
bool preferNormal(float3 a,float speedA,float3 b,float speedB) {
    if(a.x!=b.x) return a.x>b.x;
    if(a.y!=b.y) return a.y>b.y;
    if(a.z!=b.z) return a.z>b.z;
    return speedA>speedB;
}
void oppose(inout Corner c,uint i,float4 h,float speed,float time,bool displaced) {
    if(h.w<=0) return;
    if(!displaced && c.second.w>0) {
        if(time>c.secondKey) return;
        if(time==c.secondKey && (h.w<c.second.w || (h.w==c.second.w &&
           !preferNormal(h.xyz,speed,c.second.xyz,c.secondSpeed)))) return;
    }
    if(oppositeSides(i,c.plane.xyz,h.xyz)) {
        c.second=h;
        c.secondSpeed=speed;
        c.secondKey=time;
    }
}
bool prescribedSurface(float key) {
    if(key<2.) return key>0;
    uint t=3*uint(key-2.);
    return weight[faces[t]]+weight[faces[t+1]]+weight[faces[t+2]]==0;
}
void gather(inout Corner c,uint i,float4 h,float4 surface,float time,float opening) {
    if(h.w<=0) return;
    bool fixedWall=surface.w>0;
    bool fixedBefore=c.surface.w>0;
    bool take=c.plane.w==0 || (fixedWall && !fixedBefore) || (fixedWall==fixedBefore && (time<c.time ||
        (time==c.time && (h.w>c.plane.w || (h.w==c.plane.w &&
         (opening<c.opening || (opening==c.opening && surface.w<c.surface.w)))))));
    if(take) {
        float4 oldPlane=c.plane;
        c.plane=h;
        float4 previous=c.surface;
        c.surface=surface;
        surface=previous;
        float previousTime=c.time;
        c.time=time;
        time=previousTime;
        c.opening=opening;
        h=oldPlane;
        if(fixedWall && (!fixedBefore || dot(c.second.xyz,c.plane.xyz)<0)) {
            c.second=0;
            c.secondSpeed=0;
            c.secondKey=0;
        }
    }
    if(!fixedWall && !fixedBefore) {
        oppose(c,i,h,dot(surface.xyz,h.xyz),time,take);
        return;
    }
    // Parallel constraints are redundant. Keep the largest unserved
    // normal displacement when the corner is against a second surface.
    float3 dx=c.plane.xyz*c.plane.w;
    if(fixedWall && fixedBefore && h.w>0 && dot(h.xyz,c.plane.xyz)>=0 &&
       h.w-dot(dx,h.xyz)>max(0.,c.second.w-dot(dx,c.second.xyz))) {
        c.second=h;
        c.secondSpeed=dot(surface.xyz,h.xyz);
        c.secondKey=prescribedSurface(surface.w)?1.:0.;
    }
}
uint cornerIndex(uint t,uint i) {
    return 4*((compactRods()?2:3)*t+(faces[3*t]==i?0:(faces[3*t+1]==i?1:2)));
}
Corner directContact(uint i,out uint selected) {
    selected=0;
    Corner c={0,0,0,0,0,0,0};
    for(uint j=offsets[i].x;j<offsets[i].y;j++) {
        uint q=cornerIndex(incident[j],i);
        float4 h=contact[q];
        if(h.w<=0) continue;
        float4 info=contact[q+3];
        float4 surface=contact[q+1];
        gather(c,i,h,surface,info.x,info.y);
        if(c.surface.w<0) oppose(c,i,contact[q+2],info.z,info.w,false);
        if(all(c.plane==h) && all(c.surface==surface)) selected=q+1;
    }
    return c;
}
// Above the material clock a yarn can restore carried stretch without
// delivering that displacement as an impulse. Sweep its full geometry,
// but use the momentum update for contact velocities. These fine steps
// always have one elastic update per sweep.
bool splitRecovery(Params p) { return p.frac-p.begin<1./512.; }
float3 contactTravel(uint i,Params p) {
    if(!splitRecovery(p) || weight[i]==0) return pointAt(i)-previousAt(i);
    float3 travel;
    for(uint k=0;k<3;k++) travel[k]=vel[3*i+k]*p.dt+correction[3*i+k];
    return travel;
}
float3 contactDrag(Corner c,uint i,Params p,out float friction,out bool resolvedHit) {
    float3 slip=pointAt(i)-previousAt(i)-p.dt*p.stride*c.surface.xyz;
    friction=materials[owner[i]].friction;
    if(c.surface.w!=1) {
        uint t=c.surface.w<0?uint(-1.-c.surface.w):uint(c.surface.w-2.);
        uint material=owner[faces[3*t]];
        friction=material==owner[i]?materials[material].selfFriction:materials[material].friction;
    }
    float closing=max(0.,-dot(slip,c.plane.xyz));
    // Friction cannot undo pre-impact free flight. Retain the full
    // elastic correction so a sticking tip resists stretch at the wall.
    resolvedHit=false;
    if(c.surface.w>0 && c.time>0 && prescribedSurface(c.surface.w)) {
        float3 elastic=float3(correction[3*i],correction[3*i+1],correction[3*i+2]);
        // During elastic loading the contact search cannot resolve
        // tangential travel below its positional tolerance before the
        // hit. Keep that reaction coupled to the swept displacement.
        // A purely normal projection leaves tangential flight free.
        float tangent=length(cross(slip-elastic,c.plane.xyz));
        float shear=length(cross(elastic,c.plane.xyz));
        // Compare like components. Normal speed cannot set the
        // rounding scale for shear in a nearly head-on impact.
        resolvedHit=shear<=2.*1.1920929e-7*tangent || tangent*c.time>contactTolerance;
        if(resolvedHit && closing>c.plane.w) slip=lerp(elastic,slip,c.plane.w/closing);
    }
    return meshFriction(friction,c.plane.xyz,min(c.plane.w,closing),slip);
}
float3 serveDirect(float3 dx,float4 other,float4 second) {
    dx+=other.xyz*max(0.,other.w-dot(dx,other.xyz));
    dx+=second.xyz*max(0.,second.w-dot(dx,second.xyz));
    return dx;
}
float deficit(float4 h,float3 dx,Corner c,float4 other) {
    if(h.w<=0 || dot(h.xyz,c.plane.xyz)<0 || dot(h.xyz,other.xyz)<0 ||
       dot(h.xyz,c.second.xyz)<0) return 0;
    return max(0.,h.w-dot(dx,h.xyz));
}
// The furthest exit along n from a triangle thickened by gap is on
// the offset face or one of its three edge capsules. Work relative
// to the query point, including when the backing pushed past it.
float shellExit(float3 a,float3 b,float3 c,float3 n,float gap,out float3 w) {
    float3 axis=cross(b-a,c-a);
    float area=dot(n,axis);
    if(abs(area)>1e-20) {
        float3 offset=axis*(gap*sign(area)/length(axis));
        float3 u=a+offset,v=b+offset,r=c+offset;
        w=float3(dot(n,cross(v,r)),dot(n,cross(r,u)),dot(n,cross(u,v)))/area;
        if(all(w>=0)) return dot(n,w.x*u+w.y*v+w.z*r);
    }
    w=0;
    float best=0;
    for(uint k=0;k<3;k++) {
        float3 start=k==0?a:(k==1?b:c);
        float3 finish=k==0?b:(k==1?c:a);
        float3 edge=finish-start;
        float rise=dot(n,edge);
        float3 side=cross(n,edge);
        float span=length(side);
        float t=rise>0?1.:0.;
        float cap=0;
        if(span>0) {
            // At projected distance s from the closest point on the
            // edge line, the exit height gains s*rise/span + sqrt(r²-s²).
            // Clamp its maximum to the segment to include both end caps.
            side/=span;
            float along=-dot(start,cross(side,n));
            float across=dot(start,side);
            float r2=gap*gap-across*across;
            if(r2<=0) continue;
            // At the maximum the remaining radius is proportional
            // to span. Reconstructing it by subtraction can round a
            // steep edge's almost tangent contact out of the shell.
            float radius=sqrt(r2),extent=length(edge);
            t=(along+radius*(rise/extent))/span;
            cap=radius*(span/extent);
        }
        if(span==0 || t<0 || t>1) {
            t=saturate(t);
            float3 end=t==0?start:finish;
            float3 lateral=cross(n,end);
            float radius2=gap*gap-dot(lateral,lateral);
            if(radius2<=0) continue;
            cap=sqrt(radius2);
        }
        float depth=dot(n,start+t*edge)+cap;
        if(depth>best) {
            best=depth;
            w=0;
            w[k]=1-t;
            w[(k+1)%3]=t;
        }
    }
    return best;
}
// Direct manifolds stay immutable while the second walk evaluates
// transmitted constraints. Keep the strongest active reaction on each
// side of each corner, only after testing lift and finite coverage.
uint supportBase(Params p) { return compactRods()?8*p.leaves:24*p.leaves+p.vertices; }

// Mixed bakes use the full contact layout even for guide segments.
// Those points keep their rod response and never own a fold graph row.
bool foldPoint(uint i) {
    return materials[owner[i]].selfGap>0 && guideOf(i)==0;
}

// Measure room on each side of the contact independently. The minimum
// is over signed spare clearance (wall margins can differ), with face
// index breaking ties. Both searches must finish even in a sliced walk.
// A negative return means the ordinary full-shell sweep still applies.
float layerClearance(Params p,SweepTri query,uint i,float3 x,float3 n,float gap,float time) {
    if(p.sheets<3 || gap<=skin) return -1.;
    float shell=materials[owner[i]].shell;
    float radius=shell+p.shell+2*gap;
    uint node=1,work=0,t,target;
    p.nodeLimit=2*p.leaves;
    Bounds box;
    float4 left=float4(0,0,0,1e20),right=left;
    uint l=0,r=0;
    while(nextLeaf(node,work,p,p.leaves,0,x-radius,x+radius,t,box,target)) {
        uint u=faces[3*t],v=faces[3*t+1],w=faces[3*t+2];
        if(owner[u]==owner[i] || weight[u]+weight[v]+weight[w]!=0) continue;
        if(materials[owner[u]].backfaceCull!=0) {
            SweepTri wall=clothFace(t);
            if(behindFace(query,wall,cross(wall.b-wall.a,wall.c-wall.a))) continue;
        }
        // Sample the wall at the witness time. Rigid translation of
        // the whole press cannot change the space between its layers.
        float3 d=x-closest(x,lerp(previousAt(u),pointAt(u),time),
                             lerp(previousAt(v),pointAt(v),time),
                             lerp(previousAt(w),pointAt(w),time));
        float distance=length(d);
        if(distance>shell+materials[owner[u]].shell+2*gap) continue;
        float room=distance-shell-materials[owner[u]].shell;
        if(dot(d,n)>0 && (room<left.w || (room==left.w && t<l))) {
            left=float4(d,room);
            l=t;
        }
        if(dot(d,n)<0 && (room<right.w || (room==right.w && t<r))) {
            right=float4(d,room);
            r=t;
        }
    }
    if(dot(left.xyz,right.xyz)>=0 || owner[faces[3*l]]==owner[faces[3*r]]) return -1.;
    // Divide the opening left by the walls between the two layers.
    // If even one gap cannot fit, each wall yields a third of the
    // shortfall (as in pinch), restoring that much room to each half.
    float relief=max(0.,gap-left.w-right.w)/3.;
    float available=.5*(left.w+right.w)+relief;
    return max(skin,min(gap,available));
}
void transmit(inout float4 planeOut,inout float4 motionOut,Params p,uint t,uint i,float3 n,float gap,inout bool squeeze) {
    // A simultaneous mobile squeeze can consume the clearance before
    // either impulse reaches the next layer. Only compare reactions at
    // the same touching footprint, in the original contact order.
    float3 mobile=0,closing=0;
    float3 lift=0;
    float3 shift[3];
    for(uint k=0;k<3;k++) {
        shift[k]=0;
        uint target=12*t+4*k;
        float4 plane=contact[target];
        if(weight[faces[3*t+k]]==0 || plane.w<=0) continue;
        // An inherited support already enters the mobility solve.
        // Only prescribed motion can supply a fresh reaction here.
        float surface=contact[target+1].w;
        if(surface<0) {
            mobile[k]=max(0.,dot(n,plane.xyz)*plane.w);
            float3 travel=contactTravel(faces[3*t+k],p);
            if(mobile[k]>0) closing[k]=max(0.,dot(n,p.dt*p.stride*contact[target+1].xyz-travel));
        }
        if(!prescribedSurface(surface)) continue;
        shift[k]=plane.w*plane.xyz;
        lift[k]=dot(n,shift[k]);
    }
    if(any(mobile>0) && gap>0 && owner[i]!=owner[faces[3*t]]) {
        uint selectedFace;
        Corner own=directContact(i,selectedFace);
        float inward=-dot(own.plane.xyz,n)*own.plane.w;
        if(own.surface.w<0 && inward>0) {
            SweepTri patch=clothFace(t);
            float3 x0=previousAt(i);
            float3 foot=closest(x0,patch.a,patch.b,patch.c);
            if(distance(x0,foot)<=gap+contactTolerance) {
                float3 weights=saturate(coordinates(patch,float4(foot,0)));
                float load=dot(mobile,weights);
                // Leave room for the closing motion that will reach
                // this pair before the next sweep.
                float nextTravel=dot(closing,weights)+max(0.,dot(n,contactTravel(i,p)-p.dt*p.stride*own.surface.xyz));
                if(load>0 && load+inward+nextTravel>=gap) squeeze=true;
            }
        }
    }
    // For folds of the same sheet, keep the tightest positive clearance
    // on each side of a corner. A negative depth denotes free space, so
    // it cannot supply support. An actual lift below takes precedence.
    if(planeOut.w<=0 && owner[i]==owner[faces[3*t]] && foldPoint(i)) {
        SweepTri other=clothFace(t);
        float3 point=pointAt(i);
        float room=-support(n,other.x-point,other.y-point,other.z-point);
        // A hit elsewhere on the query triangle cannot constrain
        // this corner outside the finite contact shell.
        if(room>0 && (planeOut.w==0 || room < -planeOut.w) &&
           distance(point,closest(point,other.x,other.y,other.z))<=gap+contactTolerance) {
            planeOut=float4(n,-room);
            motionOut.w=asfloat(t);
        }
    }
    if(!any(lift>0)) return;
    if(owner[i]==owner[faces[3*t]]) {
        float3 start=previousAt(i);
        SweepTri samplePoint={start,start,start,start,start,start};
        float limit=layerClearance(p,samplePoint,i,start,n,gap,0.);
        if(limit>0) {
            SweepTri patch=clothFace(t);
            // A distant tip can still be overtaken by the backing lift.
            // Keep its barrier, but transmit static pressure only locally.
            gap=distance(start,closest(start,patch.a,patch.b,patch.c))>gap+contactTolerance ? skin : limit;
        }
    }
    // Test the footprint after the backing correction. An oblique
    // reaction can slide the supporting edge out from under a tip.
    float3 a=pointAt(faces[3*t])+shift[0];
    float3 b=pointAt(faces[3*t+1])+shift[1];
    float3 d=pointAt(faces[3*t+2])+shift[2];
    float3 x=pointAt(i);
    float3 w;
    float depth=shellExit(a-x,b-x,d-x,n,gap,w);
    if(depth<=0 || dot(w,lift)<=0) return;
    // Inherit the moving patch, including its unsupported corners.
    // The backing reaction changes only the closing normal speed.
    float3 velocity=0;
    for(uint k=0;k<3;k++) {
        uint v=faces[3*t+k];
        float3 motion=contactTravel(v,p)/(p.dt*p.stride);
        if(lift[k]>0) {
            uint q=12*t+4*k;
            float3 axis=contact[q].xyz;
            motion+=axis*max(0.,dot(contact[q+1].xyz-motion,axis));
        }
        velocity+=w[k]*motion;
    }
    // Competing patches must be ranked by what they can still
    // resolve after direct contacts, not by their raw penetration.
    float4 hit=float4(n,depth);
    float score=depth,prior=planeOut.w;
    if(prior>0) {
        uint selected;
        Corner c=directContact(i,selected);
        if(c.surface.w>0) {
            float4 other=contact[selected+1];
            bool resolvedHit;
            float friction;
            float3 dx=c.plane.xyz*c.plane.w-contactDrag(c,i,p,friction,resolvedHit);
            dx=serveDirect(dx,other,c.second);
            score=deficit(hit,dx,c,other);
            prior=deficit(planeOut,dx,c,other);
        }
    }
    if(score>prior || (score==prior && earlierFace(t,uint(motionOut.w-2.)))) {
        planeOut=hit;
        motionOut=float4(velocity,2.+float(t));
    }
}
float3 pinAt(uint i,float t) {
    float3 x;
    for(uint k=0;k<3;k++) {
        uint j=3*i+k;
        x[k]=t==1?pinEnd[j]:lerp(pinStart[j],pinEnd[j],t);
    }
    return x;
}
float3 tetColumn(uint k) {
    return asfloat(uint3(elements[k],elements[k+1],elements[k+2]));
}
// The determinant along a linear motion is cubic. Its four Bernstein
// coefficients are the endpoint determinants and the two mixed triple
// products (scaled by three below). Positive controls certify the entire
// interval. An inconclusive interval triggers a shorter step from
// the committed frame, never clamping an authored pin.
float edgeScale(float3 a,float3 b) {
    float3 extent=max(abs(a),abs(b));
    return max(extent.x,max(extent.y,extent.z));
}
bool positiveSweep(uint4 e,uint offset,float3 x,float3 y,float3 z) {
    float3 a=previousAt(offset+e.x);
    float3 u=previousAt(offset+e.y)-a,v=previousAt(offset+e.z)-a,w=previousAt(offset+e.w)-a;
    float3 vw=cross(v,w),yz=cross(y,z);
    float3 mixed=cross(v,z)+cross(y,w);
    // Cancellation can reverse the sign near collapse. Each mixed sum
    // contains 18 signed monomials, with at most 12 rounded operations
    // along each path (including edge differences). Allow 320 units of
    // f32 roundoff times a bound on any single monomial.
    float tol=2e-5*edgeScale(x,u)*edgeScale(y,v)*edgeScale(z,w);
    float p0=dot(u,vw),p3=dot(x,yz);
    if(!(tol>0 && p0>tol && p3>tol)) return false;
    float m1=dot(x,vw)+dot(u,mixed),m2=dot(u,yz)+dot(x,mixed);
    if(m1>tol && m2>tol) return true;
    // A positive curve can have negative controls. Split at the estimated
    // local minimum before refining the simulation clock. The root is
    // only a split location. Both subcurves must certify independently.
    float p1=m1/3.,p2=m2/3.;
    float d0=p1-p0,d1=p2-p1,d2=p3-p2;
    float A=d0-2*d1+d2,B=d1-d0;
    float disc=B*B-A*d0;
    if(!(disc>0)) return false;
    float root=sqrt(disc);
    if(B<0 && A<=0) return false;
    float t=B>=0 ? -d0/(B+root) : (root-B)/A;
    if(!(t>0 && t<1)) return false;
    float l=lerp(p0,p1,t),mid=lerp(p1,p2,t),r=lerp(p2,p3,t);
    float ll=lerp(l,mid,t),rr=lerp(mid,r,t);
    // The shared endpoint is a convex combination of ll and rr.
    return min(min(l,r),min(ll,rr))>2*tol;
}
float2 solidBlock(float dt,float volume,float shear,float bulk,
                  float3 f,float3 g,float3 h,float J,float gg,float gj,float jj,float metric,bool primal) {
    float t=volume*dt*dt, mu=shear*t;
    // At a rotation the two row gradients coincide. Their rank-one
    // solve controls dilation but leaves deviatoric stress explicit.
    // Bound its tangent by 2 mu times the trace of the mass-weighted
    // shape-gradient Gram matrix. Limit a single projection to the
    // full strain error, preserving the modulus for resolved modes.
    mu/=max(1.,2.*mu*metric);
    // Keep the linearized bulk modulus independent of the shear solve.
    float k=bulk*t+mu/3.;
    float alpha=mu/max(1e-30,dot(f,f)+dot(g,g)+dot(h,h));
    // Scale before multiplying. Unscaled metric products grow as length^-10.
    float ag=alpha*gg,aj=alpha*gj,kg=k*gj,kj=k*jj;
    // Add k*(1-J)^3/J² to compressive pressure on real cells.
    // The cubic onset preserves the small-strain response. The energy
    // diverges at collapse. A star can be singular with healthy cells.
    // Scale the determinant row by the reciprocal stiffness multiplier
    // so the solve never has to divide by a vanishing determinant.
    float compression=max(0.,1.-J);
    // A zero mass-weighted cofactor has no mobile pressure direction.
    // Keep the identity there even if F rounded to a singular matrix.
    float compliance=primal && jj>0. && J<1. ? J*J/(J*J+compression*compression) : 1.;
    float rhs=mu*compliance+k*(1-J);
    // Scale both equations, including the identity and RHS, by the same
    // power of two. Even finite entries can overflow in the 2x2 products.
    float peak=max(max(abs(ag),abs(aj)),max(abs(kg),abs(kj)));
    // Normalize by the largest matrix exponent, keeping the scale normal.
    uint exponent=min(253u,max(127u,asuint(peak)>>23));
    float unit=asfloat((254u-exponent)<<23);
    ag*=unit; aj*=unit; kg*=unit; kj*=unit; mu*=unit; rhs*=unit;
    float denom=unit*((unit+ag)*compliance+kj)+max(0.,ag*kj-aj*kg);
    float stretch=(-mu*(unit*compliance+kj)-aj*rhs)/denom;
    // Solve for the sum directly. At rest the gradients coincide and
    // the large opposing impulses would otherwise lose cancellation.
    float sum=(unit*(rhs-mu*compliance)+rhs*(ag-aj)+mu*(kg-kj))/denom;
    return float2(stretch,sum);
}
void projectStar(uint index,float dt) {
    uint base=elements[index],centre=elements[base];
    uint start=base+5,end=start+4*elements[base+1];
    // In the elastic reference frame F = I + grad(displacement).
    // This keeps an oblique rest mesh exactly stress free. Plastic
    // flow changes the inverse basis, so it uses the current edges.
    bool elastic=elements[elements[0]-1]==0;
    float3 origin=pointAt(centre),f=float3(elastic?1.:0.,0,0),g=f.zxy,h=f.yzx;
    for(uint k=start;k<end;k+=4) {
        float3 r=pointAt(elements[k])-origin,q=tetColumn(k+1);
        if(elastic) r-=restAt(elements[k])-restAt(centre);
        f+=r*q.x; g+=r*q.y; h+=r*q.z;
    }
    float3 u=cross(g,h),v=cross(h,f),w=cross(f,g);
    float gg=0,gj=0,jj=0,metric=0;
    for(uint k=start;k<end;k+=4) {
        float3 q=tetColumn(k+1);
        float3 a=f*q.x+g*q.y+h*q.z,b=u*q.x+v*q.y+w*q.z;
        float inv=weight[elements[k]];
        metric+=inv*dot(q,q);
        gg+=inv*dot(a,a); gj+=inv*dot(a,b); jj+=inv*dot(b,b);
    }
    float2 impulse=solidBlock(dt,asfloat(elements[base+2]),asfloat(elements[base+3]),
        asfloat(elements[base+4]),f,g,h,dot(f,u),gg,gj,jj,metric,false);
    // Form the stress before applying the shape gradients. Near a
    // rotation, subtracting two rounded nodal forces injects momentum.
    float3 P=(f-u)*impulse.x+u*impulse.y;
    float3 Q=(g-v)*impulse.x+v*impulse.y;
    float3 R=(h-w)*impulse.x+w*impulse.y;
    float3 reaction=0;
    for(uint k=start;k<end;k+=4) {
        uint id=elements[k];
        if(id==centre) continue;
        float3 q=tetColumn(k+1);
        float3 force=P*q.x+Q*q.y+R*q.z;
        reaction-=force;
        shift(id,pointAt(id),force*weight[id]);
    }
    shift(centre,origin,reaction*weight[centre]);
}
void projectSolid(uint i,float dt,bool checkOnly,uint offset) {
    uint base=elements[0]+16*i;
    uint4 e=uint4(elements[base],elements[base+1],elements[base+2],elements[base+3]);
    float3 a=pointAt(e.x), b=pointAt(e.y), c=pointAt(e.z), d=pointAt(e.w);
    float3 x=b-a,y=c-a,z=d-a;
    if(checkOnly ? !positiveSweep(e,offset,x,y,z) : !(dot(x,cross(y,z))>0)) {
#ifdef PHYSIKA_CPP
        visits[0]|=8u;
#else
        uint unused;
        InterlockedOr(visits[0],8u,unused);
#endif
        return;
    }
    if(checkOnly) return;
    float wa=weight[e.x],wb=weight[e.y],wc=weight[e.z],wd=weight[e.w];
    // A prescribed cell inside a moving mesh still needs the sweep,
    // but has no material degrees of freedom to project.
    if(wa+wb+wc+wd==0.) return;
    float3 B=tetColumn(base+4),C=tetColumn(base+7),D=tetColumn(base+10);
    float volume=asfloat(elements[base+13]);
    float shear=asfloat(elements[base+14]),bulk=asfloat(elements[base+15]);
    // Stable neo-Hookean XPBD. Solve the stretch and determinant rows
    // together. Scale the stretch gradient by |F| so neither its norm
    // nor the shifted volume target needs a square root or division.
    bool elastic=elements[elements[0]-1]==0;
    if(elastic) {
        float3 ref=restAt(e.x);
        x-=restAt(e.y)-ref; y-=restAt(e.z)-ref; z-=restAt(e.w)-ref;
    }
    float3 one=float3(elastic?1.:0.,0,0);
    float3 f=one+x*B.x+y*B.y+z*B.z,g=one.zxy+x*C.x+y*C.y+z*C.z,h=one.yzx+x*D.x+y*D.y+z*D.z;
    float3 gb=f*B.x+g*C.x+h*D.x,gc=f*B.y+g*C.y+h*D.y,gd=f*B.z+g*C.z+h*D.z;
    float3 ga=-gb-gc-gd;
    float3 u=cross(g,h),v=cross(h,f),w=cross(f,g);
    float3 jb=u*B.x+v*C.x+w*D.x,jc=u*B.y+v*C.y+w*D.y,jd=u*B.z+v*C.z+w*D.z,ja=-jb-jc-jd;
    float gg=wa*dot(ga,ga)+wb*dot(gb,gb)+wc*dot(gc,gc)+wd*dot(gd,gd);
    float gj=wa*dot(ga,ja)+wb*dot(gb,jb)+wc*dot(gc,jc)+wd*dot(gd,jd);
    float jj=wa*dot(ja,ja)+wb*dot(jb,jb)+wc*dot(jc,jc)+wd*dot(jd,jd);
    float3 r=float3(B.x,C.x,D.x),s=float3(B.y,C.y,D.y),t=float3(B.z,C.z,D.z);
    float metric=wa*dot(r+s+t,r+s+t)+wb*dot(r,r)+wc*dot(s,s)+wd*dot(t,t);
    float2 impulse=solidBlock(dt,volume,shear,bulk,f,g,h,dot(f,u),gg,gj,jj,metric,true);
    float stretch=impulse.x,sum=impulse.y;
    // The first corner carries the equal and opposite reaction of
    // the three edge gradients, including when a corner is pinned.
    float3 fb=(gb-jb)*stretch+jb*sum;
    float3 fc=(gc-jc)*stretch+jc*sum;
    float3 fd=(gd-jd)*stretch+jd*sum;
    shift(e.x,a,-(fb+fc+fd)*wa);
    shift(e.y,b,fb*wb);
    shift(e.z,c,fc*wc);
    shift(e.w,d,fd*wd);
}

float targetLength(Edge e,Params p) {
    float target=e.rest;
    if(p.elapsed<e.duration) target=lerp(e.initial,target,smoothstep(0.,e.duration,p.elapsed));
    uint section=elements[2];
    if(e.mode==0 && shaped(section,e.a) && shaped(section,e.b))
        target=length(shapePoint(section,e.a,p.frac)-shapePoint(section,e.b,p.frac));
    return target;
}

void projectEdges(Params p,uint begin,uint end) {
    float dt=p.dt;
    for(uint i=begin;i<end;i++) {
        Edge e=edges[i];
        if(e.a==0xffffffffu) continue;
        float3 x=pointAt(e.a),y=pointAt(e.b),d=x-y;
        if(e.c!=0xffffffffu) {
            float target=e.rest;
            if(p.elapsed<e.duration) target=lerp(e.initial,target,smoothstep(0.,e.duration,p.elapsed));
            // The four gradients sum to zero. Evaluate relative to u
            // to avoid subtracting far-away world-space midpoints.
            float3 u=pointAt(e.c),v=pointAt(e.d);
            float a=1.-e.fraction,b=e.fraction,c=e.projection-1.,h=-e.projection;
            float3 r=(x-u)+b*(y-x)+h*(v-u);
            float3 axis=v-u;
            float3 left=cross(axis,x-u),right=cross(axis,y-u);
            float hl=length(left),hr=length(right);
            left/=max(hl,1e-18);
            right/=max(hr,1e-18);
            uint section=elements[2];
            bool driven=shaped(section,e.a) && shaped(section,e.b) &&
                        shaped(section,e.c) && shaped(section,e.d);
            float3 unit=0;
            float cosine=1.,sine=0.;
            if(driven) {
                // Unfold the right arm by the authored turn before
                // measuring the local gap. A turn is continuous across
                // closure even when its signed half-angle changes sign.
                float3 origin=shapePoint(section,e.c,p.frac);
                float3 A=shapePoint(section,e.a,p.frac)-origin;
                float3 B=shapePoint(section,e.b,p.frac)-origin;
                float3 edge=shapePoint(section,e.d,p.frac)-origin;
                float3 L=cross(edge,A),R=cross(edge,B);
                float lh=length(L),rh=length(R);
                // Do not divide by an axis below float resolution
                // relative to the arms when computing their feet.
                float span=max(length(x-u),length(y-u));
                if(min(min(lh,rh),min(hl,hr))<=1e-18 ||
                   length(axis)<=1.1920929e-7*span) continue;
                // Equal moments about the hinge even after one arm
                // stretches more than the other.
                a=hr/(hl+hr);
                b=hl/(hl+hr);
                L/=lh;
                R/=rh;
                cosine=-dot(L,R);
                sine=dot(L,cross(R,edge/length(edge)));
                unit=axis/length(axis);
                right=cosine*right+sine*cross(unit,right);
                target=0.;
            }
            // Project on the bisector of unit face normals. Use
            // the equivalent radial bisector for acute interior
            // angles so the normals cannot cancel at closure.
            float3 normal=dot(left,right)>0 ? cross(left+right,axis) : left-right;
            normal/=max(length(normal),1e-18);
            float radial=dot(r,normal);
            float3 rotated=normal,gc=normal,gd=normal;
            float denom=a*a*weight[e.a]+b*b*weight[e.b]+c*c*weight[e.c]+h*h*weight[e.d];
            if(driven) {
                // Rotate the impulse back and return each arm's reaction
                // through its own foot on the hinge.
                rotated=cosine*normal-sine*cross(unit,normal);
                float3 ga=a*normal,gb=b*rotated;
                radial=dot(ga,x-u)+dot(gb,y-u);
                gd=-(dot(x-u,unit)*ga+dot(y-u,unit)*gb)/length(axis);
                gc=-ga-gb-gd;
                c=h=1.; // endpoint coefficients are included in gc and gd
                denom=dot(ga,ga)*weight[e.a]+dot(gb,gb)*weight[e.b]+
                      dot(gc,gc)*weight[e.c]+dot(gd,gd)*weight[e.d];
            }
            float error=sign(radial)*(abs(radial)-target);
            if(e.compressionDamping!=0.) {
                // The plastic set is signed. Beyond a right angle the
                // radial bisector always points towards the two arms.
                float orientation=dot(left,right)>0 && dot(left,y-u)<0 ? -1. : 1.;
                error=radial-orientation*e.compressionDamping;
            }
            // Limit bending moment as a fold sharpens.
            float alpha=e.compliance*max(1.,abs(error)/e.limit)/(dt*dt);
            float impulse=error/(denom+alpha);
            shift(e.a,x,-a*weight[e.a]*(normal*impulse));
            shift(e.b,y,-b*weight[e.b]*(rotated*impulse));
            shift(e.c,u,-c*weight[e.c]*(gc*impulse));
            shift(e.d,v,-h*weight[e.d]*(gd*impulse));
            continue;
        }
        float target=targetLength(e,p);
        float l=length(d);
        if(e.mode!=0 && l<=target) continue;
        float compliance=l<=target && e.compression!=-2 ? e.compression : e.compliance;
        float damping=l<=target && e.compression!=-2 ? e.compressionDamping : e.tensionDamping;
        if(compliance<0 && damping==0) continue;
        float error=l-target;
        float mobility=weight[e.a]+weight[e.b];
        if(damping>0) {
            // Implicit axial dashpot. Compare lengths at the two ends of
            // this elastic step, even between contact sweeps.
            uint offset=p.stride>1?p.vertices:0;
            float start=length(previousAt(offset+e.a)-previousAt(offset+e.b));
            if(compliance<0) {
                float3 impulse=d*((l-start)/max(l,1e-12))/(mobility+1/(dt*damping));
                shift(e.a,x,-weight[e.a]*impulse);
                shift(e.b,y,weight[e.b]*impulse);
                continue;
            }
            float gamma=damping*compliance/dt;
            error+=gamma*(l-start);
            mobility*=1+gamma;
        }
        float3 dx=distanceImpulse(d,l,error,mobility,compliance,dt);
        // One projection per elastic substep. The XPBD multiplier
        // is force times dt², before applying either inverse mass.
        if(e.maxForce>0) {
            float cap=e.maxForce*dt*dt;
            float magnitude=length(dx);
            if(magnitude>cap) dx*=cap/magnitude;
        }
        float excess=l-target*(1.+e.limit);
        float w=weight[e.a]+weight[e.b];
        if(e.limit>0 && excess>0 && w>0 && excess*l>dot(d,dx)*w) {
            float3 lock=d*(excess/(l*w));
            // Above the material schedule (Model::materialSteps), a
            // shorter motion step must not convert carry-over stretch
            // into a larger launch speed. Restore the full position,
            // but only arrest separation in the current velocity.
            // Earlier geometric corrections are absent from that velocity.
            if(splitRecovery(p)) {
                float3 travel;
                for(uint k=0;k<3;k++)
                    travel[k]=dt*(vel[3*e.a+k]-vel[3*e.b+k])+correction[3*e.a+k]-correction[3*e.b+k];
                float separating=min(excess*l,dot(d,travel));
                dx=d*(max(0.,separating)/(l*l*w));
                shift(e.a,x,-weight[e.a]*dx);
                shift(e.b,y,weight[e.b]*dx);
                put(e.a,x-weight[e.a]*lock);
                put(e.b,y+weight[e.b]*lock);
                continue;
            }
            dx=lock;
        }
        if(e.mode!=0) {
            // A taut two-link path can cross a collider corner. Use the
            // mobile components of both endpoint gradients in its solve.
            uint base=supportBase(p)+p.vertices;
            float4 A=contact[base+e.a],B=contact[base+e.b];
            if(A.w>0 || B.w>0) {
                float3 a=d,b=d;
                if(A.w>0) a-=A.xyz*max(0.,dot(A.xyz,d));
                if(B.w>0) b-=B.xyz*min(0.,dot(B.xyz,d));
                float den=weight[e.a]*dot(a,a)+weight[e.b]*dot(b,b);
                float scale=(l-target)*l/(den+l*l*e.compliance/(dt*dt));
                // Stop at the closest reachable point on this search
                // line. Nearly blocked gradients otherwise overshoot when
                // the support makes the prescribed span infeasible.
                float3 change=weight[e.a]*a+weight[e.b]*b;
                scale=min(scale,den/max(dot(change,change),1e-30));
                shift(e.a,x,-weight[e.a]*a*scale);
                shift(e.b,y,weight[e.b]*b*scale);
                continue;
            }
        }
        shift(e.a,x,-weight[e.a]*dx);
        shift(e.b,y,weight[e.b]*dx);
    }
}

float3 sectionAxis(uint i,uint n) {
    uint first=offsets[n+i].x,last=offsets[n+i].y;
    float3 t=pointAt(incident[last-1])-pointAt(i);
    if(last-first==2) t+=pointAt(i)-pointAt(incident[first]);
    return t/max(length(t),1e-20);
}

void transferPair(Params p,uint link,uint3 id,SweepTri f,uint t,float3 n,float gap,inout bool squeeze) {
    uint side=dot(n,cross(f.b-f.a,f.c-f.a))<0?2:0;
    for(uint k=0;k<3;k++) {
        if(weight[id[k]]==0) continue;
        uint slot=link+4*k+side;
        float4 plane=contact[slot],motion=contact[slot+1];
        transmit(plane,motion,p,t,id[k],n,gap,squeeze);
        contact[slot]=plane;
        contact[slot+1]=motion;
    }
}

void walkFaces(Params p,uint begin,uint end) {
    float dt=p.dt;
    for(uint leaf=begin;leaf<end;leaf++) {
        uint i=order[leaf];
        bool rod=compactRods();
        uint stride=rod?8:12;
        bool transmitPass=p.passId==56;
        bool squeeze=false;
        uint link=12*p.leaves+12*i;
        if(transmitPass && p.roundIndex==0 && contact[link].w==0) {
            suspendWalk(p,1+leaf-p.start,0);
            continue;
        }
        SweepTri f=clothFace(i);
        uint3 id=uint3(faces[3*i],faces[3*i+1],faces[3*i+2]);
        // A fully prescribed face remains in the tree for other queries.
        // None of its vertices consumes its own response.
        if(weight[id.x]+weight[id.y]+weight[id.z]==0) {
#ifdef PHYSIKA_CPP
            if(p.slack>0) visits[1+leaf-p.start]=1;
#else
            if(!transmitPass && p.batchSize!=0 && visits[1]!=0) visits[2+leaf]=0;
#endif
            if(!rod && !transmitPass) contact[link]=0;
            continue;
        }
        float shell=materials[owner[id.x]].shell;
        Corner corners[3];
        uint lane=1+leaf-p.start;
        uint node=1,work=0,t;
        if(p.roundIndex!=0) {
            node=visits[lane];
            if(node==0) continue;
        }
        // Keep an ordered prefix of the touching pairs found by the direct
        // walk. Each face owns up to sixteen (normal, face) tuples and packed
        // gap vectors beyond the graph. The first transmission slot carries
        // the count and the next tree node until transmission starts.
        uint count=0,resume=0;
        uint start=p.rowBase+3*p.vertices+(p.pairLimit+p.pairLimit/4)*i;
        bool cache=p.pairLimit!=0;
        if(cache && (transmitPass ? p.roundIndex==0 : p.roundIndex!=0)) {
            count=uint(contact[link].w);
            resume=asuint(contact[link].x);
        }
        bool resting=!rod && !transmitPass && p.roundIndex!=0 && contact[link].w!=0;
        for(uint k=0;k<3;k++) {
            uint q=stride*i+4*(rod?min(k,1u):k);
            Corner c={0,0,0,0,0,0,0};
            if(transmitPass) {
                if(p.roundIndex==0) {
                    contact[link+4*k]=0;
                    contact[link+4*k+1]=0;
                    contact[link+4*k+2]=0;
                    contact[link+4*k+3]=0;
                }
            } else if(p.roundIndex!=0) {
                c.plane=contact[q];
                c.surface=contact[q+1];
                c.second=contact[q+2];
                c.time=contact[q+3].x;
                c.opening=contact[q+3].y;
                c.secondSpeed=contact[q+3].z;
                c.secondKey=contact[q+3].w;
            }
            corners[k]=c;
        }
        if(cache && transmitPass && p.roundIndex==0) {
            for(uint r=0;r<count;r++) {
                float4 pair=contact[start+r];
                float gap=contact[start+p.pairLimit+r/4][r%4];
                transferPair(p,link,id,f,asuint(pair.w),pair.xyz,gap,squeeze);
            }
            // Continue immediately after the last saved pair. A short
            // prefix covers the entire walk and leaves a zero cursor.
            node=resume;
        }
        // Corner proximity misses interior edge pairs. Sweep at the full
        // thickness for both folding cloth and prescribed collision meshes.
        float pad=max(skin,max(shell+p.shell,materials[owner[id.x]].selfGap));
        bool3 secondary=bool3(incident[offsets[id.x].x]!=i,incident[offsets[id.y].x]!=i,incident[offsets[id.z].x]!=i);
        // Query in leaf order so each walk can reuse its refitted bounds.
        Bounds swept=tree[p.leaves+leaf];
        float3 lo=lower(swept),hi=upper(swept);
        Bounds box;
        // Expand the query once instead of padding every visited node.
        uint section=elements[2];
        uint mapStart=section!=0?elements[section+6]:0;
        if(mapStart!=0 && elements[mapStart+id.x]==elements[mapStart+id.x+1] &&
           elements[mapStart+id.y]==elements[mapStart+id.y+1] &&
           elements[mapStart+id.z]==elements[mapStart+id.z+1]) mapStart=0;
        float radius=pad;
        // A certificate counts the nearby leaves plus one. Zero means
        // the traversal could not certify a bounded neighbourhood.
        uint entry=lane, targetNode=0;
        float slack=p.slack;
#ifndef PHYSIKA_CPP
        // Device queries may be sliced, so index lists by global leaf.
        entry=2+leaf;
        slack=0;
        if(p.batchSize!=0 && !transmitPass)
            slack=visits[1]!=0?p.slack:-p.slack;
#endif
        bool clear=slack>0;
        uint list=entry-leaf+p.leaves+leaf*p.batchSize;
        uint size=1,cursor=1;
        if(slack<0) size=visits[entry];
        bool reuse=slack<0 && size!=0;
        if(reuse) node=0;
        radius+=max(0.,slack);
        while(true) {
            if(reuse) {
                if(cursor==size) break;
                uint target=visits[list+cursor-1];
                ++cursor;
                box=tree[target];
                if(any(lo-pad>upper(box)) || any(lower(box)>hi+pad)) continue;
                t=order[target-p.leaves];
            } else
            if(!nextLeaf(node,work,p,p.leaves,0,lo-radius,hi+radius,t,box,targetNode)) break;
            uint a=faces[3*t],b=faces[3*t+1],c=faces[3*t+2];
            if(i==t) continue;
            if(elements[1]!=0 && id.y==id.z && b==c &&
               (id.x==a || id.x==b || id.y==a || id.y==b)) continue;
            float gap=owner[id.x]==owner[a]?materials[owner[a]].selfGap:shell+materials[owner[a]].shell;
            if(gap==0) continue;
            // Each corner is covered by the sweep of its first
            // incident face. If that face shares a vertex with the
            // target, sweep just its independent corners instead.
            bool3 shared=(id==a) | (id==b) | (id==c);
            if(mapStart!=0) {
                for(uint k=0;k<3;k++)
                    if(!shared[k] && joinedCorner(section,mapStart,p.vertices,id[k],id,uint3(a,b,c),p.frac,gap)) {
                        shared[k]=true;
                        // Adjacency can disappear without motion.
                        clear=false;
                    }
            }
            if(transmitPass && (any(shared) || weight[a]+weight[b]+weight[c]==0)) continue;
            SweepTri query=f;
            uint3 sample=id;
            if(any(shared)) {
                shared |= secondary;
                if(all(shared)) continue;
                uint r=!shared.x?0:(!shared.y?1:2);
                float3 start=r==0?f.a:(r==1?f.b:f.c);
                float3 finish=r==0?f.x:(r==1?f.y:f.z);
                if(shared.x) { query.a=start; query.x=finish; sample.x=id[r]; }
                if(shared.y) { query.b=start; query.y=finish; sample.y=id[r]; }
                if(shared.z) { query.c=start; query.z=finish; sample.z=id[r]; }
            }
            // The leaf already holds the target's exact swept bounds.
            float3 qlo=lo,qhi=hi;
            if(any(shared)) {
                // With only one independent corner all three copies coincide.
                if((shared.x && shared.y) || (shared.x && shared.z) || (shared.y && shared.z)) {
                    qlo=smaller(query.a,query.x);
                    qhi=larger(query.a,query.x);
                } else {
                    qlo=low(query);
                    qhi=high(query);
                }
            }
            bool sameSheet=owner[id.x]==owner[a];
            bool coincident=false;
            float pairGap=gap;
            bool measureEarly=clear && mapStart==0 && !rod && p.rowBase>supportBase(p)+2*p.vertices;
            if(clear) {
                float wide=gap+slack;
                if(any(qlo>upper(box)+wide)||any(lower(box)>qhi+wide)) continue;
                SweepTri candidate=clothFace(t);
                float3 axis=(query.a-candidate.a)+(query.b-candidate.b)+(query.c-candidate.c);
                if(separated(query,candidate,wide,axis)) continue;
                float3 n=cross(candidate.b-candidate.a,candidate.c-candidate.a);
                if(separated(query,candidate,wide,dot(axis,n)<0?-n:n) ||
                   separated(query,candidate,wide,cross(candidate.b-candidate.a,n)) ||
                   separated(query,candidate,wide,cross(candidate.c-candidate.b,n)) ||
                   separated(query,candidate,wide,cross(candidate.a-candidate.c,n))) continue;
                // A fine grid has many neighbours inside the nominal shell
                // but outside the smaller clearance allowed by its rest
                // shape. Exclude those from the list with the same margin.
                // A changing join can change the sampled corners, so only
                // use a fixed rest clearance for a stable query.
                if(measureEarly) {
                    pairGap=restClearance(sample,uint3(a,b,c),gap,sameSheet,coincident);
                    wide=pairGap+slack;
                    if(pairGap<gap && (any(qlo>upper(box)+wide) || any(lower(box)>qhi+wide) ||
                       separated(query,candidate,wide,axis))) continue;
                }
                if(size<=p.batchSize) {
                    visits[list+size-1]=targetNode;
                    ++size;
                } else clear=false;
            }
            if(slack>0 && (any(lo>upper(box)+pad)||any(lower(box)>hi+pad))) continue;
            if((any(shared) || gap<pad) &&
               (any(qlo>upper(box)+gap)||any(lower(box)>qhi+gap))) continue;
            SweepTri g=clothFace(t);
            float3 center=(query.a-g.a)+(query.b-g.b)+(query.c-g.c);
            if(separated(query,g,gap,center)) continue;
            float3 normal=cross(g.b-g.a,g.c-g.a);
            if(materials[owner[a]].backfaceCull!=0 && behindFace(query,g,normal)) continue;
            float4 witness;
            float v=weight[a]+weight[b]+weight[c];
            bool fixedSurface=v==0;
            // Nearby layers can overlap every in-plane axis. Test the
            // target normal facing the query, then the three edge axes.
            // Separation at both ends on a fixed axis covers the sweep.
            // A segment has zero face normal. For nearly parallel fibres
            // project the centre offset perpendicular to the target edge.
            // The same swept support test certifies all four endpoints.
            if(rod) {
                float3 axis=g.b-g.a;
                if(separated(query,g,gap,cross(axis,cross(center,axis)))) continue;
            } else if(separated(query,g,gap,dot(center,normal)<0 ? -normal : normal) ||
               separated(query,g,gap,cross(g.b-g.a,normal)) ||
               separated(query,g,gap,cross(g.c-g.b,normal)) ||
               separated(query,g,gap,cross(g.a-g.c,normal))) continue;
            float initialGap=gap;
            if(!measureEarly) pairGap=restClearance(sample,uint3(a,b,c),gap,sameSheet,coincident);
            float opened=0;
            if(p.crossingBase!=0) {
                uint bit=initialPair(p,i,t);
                if(bit!=0) {
                    uint state=elements[bit];
                    if(state==0) continue;
                    if(state!=1) opened=asfloat(state);
                    coincident=true;
                    pairGap=min(gap,skin);
                }
            }
            gap=pairGap;
            if(gap<initialGap && (any(qlo>upper(box)+gap)||any(lower(box)>qhi+gap))) continue;
            float4 touching;
            SweepTri from=query,targetFace=g;
            if(opened>0) {
                from=suffix(query,opened);
                targetFace=suffix(g,opened);
            }
            float3 foot;
            float4 h=impact(from,targetFace,gap,0,coincident,witness,touching,foot);
            if(opened>0) witness.w=lerp(opened,1.,witness.w);
            // Transmission needs all direct reactions, including those
            // computed concurrently by the other faces.
            if(!rod && !fixedSurface && !any(shared) && touching.w>0) {
                resting=true;
                if(transmitPass) transferPair(p,link,id,f,t,touching.xyz,gap,squeeze);
                else if(cache && count<p.pairLimit) {
                    contact[start+count]=float4(touching.xyz,asfloat(t));
                    contact[start+p.pairLimit+count/4][count%4]=gap;
                    if(++count==p.pairLimit) {
                        resume=node;
                        // A replayed list has no live cursor. Continue in
                        // tree order after its most recent leaf.
                        if(reuse) resume=afterSubtree(visits[list+cursor-2]);
                    }
                }
            }
            if(transmitPass) continue;
            bool pressed=false,swept=false;
            float3 influence=0;
            if(sameSheet && !fixedSurface && !coincident && h.w>0) {
                float limit=layerClearance(p,query,id.x,witness.xyz+.5*gap*h.xyz,h.xyz,gap,witness.w);
                if(limit>0) {
                    // The first sweep locates the shell. Test the actual
                    // barrier over the entire path before changing either
                    // the normal or the footprint of a static reaction.
                    float4 hit,unused;
                    float4 barrier=impact(query,g,skin,0,false,hit,unused,foot);
                    if(barrier.w>0) {
                        swept=true;
                        h=barrier;
                        witness=hit;
                        // Distribute a unit displacement at the witness.
                        // Use the original face even for a collapsed query.
                        influence=saturate(coordinates(f,float4(foot,witness.w)));
                        influence/=max(1e-20,dot(influence,influence));
                    } else {
                        pressed=true;
                        float3 delta=featureSeparation(query.x,query.y,query.z,g.x,g.y,g.z,foot);
                        float len=length(delta);
                        h=float4(delta/max(len,1e-20),limit-len);
                        witness=float4(foot-delta,1.);
                    }
                }
            }
            if(h.w>0) {
                if(fixedSurface) h=attachedPlane(h,query,g,sample,gap);
                float time=witness.w;
                float3 ga=lerp(g.a,g.x,time),gb=lerp(g.b,g.y,time),gc=lerp(g.c,g.z,time);
                for(uint k=0;k<3;k++) {
                    if(shared[k]) continue;
                    float3 x=pointAt(id[k]);
                    float depth=h.w-support(h.xyz,x-query.x,x-query.y,x-query.z);
                    // The edge weights must also respect the swept plane
                    // at each corner. Both bounds act along the same normal.
                    if(swept) depth=max(depth,h.w*influence[k]);
                    if(depth<=0) continue;
                    float3 atHit=lerp(previousAt(id[k]),x,time);
                    float3 local=swept?witness.xyz:closest(atHit,ga,gb,gc);
                    if(pressed && distance(atHit,local)>gap+contactTolerance) continue;
                    float4 feature=float4(local,time);
                    float3 w=saturate(coordinates(g,feature));
                    w/=max(1e-20,w.x+w.y+w.z);
                    float3 other=w.x*(g.x-g.a)+w.y*(g.y-g.b)+w.z*(g.z-g.c);
                    // A supported partner cannot yield into its support.
                    // Propagate the anchored normal motion through layers.
                    uint base=supportBase(p)+p.vertices;
                    float4 supportA=contact[base+a],supportB=contact[base+b],supportC=contact[base+c];
                    float2 response=supportResponse(w,float3(weight[a],weight[b],weight[c]),
                        float3(dot(h.xyz,supportA.xyz),
                            dot(h.xyz,supportB.xyz),dot(h.xyz,supportC.xyz)));
                    float aligned=response.x,mobility=response.y;
                    float3 own=x-previousAt(id[k]);
                    float3 supportTravel=0;
                    if(aligned>0) {
                        supportTravel=dt*p.stride*(w.x*contact[base-p.vertices+a].xyz+
                            w.y*contact[base-p.vertices+b].xyz+w.z*contact[base-p.vertices+c].xyz);
                        float stop=max(0.,dot(supportTravel-other,h.xyz))*aligned;
                        other+=stop*h.xyz;
                        depth+=stop;
                    }
                    // The separating plane spans both triangles. A distant
                    // corner can be opening while a different edge closes.
                    // Recover the pair's existing shortfall, but count new
                    // closure only at this corner or the touching features.
                    if(!swept && !fixedSurface && touching.w>0 && distance(atHit,local)>gap) {
                        float closure=dot(other-own,h.xyz);
                        float4 hit=float4(witness.xyz+h.xyz*touching.w,0.);
                        // A shared corner can collapse query into a
                        // segment. Interpolate on the original triangle.
                        float approach=dot(surfaceTravel(g,witness)-surfaceTravel(f,hit),h.xyz);
                        depth=min(depth,max(0.,gap-touching.w)+max(0.,max(closure,approach)));
                        if(depth<=0) continue;
                    }
                    float share=weight[id[k]]/max(1e-20,weight[id[k]]+mobility);
                    float3 motion=lerp(own,other,share);
                    if(splitRecovery(p) && !fixedSurface) {
                        float3 travel=w.x*contactTravel(a,p)+w.y*contactTravel(b,p)+w.z*contactTravel(c,p);
                        travel+=max(0.,dot(supportTravel-travel,h.xyz))*aligned*h.xyz;
                        motion=lerp(contactTravel(id[k],p),travel,share);
                    }
                    // Static pressure between two mobile layers shares
                    // a reciprocal row. The backing reduces mobility,
                    // but cannot turn the other layer into a fixed jaw.
                    // recordRow requires three mobile partner vertices.
                    bool reciprocal=pressed && min(weight[a],min(weight[b],weight[c]))>0;
                    bool anchored=fixedSurface || (!reciprocal && aligned>0);
                    float4 surface=float4(motion/(dt*p.stride),anchored?2.+float(t):-1.-float(t));
                    float correctionDepth=depth*share;
                    float4 backing=contact[base+id[k]];
                    float into=saturate(-dot(h.xyz,backing.xyz));
                    if(!fixedSurface && aligned==0 && into>0 && into<1) {
                        float3 reference=dt*p.stride*contact[base-p.vertices+id[k]].xyz;
                        float opening=max(0.,dot(own-reference,backing.xyz));
                        if(correctionDepth*into>opening) {
                            // The free response would penetrate the support.
                            // Solve both normal constraints together. Pass 5
                            // removes the blocked component of the response.
                            float inverse=weight[id[k]];
                            float pinned=(weight[a]==0?w.x:0)+(weight[b]==0?w.y:0)+(weight[c]==0?w.z:0);
                            correctionDepth=supportedDepth(depth,opening,into,inverse,mobility,pinned);
                        }
                    }
                    gather(corners[k],id[k],float4(h.xyz,correctionDepth),surface,time,distance(atHit,local));
                }
            }
        }
        if(slack>0) visits[entry]=clear?size:0;
        if(squeeze) {
#ifdef PHYSIKA_CPP
            uint words,bytes;
            visits.GetDimensions(words,bytes);
            visits[words-lane]=32u;
#else
            uint unused;
            InterlockedOr(visits[0],32u,unused);
#endif
        }
        bool paused=suspendWalk(p,lane,node);
        if(transmitPass) continue;
        if(!rod) contact[link]=float4(asfloat(resume),0,0,cache?float(count):(resting?1.:0.));
        if(!rod && !resting) for(uint k=1;k<6;k++) contact[link+2*k]=0;
        for(uint j=0;!paused && j<p.wallCount;) {
            uint skip=boundary[j].escape;
            float radius=boundary[j].radius;
            SweepTri g=sweptWalls[j];
            float width=radius+shell;
            if(any(lo>high(g)+width)||any(low(g)>hi+width)) {
                j=skip!=0?skip:j+1;
            } else if(skip!=0) {
                ++j;
            } else {
                float4 witness;
                float4 unused;
                float3 foot;
                float4 h=impact(f,g,shell,radius,false,witness,unused,foot);
                if(h.w>0) {
                    float3 delta=radius>0?travel(g):surfaceTravel(g,witness);
                    // Bound the support plane by the actual moving
                    // feature, not the fastest corner of a rotating wall.
                    if(radius==0) {
                        float3 end=witness.xyz+(1-witness.w)*delta;
                        h.w=min(h.w,shell+dot(h.xyz,end)+support(-h.xyz,f.x,f.y,f.z));
                    }
                    for(uint k=0;k<3;k++) {
                        float3 x=pointAt(id[k]);
                        float depth=h.w-support(h.xyz,x-f.x,x-f.y,x-f.z);
                        gather(corners[k],id[k],float4(h.xyz,depth),float4(delta/(dt*p.stride),1.),
                               witness.w,dot(h.xyz,previousAt(id[k])-g.a));
                    }
                }
                j++;
            }
        }
        for(uint k=0;k<(rod?2:3);k++) {
            uint q=stride*i+4*k;
            Corner c=corners[k];
            contact[q]=c.plane;
            // Empty corners have no manifold to resume or consume.
            if(c.plane.w<=0 && !paused) continue;
            contact[q+1]=c.surface;
            contact[q+2]=c.second;
            contact[q+3]=float4(c.time,c.opening,c.secondSpeed,c.secondKey);
        }
    }
}

// Keep the contact traversal's register and stack requirements out of
// every colour dispatch. The host streams all colours in one invocation.
#ifndef PHYSIKA_CPP
[shader("compute")]
[numthreads(64,1,1)]
void cloth_project(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    // A short run of colours fits in one workgroup. Synchronize all
    // lanes, including idle lanes, before consuming the next colour.
    if(p.laneWidth>1) {
        uint base=p.start, cursor=p.laneWidth;
        while(base<p.start+p.count) {
            uint size=elements[cursor++];
            if(tid.x<size) projectEdges(p,base+tid.x,base+tid.x+1);
            base+=size;
            if(base<p.start+p.count) DeviceMemoryBarrierWithGroupSync();
        }
    } else if(tid.x<p.count) projectEdges(p,p.start+tid.x,p.start+tid.x+1);
}
#endif

void refitNode(uint i) {
    Bounds a=tree[2*i],b=tree[2*i+1];
    tree[i]=boundsOf(smaller(lower(a),lower(b)),larger(upper(a),upper(b)));
}

void linksPass(Params p,uint begin,uint end) {
    if(p.passId==42 || p.passId==44 || p.passId==45) {
        for(uint i=begin;i<end;i++) linkPoint(i,p);
    } else if(p.passId==40 || p.passId==41 || p.passId==43) for(uint i=begin;i<end;i++) {
        projectLink(i,p);
    }
}

void rodsPass(Params p,uint begin,uint end) {
    float dt=p.dt;
    if(p.passId==30) {
        for(uint i=begin;i<end;i++) projectRod(i,dt,p.begin,p.frac,p.stride>1?p.vertices:0);
    } else if(p.passId==31) for(uint i=begin;i<end;i++) {
        uint h=elements[1]+2+11*i;
        uint first=elements[h],count=elements[h+1];
        for(uint j=0;j<count;j++) {
            uint a=first+14*j;
            float l=length(pointAt(elements[a])-pointAt(elements[a+1]));
            if(l>1e-12 && l<1.02*asfloat(elements[a+2]) &&
               isfinite(asfloat(elements[a+4])) && isfinite(asfloat(elements[a+5]))) continue;
#ifdef PHYSIKA_CPP
            visits[0]|=4u;
#else
            uint unused;
            InterlockedOr(visits[0],4u,unused);
#endif
            break;
        }
    }
}

void solidPass(Params p,uint begin,uint end) {
    float dt=p.dt;
    if(p.passId==23) for(uint i=begin;i<end;i++) projectStar(i,dt);
    else if(p.passId>=20 && p.passId<=22) for(uint i=begin;i<end;i++) {
        projectSolid(i,dt,p.passId!=20,p.passId==21 && p.stride>1?p.vertices:0);
    }
}

void pressurePass(Params p,uint begin,uint end) {
    float dt=p.dt;
    // Fixed face order within blocks, then fixed block order per shell.
    // All moments are relative to a moving vertex to avoid world-origin loss.
    if(p.passId==14) for(uint i=begin;i<end;i++) {
        FaceBlock block=faceBlocks[i];
        float3 origin=pointAt(block.root),moment=0,speed=0;
        float volume=0,area=0;
        float4 mx=0,my=0,mz=0;
        float density=chambers[rest[block.root].chamber-1].density;
        // A corner of a quad (x,b,c,d) receives half of each of the
        // three incident triangles over both diagonals. Factor their
        // area vectors into one cross product. Setting d=c gives a
        // triangle. Reuse the gradient in prediction and sum x·grad V
        // in fixed order (Euler's identity gives 3V for a cubic).
        if(density==0) {
            for(uint j=0;j<block.size;j++) {
                uint u=incident[block.points+j];
                float3 x=pointAt(u),n=0;
                for(uint t=rest[u].first;t<rest[u].end;t+=3) {
                    float3 b=pointAt(incident[t]),c=pointAt(incident[t+1]),d=pointAt(incident[t+2]);
                    n+=cross(b-d,(c-x)+(d-x));
                }
                n*=.5;
                volume+=dot(x-origin,n);
                for(uint k=0;k<3;k++) correction[3*u+k]=n[k];
            }
            volume/=3.;
        }
        for(uint j=0;j<block.count;j++) {
            uint t=block.first+4*j;
            float3 a=pointAt(incident[t])-origin;
            float3 b=pointAt(incident[t+1])-origin;
            float3 c=pointAt(incident[t+2])-origin;
            float3 n=cross(b-a,c-a)*(.5*incident[t+3]);
            volume+=dot(a,n);
            if(density!=0) {
                float da=length(n);
                moment+=da*(a+b+c);
                area+=da;
                if(density>0) {
                    // Derivative of mean shell acceleration w.r.t. the
                    // pressure gradient. Use the same corner quadrature
                    // as prediction, including zero mobility at pins.
                    float wa=weight[incident[t]]*rest[incident[t]].pressureWeight;
                    float wb=weight[incident[t+1]]*rest[incident[t+1]].pressureWeight;
                    float wc=weight[incident[t+2]]*rest[incident[t+2]].pressureWeight;
                    float w=wa+wb+wc;
                    float4 row=float4(w*(a+b+c)+wa*a+wb*b+wc*c,4.*w);
                    mx+=n.x*row;
                    my+=n.y*row;
                    mz+=n.z*row;
                }
            }
        }
        for(uint j=0;j<block.size && density>0;j++) {
            uint u=3*incident[block.points+j];
            speed+=float3(vel[u],vel[u+1],vel[u+2]);
        }
        partials[5*i]=float4(moment,area);
        partials[5*i+1]=float4(speed,volume);
        if(density>0) {
            partials[5*i+2]=mx;
            partials[5*i+3]=my;
            partials[5*i+4]=mz;
        }
    } else if(p.passId==15 || p.passId==16) for(uint i=begin;i<end;i++) {
        Chamber ch=chambers[i];
        float4 surface=0,motion=0,mx=0,my=0,mz=0;
        for(uint j=ch.first;j<ch.first+ch.count;j++) {
            surface+=partials[5*j];
            motion+=partials[5*j+1];
            if(ch.density>0) {
                mx+=partials[5*j+2];
                my+=partials[5*j+3];
                mz+=partials[5*j+4];
            }
        }
        Fabric mat=materials[owner[ch.root]];
        float volume=ch.orientation*motion.w/6.;
        // A negative signed volume means a failed sweep. Do not turn
        // an inversion into an unbounded density or publish the step.
        if(!(volume>0.) || !isfinite(volume)) {
#ifdef PHYSIKA_CPP
            visits[0]|=2u;
#else
            uint unused;
            InterlockedOr(visits[0],2u,unused);
#endif
            gas[3*i]=0;
            continue;
        }
        if(p.passId==16) continue;
        uint section=elements[2];
        if(section!=0) {
            uint id=elements[elements[section+2]+i];
            if(id>0) ch.target=channel(elements[section+1]+27*(id-1),1,p.frac);
        }
        float ratio=ch.target>1e-6?ch.target/volume:1.;
        float pressure=ch.scale*(mat.pressure+min(ratio-1.,abs(mat.pressure)+200.));
        if(ch.density==0) {
            gas[3*i]=float4(0,0,0,ch.orientation*pressure);
            continue;
        }
        float3 g=float3(mat.ax,mat.ay,mat.az);
        float3 center=surface.xyz/max(3.*surface.w,1e-20);
        float3 speed=motion.xyz/ch.size;
        float4 history=gas[3*i+1];
        // In a freely falling chamber gravity also accelerates the
        // contents. A stationary start must not kick the shell.
        float3 accel=g*ch.freeFraction;
        if(ch.density>0 && history.w>0) {
            float3 change=(speed-gas[3*i+2].xyz)/history.w;
            // Bound the feedback by the largest absolute row sum.
            // For equal free masses this is exactly fluid/shell mass.
            float3 ones=float3(1,1,1);
            float response=max(dot(abs(mx.xyz-center*mx.w),ones),
                           max(dot(abs(my.xyz-center*my.w),ones),
                               dot(abs(mz.xyz-center*mz.w),ones)));
            // Relax by the inverse of the shell plus entrained mass
            // in shell-mass units. Vanishing density needs no history.
            float gain=1./(1.+ch.density*ratio*response/(24.*ch.size));
            accel=lerp(history.xyz,change,gain);
        }
        float3 gradient=ch.density*(ch.density>0?ratio*(g-accel):g);
        pressure-=dot(gradient,center);
        gas[3*i]=ch.orientation*float4(gradient,pressure);
        gas[3*i+1]=float4(accel,dt);
        gas[3*i+2]=float4(speed,volume);
    }
}

void ballsPass(Params p,uint begin,uint end) {
    float dt=p.dt;
    if(p.passId==18) for(uint i=begin;i<end;i++) {
        uint u=order[p.leaves+i];
        float3 x=pointAt(u);
        float radius=neighborhoodRadius(u);
        tree[p.vertices+i]=boundsOf(x-radius,x+radius);
    } else if(p.passId==19 || p.passId==50) for(uint leaf=begin;leaf<end;leaf++) {
        // Adjacent lanes traverse neighbouring subtrees. The continuation
        // cursor belongs to the dispatch lane, the impulse to the point.
        uint i=order[p.leaves+leaf];
        if(weight[i]==0 || materials[owner[i]].ballCount==0) continue;
        // Rods have no chambers. Keep their density force in the partials
        // arena so selected corners survive across elastic substeps.
        uint lane=1+leaf-p.start, slot=compactRods()?i:24*p.leaves+i;
        uint node=p.roundIndex==0?1:visits[lane],work=0,u,targetNode;
        if(node==0) continue;
        // Count overlaps before dispatching pair impulses. Ball owners
        // have no chamber normals, so prediction scratch is free here.
        Fabric mat=materials[owner[i]];
        bool counting=p.passId==50;
        float degree=0;
        float3 force=0;
        if(counting) {
            if(p.roundIndex!=0) degree=correction[3*i];
        } else {
            degree=correction[3*i];
            if(p.roundIndex!=0) force=compactRods()?partials[slot].xyz:contact[slot].xyz;
        }
        float3 x=pointAt(i),v=float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
        uint first=offsets[p.vertices+i].x, last=offsets[p.vertices+i].y;
        Bounds box;
        float reach=neighborhoodRadius(i);
        uint guide=guideOf(i);
#ifdef PHYSIKA_CPP
        // Cache in leaf order, retaining the exact walk order even for
        // nonuniform guide lengths. A full line marks an incomplete list.
        uint list=1+3*p.vertices+16*leaf;
        uint size=0,index=0;
        if(p.slack<0) size=visits[list];
        bool reuse=p.slack<0 && size<16;
        float extent=reach+max(0.,p.slack);
        while(true) {
            if(reuse) {
                if(index==size) break;
                u=visits[list+1+index++];
            } else {
                if(!nextLeaf(node,work,p,p.vertices,p.leaves,x-extent,x+extent,u,box,targetNode)) break;
            }
#else
        while(nextLeaf(node,work,p,p.vertices,p.leaves,x-reach,x+reach,u,box,targetNode)) {
#endif
            if(u==i || owner[u]!=owner[i]) continue;
            float radius=reach+neighborhoodRadius(u);
            float3 d=x-pointAt(u);
#ifdef PHYSIKA_CPP
            if(p.slack>0 && size<16 && guideOf(u)!=guide) {
                float limit=radius+p.slack;
                if(dot(d,d)<=limit*limit) {
                    size++;
                    if(size<16) visits[list+size]=u;
                }
            }
#endif
            if(any(abs(d)>=radius)) continue;
            float l=length(d);
            if(l>=radius) continue;
            if(guide!=0) {
                if(guideOf(u)==guide) continue;
                // Pairwise excess of the compact quadratic density kernel
                // over its rest contribution. Resting locks see no pressure.
                // A cantilever of the support length has stiffness 3EI/h³.
                float q=1-l/radius;
                if(counting) { degree+=q*q; continue; }
                float neighbors=degree;
                if(weight[u]>0)
                    neighbors=max(neighbors,correction[3*u]);
                float3 separation=restAt(i)-restAt(u);
                float restLength=length(separation);
                if(mat.ballDamp>0) {
                    float3 relative=float3(vel[3*u],vel[3*u+1],vel[3*u+2])-v;
                    // Use the same maximum weighted degree on both sides.
                    // Even a lock surrounded by pins can shed at most its
                    // entire relative velocity during a single step.
                    float rate=mat.ballDamp/(1+dt*mat.ballDamp*neighbors);
                    force+=relative*(rate*q*q/(weight[i]+weight[u]));
                }
                if(mat.ballStiff==0 || restLength<=l) continue;
                float q0=max(0.,1-restLength/radius);
                float pressure=max(0.,q*q-q0*q0);
                // Density target is an aggregate, in weighted neighbours.
                // Only the fraction above target drives compression.
                pressure*=mat.ballStiff*max(0.,neighbors-mat.density)/max(1.,neighbors);
                float compliance=radius*radius*radius/(3*mat.bend);
                float k=1/(compliance+dt*dt*(weight[i]+weight[u]));
                // At coincidence the rest vector still gives opposite normals.
                float3 direction=l>0?d/l:separation/restLength;
                force+=k*pressure*radius*direction;
                continue;
            }
            if(l==0) continue;
            bool attached=false;
            for(uint j=first;j<last;j++) if(incident[j]==u) attached=true;
            if(attached) continue;
            if(counting) { degree+=1; continue; }
            // Partition each endpoint's inertia among its simultaneous
            // contacts. Averaging the resulting velocities cannot increase
            // kinetic energy. A pin contributes no inverse mass or drag rate.
            // Backward Euler in relative coordinates. Equal and opposite
            // impulses preserve momentum even for unequal endpoint masses.
            float3 dv=float3(vel[3*u],vel[3*u+1],vel[3*u+2])-v;
            float3 axis=d/l;
            float mobility=weight[i]*degree;
            if(weight[u]>0) mobility+=weight[u]*correction[3*u];
            float damping=mat.ballDamp*(weight[u]>0?2.:1.)/(weight[i]+weight[u]);
            float decay=1/(1+dt*damping*mobility);
            force+=dv*(damping*decay);
            // Solve y = free + a*(1-y/R)^2/y for the positive end
            // separation. Use the conjugate form near cancellation.
            float freeGap=l-dt*decay*dot(dv,axis);
            if(mat.ballStiff>0 && freeGap<radius) {
                // Scale lengths before squaring so large stiffness cannot
                // overflow the discriminant. With h=R/scale and t=sqrt(a)/scale,
                // solve h^2 y (y-free) = t^2 (R-y)^2.
                float q=dt*sqrt(decay*mobility)*sqrt(mat.ballStiff);
                float scale=max(radius,q);
                float h=radius/scale,t=q/scale;
                float c=t*t*radius, gap=radius-freeGap;
                float b=h*h*freeGap-2*c;
                float root=sqrt((h*freeGap)*(h*freeGap)+4*c*gap);
                float y=b<=0 ? 2*c*radius/(h*root-b) : (h*root+b)/(2*(h*h-t*t));
                // Solve the complementary quadratic directly because y can
                // round to R for stiff contacts while the impulse is finite.
                float strain=2*h*gap/(h*(radius+gap)+root);
                force+=axis*(decay*mat.ballStiff*strain*strain/y);
            }
        }
#ifdef PHYSIKA_CPP
        if(p.slack>0) visits[list]=size;
#endif
        if(counting) correction[3*i]=degree;
        else if(compactRods()) partials[slot]=float4(force,0);
        else contact[slot]=float4(force,0);
        suspendWalk(p,lane,node);
    }
}

float3 fieldAt(uint i) {
    return float3(loads[3*i],loads[3*i+1],loads[3*i+2]);
}

float3 fieldSpeed(uint i) {
    return float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
}
float faceMobility(uint i) {
    return weight[i]*float(offsets[i].y-offsets[i].x);
}

// Integral of N_i N_j on a linear triangle is A/6 on the diagonal,
// A/12 elsewhere. The cross product gives twice the current area.
void surfaceLoad(uint i,uint n,float step,out float3 load,out float3 magnetic,out float3 drag,out float twiceSum) {
    drag=0;
    load=0;
    magnetic=0;
    twiceSum=0;
    float3 f=fieldAt(i),m=fieldAt(n+i);
    for(uint j=offsets[i].x;j<offsets[i].y;j++) {
        uint t=3*incident[j];
        uint a=faces[t],b=faces[t+1],c=faces[t+2];
        float3 x=pointAt(a);
        float twiceArea=length(cross(pointAt(b)-x,pointAt(c)-x));
        load+=twiceArea*(f+fieldAt(a)+fieldAt(b)+fieldAt(c));
        // Average before applying area so even very large opposing
        // samples can cancel and like signs cannot overflow the sum.
        precise float3 mean=.25*m+.25*fieldAt(n+a)+.25*fieldAt(n+b)+.25*fieldAt(n+c);
        float nextArea=twiceSum+twiceArea;
        if(twiceArea>0)
            magnetic=magnetic*(twiceSum/nextArea)+mean*(twiceArea/nextArea);
        twiceSum=nextArea;

        // Drag is a product of two linear fields. Integrate N_i c v
        // exactly so the work is -integral(c |v|²), even at a cutoff.
        float ca=loads[6*n+a],cb=loads[6*n+b],cc=loads[6*n+c];
        if(ca+cb+cc>0) {
            float ci=loads[6*n+i];
            float3 va=fieldSpeed(a),vb=fieldSpeed(b),vc=fieldSpeed(c),vi=fieldSpeed(i);
            float3 moment=(ca+cb+cc+ci)*(va+vb+vc+vi)+ca*va+cb*vb+cc*vc+ci*vi;
            // Limit each face's row sum to its share of one relaxation
            // per step. Use the same factor at all corners for symmetry.
            float mobility=max(faceMobility(a),max(faceMobility(b),faceMobility(c)));
            float rate=step*twiceArea*mobility*max(ca,max(cb,cc))/6.;
            drag+=moment*(twiceArea/(120.*max(1.,rate)));
        }
    }
    load/=24.;
}

void predictPass(Params p,uint begin,uint end) {
    float dt=p.dt;
    if(p.passId==17) for(uint i=begin;i<end;i++) {
        float3 world=pointAt(i)+float3(p.ox,p.oy,p.oz);
        for(uint k=0;k<3;k++) correction[3*i+k]=world[k];
        // The fourth column holds contact state across elastic steps.
        correction[4*p.vertices+i]=materials[owner[i]].fieldVelocity;
    } else if(p.passId==0) for(uint i=begin;i<end;i++) {
        float3 x=pointAt(i),v=0,n=0;
        if(p.begin==0) {
            correction[3*p.vertices+i]=0;
            // Never predict a new prescribed segment from the last
            // one's speed. Reacquire moving surfaces on the first sweep.
            uint base=supportBase(p);
            uint key=uint(contact[base+p.vertices+i].w);
            if(key==1) contact[base+p.vertices+i]=0;
            if(key>=2) {
                uint t=3*(key-2);
                bool fixedFace=true, moved=any(contact[base+i].xyz!=0.);
                for(uint k=0;k<3;k++) {
                    uint u=faces[t+k];
                    if(weight[u]!=0) fixedFace=false;
                    for(uint j=3*u;j<3*u+3;j++) moved=moved || pinStart[j]!=pinEnd[j];
                }
                if(fixedFace && moved) {
                    // A squeeze can put both one-sided walls behind the
                    // cloth. Keep its search key, never its old velocity.
                    bool paired=contact[base+i].w<0;
                    contact[base+p.vertices+i]=float4(0,0,0,paired?float(key):0.);
                    if(paired) contact[base+i].xyz=0;
                }
            }
        }
        // Keep the start of the swept interval as well as the most
        // recent elastic step. They coincide for a single-rate solve.
        for(uint k=0;k<3;k++) {
            if(p.first!=0) old[3*i+k]=x[k];
            if(p.stride>1) old[3*(p.vertices+i)+k]=x[k];
            v[k]=vel[3*i+k];
        }
        if(weight[i]==0) continue;
        // An inherited plane can resist new compression, but the last
        // sweep's patch velocity cannot lift a free point. Its partner
        // may already have moved away. Reacquire that motion on contact.
        uint cached=supportBase(p);
        float4 plane=contact[cached+p.vertices+i];
        if(plane.w>0 && !prescribedSurface(plane.w)) {
            float4 held=contact[cached+i];
            float lifting=dot(held.xyz-v,plane.xyz);
            if(lifting>0) contact[cached+i]=float4(held.xyz-plane.xyz*lifting,held.w);
        }
        Fabric mat=materials[owner[i]];
        uint id=rest[i].chamber;
        float3 flow=float3(mat.wx,mat.wy,mat.wz);
        if(mat.entrainment!=0 || (id==0 && mat.pressure!=0) || any(flow!=0.)) {
            // Lump each triangle's pressure at its three corners. Project
            // before summing so incident faces at a crease cannot cancel.
            // The normal reaction has both lift and streamwise drag.
            float3 relative=flow-mat.entrainment*v;
            float q=.61*length(relative),rate=0.;
            float3 load=0.,area=0.;
            for(uint j=offsets[i].x;j<offsets[i].y;j++) {
                uint t=incident[j]*3;
                float3 a=pointAt(faces[t]);
                float3 face=cross(pointAt(faces[t+1])-a,pointAt(faces[t+2])-a);
                float twiceArea=length(face);
                if(id==0 && mat.pressure!=0 && rest[faces[t]].pressureWeight>0 &&
                   rest[faces[t+1]].pressureWeight>0 && rest[faces[t+2]].pressureWeight>0)
                    area+=face;
                load+=face*(dot(relative,face)/(twiceArea>1e-18?twiceArea:1e-18));
                rate+=twiceArea;
            }
            // Bound the explicit impulse by the normal relaxation time.
            // A flat patch cannot accelerate through the incident flow.
            float scale=weight[i]*dt/6.;
            v+=load*min(scale*q,1./max(rate*(mat.entrainment>1.?mat.entrainment:1.),1e-18));
            if(id==0) v+=area*(scale*mat.pressure*rest[i].pressureWeight);
        }
        float3 force=0;
        if(id!=0) {
            float4 load=gas[3*(id-1)];
            if(chambers[id-1].density==0) {
                n=float3(correction[3*i],correction[3*i+1],correction[3*i+2]);
            } else {
                float3 origin=pointAt(chambers[id-1].root);
                for(uint j=rest[i].first;j<rest[i].end;j++) {
                    uint t=incident[j];
                    float3 a=pointAt(incident[t]),b=pointAt(incident[t+1]),c=pointAt(incident[t+2]);
                    float3 face=cross(b-a,c-a)*(.5*incident[t+3]);
                    n+=face;
                    // Integrate the linear pressure field against this
                    // corner's barycentric shape function (weights 2:1:1).
                    force+=face*dot(load.xyz,(a-origin)+(b-origin)+(c-origin)+(x-origin))/24.;
                }
            }
            force=(force+load.w*(n/6.))*rest[i].pressureWeight;
        }
        uint first=offsets[p.vertices+i].x, last=offsets[p.vertices+i].y;
        // Each incident spring contributes transverse quadratic drag.
        // The sum of endpoint speeds is in m/s. The frame-time factors
        // cancel between squared velocity and acceleration.
        if(mat.aero!=0) for(uint j=first;j<first+rest[i].aeroCount;j++) {
            uint u=incident[j];
            float3 air=v+float3(vel[3*u],vel[3*u+1],vel[3*u+2]);
            float3 axis=pointAt(u)-x;
            axis/=max(length(axis),1e-20);
            float3 transverse=air-dot(air,axis)*axis;
            float speed=length(transverse);
            if(speed>1e-7*length(air))
                force-=mat.aero*dot(air,air)*(transverse/speed);
        }
        if(mat.ballCount!=0) force+=(compactRods()?partials[i].xyz:contact[24*p.leaves+i].xyz);
        float3 gravity=float3(mat.ax,mat.ay,mat.az);
        uint guide=guideOf(i);
        float diameter=2.*rest[i].radius;
        if(guide!=0) {
            uint h=elements[1]+2+11*(guide-1);
            float3 load=rodVector(h+8);
            if(any(load!=0.)) {
                uint a=elements[h];
                float3 tangent=pinAt(elements[a+1],p.frac)-pinAt(elements[a],p.frac);
                tangent/=max(length(tangent),1e-12);
                float3 director=transverse(lerp(rodVector(h+2),rodVector(h+5),p.frac),tangent);
                gravity-=director*load.x+cross(tangent,director)*load.y+tangent*load.z;
            }
        }
        if(p.fields!=0 && mat.traction>0) {
            // Interpolate B, then solve dv/dt = v cross B by implicit
            // midpoint. A local rotation cannot do work on the cloth.
            float3 load,magnetic,drag;
            float step=dt*mat.traction*mat.fieldVelocity,twiceSum;
            surfaceLoad(i,p.vertices,step,load,magnetic,drag,twiceSum);
            v-=step*weight[i]*drag;
            // h/s = B_mean * dt * area / (6 mass). Keep the area
            // factor homogeneous too, before squaring the coordinates.
            float k=(step/12.)*twiceSum*weight[i];
            float3 h=magnetic*min(k,1.);
            float scale=max(1.,max(abs(h.x),max(abs(h.y),abs(h.z))));
            float s=(1./max(k,1.))/scale;
            h/=scale;
            float3 turn=cross(v,h);
            v+=(s*turn+cross(turn,h))*(2./(s*s+dot(h,h)));
            force+=mat.traction*load;
        }
        v+=dt*(gravity+weight[i]*force);
        if(p.fields!=0 && mat.traction==0)
            v+=dt*weight[i]*fieldAt(i);
        if(guide==0) {
            v/=1+dt*(mat.drag+rest[i].airDrag*weight[i]);
        } else if(mat.drag>0) {
            // Crossflow about the local secant. Linearize Cd = 1.2 + 9/Re
            // at the predicted speed and integrate the normal slip implicitly.
            float3 axis=sectionAxis(i,p.vertices);
            float3 slip=flow-v;
            slip-=axis*dot(slip,axis);
            float speed=length(slip);
            float nu=1.5e-5;
            float cdSpeed=1.2*speed+9.*nu/diameter;
            float q=dt*mat.drag*rest[i].airDrag*weight[i]*cdSpeed;
            v+=slip*(q/(1.+q));
        }
        // Diffuse unresolved high-frequency bending motion across the one-ring.
        // Read a frozen velocity field. Uniform translation is unchanged.
        float3 sum=0;
        float h2=rest[i].h2;
        uint end=last;
        uint count=end-first;
        if(mat.diffusion>=0) for(uint j=first;j<end;j++) {
            uint u=incident[j];
            sum+=float3(vel[3*u],vel[3*u+1],vel[3*u+2]);
        }
        float3 initial=float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
        if(count>0 && mat.diffusion>=0) {
            // Resolve at most the same fraction of an edge as a moving
            // pin in one step. Damp only the unresolved relative mode.
            float3 relative=sum/count-initial;
            float travel=dt*length(relative);
            float d=mat.diffusion*dt;
            float bound=1-.15*sqrt(h2)/(travel>1e-20?travel:1e-20);
            d=d<.25?d:.25;
            float damping=d>bound?d:bound;
            v+=damping*relative;
        }
        for(uint k=0;k<3;k++) correction[3*i+k]=v[k];
    }
}

// Row i joins a free point to its closest material point on a free
// triangle. Heads, degree, triangle and three next pointers live after
// the element tables. The support weights stay fixed within the sweep.
uint rowAt(Params p,uint i) { return p.rowBase+3*i; }
uint3 participants(uint face) {
    uint j=3*face;
    return uint3(faces[j],faces[j+1],faces[j+2]);
}
void joinRow(uint graph,uint v,uint link) {
    uint prev;
#ifdef PHYSIKA_CPP
    prev=elements[graph+6*v];
    elements[graph+6*v]=link+1;
    elements[graph+6*v+1]++;
#else
    InterlockedExchange(elements[graph+6*v],link+1,prev);
    uint unused;
    InterlockedAdd(elements[graph+6*v+1],1u,unused);
#endif
    elements[graph+6*(link/3)+3+link%3]=prev;
}
void addRow(Params p,uint i,uint t,uint3 id,float3 normal,float3 w,float mu) {
    uint row=rowAt(p,i),graph=elements[3];
    contact[row]=float4(normal,mu);
    contact[row+1]=float4(w,1.);
    elements[graph+6*i+2]=t+1;
#ifdef PHYSIKA_CPP
    elements[graph+6*i+1]++;
#else
    uint unused;
    InterlockedAdd(elements[graph+6*i+1],1u,unused);
#endif
    for(uint k=0;k<3;k++) if(w[k]>0) joinRow(graph,id[k],3*i+k);
}
void recordRow(Params p,uint i) {
    if(weight[i]==0 || guideOf(i)!=0) return;
    uint selected;
    Corner c=directContact(i,selected);
    if(c.surface.w>=0 || c.plane.w<=0) return;
    uint t=uint(-1.-c.surface.w);
    uint3 id=participants(t);
    if(any(id==i) || min(weight[id.x],min(weight[id.y],weight[id.z]))<=0) return;
    SweepTri g=clothFace(t);
    float time=c.time;
    float3 x=lerp(previousAt(i),pointAt(i),time);
    float3 q=closest(x,lerp(g.a,g.x,time),lerp(g.b,g.y,time),lerp(g.c,g.z,time));
    float3 w=saturate(coordinates(g,float4(q,time)));
    w/=max(1e-20,w.x+w.y+w.z);
    // A vertex hit may have been reported from both directions. Count
    // one contact, including when only one side has a second neighbour.
    for(uint k=0;k<3;k++) if(w[k]==1. && id[k]<i) {
        uint key;
        Corner other=directContact(id[k],key);
        if(other.surface.w<0 && dot(other.plane.xyz,c.plane.xyz)<0) {
            uint face=uint(-1.-other.surface.w);
            uint3 left=participants(face);
            if(any(left==i) && min(weight[left.x],min(weight[left.y],weight[left.z]))>0) {
                SweepTri patch=clothFace(face);
                float u=other.time;
                float3 point=lerp(previousAt(id[k]),pointAt(id[k]),u);
                float3 near=closest(point,lerp(patch.a,patch.x,u),lerp(patch.b,patch.y,u),lerp(patch.c,patch.z,u));
                if(all(near==lerp(previousAt(i),pointAt(i),u))) {
                    elements[elements[3]+6*i+2]=0xffffffffu;
                    return;
                }
            }
        }
    }
    float mu=owner[i]==owner[id.x]?materials[owner[i]].selfFriction:materials[owner[id.x]].friction;
    addRow(p,i,t,id,c.plane.xyz,w,mu);
}
float3 pending(Params p,uint i) {
    float3 v;
    for(uint k=0;k<3;k++) v[k]=vel[3*i+k]+(p.passId==59?correction[3*i+k]/p.dt:0.);
    return v;
}
// Every row is a contraction in the mass metric. Each vertex sees
// a convex combination of row outcomes, with the same mixing weight
// at both ends of a row. This keeps the impulse reciprocal even when
// many contacts share a vertex.
void projectRow(Params p,uint i) {
    uint graph=elements[3],face=elements[graph+6*i+2];
    if(face==0 || face==0xffffffffu) return;
    uint row=rowAt(p,i);
    float4 plane=contact[row],basis=contact[row+1];
    if(basis.w==0) return;
    uint3 id=participants(face-1);
    float3 slip=pending(p,i);
    float mobility=weight[i];
    uint degree=elements[graph+6*i+1];
    for(uint j=0;j<3;j++) if(basis[j]>0) {
        slip-=basis[j]*pending(p,id[j]);
        mobility+=basis[j]*basis[j]*weight[id[j]];
        degree=max(degree,elements[graph+6*id[j]+1]);
    }
    float approach=max(0.,-dot(slip,plane.xyz));
    float3 change=plane.xyz*approach-meshFriction(plane.w,plane.xyz,approach,slip);
    contact[row+2]=float4(change/(mobility*degree),0.);
    if(approach==0) contact[row+1]=float4(basis.xyz,0.);
}
// List insertion is parallel. Accumulate in row order for replay.
float3 rowChange(Params p,uint i) {
    uint graph=elements[3]+6*i;
    float3 change=0;
    if(elements[graph+2]!=0 && elements[graph+2]!=0xffffffffu) change=contact[rowAt(p,i)+2].xyz;
    uint last=0;
    for(;;) {
        uint best=0;
        for(uint j=elements[graph];j!=0;) {
            if(j>last && (best==0 || j<best)) best=j;
            uint link=j-1;
            j=elements[elements[3]+6*(link/3)+3+link%3];
        }
        if(best==0) break;
        uint link=best-1,row=rowAt(p,link/3);
        change-=contact[row+1][link%3]*contact[row+2].xyz;
        last=best;
    }
    return weight[i]*change;
}

// A record holds the last search that reached the floor, distance in
// contacts, stale bit and local search clock. The clock advances even for
// unsupported points. All four words are restored with the support plane.
bool renews(uint2 offer,uint2 prior) {
    return offer.x!=0 && (offer.x>prior.x || (offer.x==prior.x && offer.y<=prior.y));
}

// A certificate excludes a pair on one fixed separating axis at both
// endpoints. Even if the two triangles move towards each other, keeping
// every corner within less than half the margin preserves that exclusion.
uint anchorIndex(Params p,uint i) {
    return 2+(1+p.batchSize)*p.leaves+3*i;
}
void snapshotSupport(Params p,uint i) {
    uint n=p.vertices,planes=supportBase(p)+n;
    float4 plane=contact[planes+i];
    float4 record=contact[planes+n+i];
    if(asuint(record.z)!=0 && plane.w>=2) {
        plane=0;
        contact[planes+i]=0;
    }
    // Neither the response nor another point renewing its support may
    // change what the three corners offered at the start of this search.
    contact[planes+2*n+i]=plane;
    contact[planes+3*n+i]=record;
}

void renewSupport(Params p,uint i) {
    uint n=p.vertices,planes=supportBase(p)+n;
    float4 plane=contact[planes+i];
    uint4 record=asuint(contact[planes+3*n+i]);
    record.w++;
    record.z=0;
    if(plane.w>0) {
        uint2 best=uint2(record.w,0); // A collider, including a moving one.
        if(plane.w>=2) {
            uint face=3*uint(plane.w-2);
            best=0;
            for(uint k=0;k<3;k++) {
                uint j=faces[face+k];
                if(weight[j]==0) {
                    best=uint2(record.w,0);
                    break;
                }
                float4 held=contact[planes+2*n+j];
                if(held.w>=1 && dot(held.xyz,plane.xyz)>0) {
                    uint2 offer=asuint(contact[planes+3*n+j].xy);
                    offer.y++;
                    if(renews(offer,best)) best=offer;
                }
            }
        }
        // Forgetting the record on loss of support lets a closed loop
        // accept its own older, longer path back to the floor.
        if(renews(best,record.xy)) record.xy=best;
        else record.z=1;
    }
    contact[planes+n+i]=asfloat(record);
}

void updatePass(Params p,uint begin,uint end) {
    float dt=p.dt;
    if(p.passId==60) for(uint i=begin;i<end;i++) {
        snapshotSupport(p,i);
#ifndef PHYSIKA_CPP
        if(p.batchSize!=0 && visits[1]!=0) {
            uint v=anchorIndex(p,i);
            for(uint k=0;k<3;k++) visits[v+k]=asuint(pos[3*i+k]);
        }
#endif
    } else if(p.passId==61) for(uint i=begin;i<end;i++) {
        renewSupport(p,i);
#ifndef PHYSIKA_CPP
        if(p.batchSize!=0 && i==0) visits[1]=0;
#endif
    } else if(p.passId==57) for(uint i=begin;i<end;i++) {
        uint g=elements[3]+6*i;
        elements[g]=0; elements[g+1]=0; elements[g+2]=0;
    } else if(p.passId==58) for(uint i=begin;i<end;i++) {
        recordRow(p,i);
    } else if(p.passId==59) for(uint i=begin;i<end;i++) {
        projectRow(p,i);
    } else if(p.passId==62) for(uint i=begin;i<end;i++) {
        // The first graph has already delivered its impulses. Resolve
        // remaining closing velocity against the fold that limited the
        // displacement, with the same reciprocal, mass-weighted projection.
        if(weight[i]==0 || !foldPoint(i)) continue;
        uint key=asuint(correction[3*i]);
        if(key==0) continue;
        uint q=key-1;
        uint t=asuint(contact[q+1].w);
        uint3 id=participants(t);
        SweepTri g=clothFace(t);
        float3 foot=closest(pointAt(i),g.x,g.y,g.z);
        float3 w=saturate(coordinates(g,float4(foot,1.)));
        w/=max(1e-20,w.x+w.y+w.z);
        addRow(p,i,t,id,contact[q].xyz,w,0.);
    } else if(p.passId==63) for(uint i=begin;i<end;i++) {
        projectRow(p,i);
    } else if(p.passId==64) for(uint i=begin;i<end;i++) {
        float3 dv=rowChange(p,i);
        for(uint k=0;k<3;k++) vel[3*i+k]+=dv[k];
    } else if(p.passId==24) for(uint i=begin;i<end;i++) {
        Edge e=edges[i];
        if(e.a==0xffffffffu || e.c!=0xffffffffu || !(e.limit>0)) continue;
        if(weight[e.a]+weight[e.b]==0 || materials[owner[e.a]].unresolvedSteps==0) continue;
        float target=targetLength(e,p);
        // Bound both signs by the material's lock-up energy. Test the
        // final length, as other projections can undo this row's solve.
        if(abs(length(pointAt(e.a)-pointAt(e.b))-target)<=target*e.limit) continue;
#ifdef PHYSIKA_CPP
        visits[0]|=16u;
#else
        uint unused;
        InterlockedOr(visits[0],16u,unused);
#endif
    } else if(p.passId==1) for(uint i=begin;i<end;i++) {
        // Implicit spring to the interpolated goal. Hard pins have zero mobility.
        float ratio=rest[i].goal*weight[i]*dt*dt;
        for(uint k=3*i;k<3*i+3;k++) {
            // Preserve the authored endpoint even after a long translation.
            float target=p.frac==1?pinEnd[k]:lerp(pinStart[k],pinEnd[k],p.frac);
            // Keep the integrated velocity. Only constraint displacement
            // from the rounded predictor should change it. Differencing
            // successive positions quantizes acceleration in units of ULP/dt².
            if(weight[i]>0) {
                vel[k]=correction[k];
                float predicted=pos[k]+dt*vel[k];
                float damping=rest[i].goalDamping*weight[i]*dt;
                float relative=(pinEnd[k]-pinStart[k])*(p.frac-p.begin)-dt*vel[k];
                correction[k]=damping==0 ? (target-predicted)*(ratio/(1+ratio))
                    : ((target-predicted)*ratio+damping*relative)/(1+ratio+damping);
                pos[k]=predicted+correction[k];
            } else {
                correction[k]=0;
                pos[k]=target;
            }
        }
        // Apply the previous normal reaction to the free predictor.
        // Otherwise two resting layers accelerate together, so the
        // upper one sees no closure until the lower one is resolved.
        if(weight[i]>0 && p.first!=0) {
            uint base=supportBase(p);
            float4 support=contact[base+p.vertices+i];
            if(support.w>0) {
                float3 relative=pointAt(i)-previousAt(i)-dt*contact[base+i].xyz;
                float depth=max(0.,-dot(relative,support.xyz));
                float3 drag=meshFriction(max(0.,contact[base+i].w),support.xyz,depth,relative);
                shift(i,pointAt(i),support.xyz*depth-drag);
            }
        }
        // Unilateral distance to the closest pin along the surface.
        // Read its authored segment, independent of dispatch order.
        if(weight[i]>0 && rest[i].anchor>=0) {
            float3 anchor=pinAt(uint(rest[i].anchor),p.frac);
            float3 d=pointAt(i)-anchor;
            float l=length(d),span=rest[i].span;
            if(l>span) {
                // Multiple attachments overlap on long paths. Distribute the
                // stiffness of each shared segment over its incident load.
                float alpha=rest[i].compliance*max(1.,span/sqrt(rest[i].h2))/(dt*dt);
                // The cached reaction has already moved the predictor.
                // Tension cannot pull it back through its support.
                float4 wall=contact[supportBase(p)+p.vertices+i];
                if(wall.w>0) d-=wall.xyz*max(0.,dot(wall.xyz,d));
                shift(i,pointAt(i),-d*((l-span)/l)*(weight[i]/(weight[i]+alpha)));
            }
        }
    } else if(p.passId==13) for(uint i=begin;i<end;i++) {
        if(weight[i]>0 && rest[i].farPin>=0) {
            float3 anchor=pinAt(uint(rest[i].farPin),p.frac);
            // The path runs from the near pin through the stitch
            // to the far pin. Bound the axial coordinate from both
            // ends. When taut, share the required strain uniformly.
            float3 near=pinAt(uint(rest[i].anchor),p.frac);
            float3 dir=anchor-near;
            float d=length(dir);
            if(d<=0) continue;
            dir/=d;
            float closure=rest[i].closure,gap=0.;
            float left=rest[i].span,right=max(0.,rest[i].farSpan);
            float duration=sqrt(6.*closure/9.81);
            if(p.elapsed<duration) gap+=closure*(1.-smoothstep(0.,duration,p.elapsed));
            float scale=max(1.,(d-gap)/(left+right));
            float3 diff=pointAt(i)-near;
            float l=length(diff);
            if(l>scale*left) shift(i,pointAt(i),diff*(scale*left/l-1));
            float along=dot(pointAt(i)-near,dir);
            float target=clamp(along,d-gap-scale*right,scale*left);
            shift(i,pointAt(i),dir*(target-along));
        }
#ifdef PHYSIKA_CPP
    } else if(p.passId==2) {
        projectEdges(p,begin,end);
#endif
    } else if(p.passId==12) for(uint i=begin;i<end;i++) {
        if(weight[i]==0) continue;
        uint j=p.stride>1?i+p.vertices:i;
        // Elastic steps between searches should not repeatedly fall
        // through a supporting plane and then correct the accumulated
        // compression in one step. Retain it only while closing.
        if(elements[3]!=0) shift(i,pointAt(i),dt*rowChange(p,i));
        uint sweep=uint(correction[3*p.vertices+i]);
        if(sweep>0 && contact[supportBase(p)+p.vertices+i].w>0) {
            float3 n=contact[supportBase(p)+p.vertices+i].xyz;
            float3 start=float3(old[3*j],old[3*j+1],old[3*j+2]);
            float4 surface=contact[supportBase(p)+i];
            float3 slip=pointAt(i)-start-surface.xyz*dt;
            float depth=-dot(n,slip);
            if(depth>0)
                shift(i,pointAt(i),n*depth-meshFriction(surface.w,n,depth,slip));
            else if(depth<0) {
                // Release the gradient constraint together with the plane.
                correction[3*p.vertices+i]=0;
                contact[supportBase(p)+p.vertices+i]=0;
            }
        }
        for(uint k=3*i;k<3*i+3;k++) vel[k]+=correction[k]/dt;
    } else if(p.passId==3) for(uint j=end;j>begin;) {
        refitNode(--j);
    } else if(p.passId==4) for(uint i=begin;i<end;i++) {
        SweepTri f=clothFace(order[i]);
        tree[p.leaves+i]=boundsOf(low(f),high(f));
        if(p.crossingBase!=0) {
            uint row=p.crossingBase+order[i];
            for(uint k=elements[row];k<elements[row+1];k++) {
                uint bit=acquiredAt(p,k);
                if(elements[bit]!=1) {
                    SweepTri other=clothFace(elements[k]);
                    if(hasSide(f,other)) elements[bit]=1;
                    else {
                        // Only a resolved opening is sticky. A predicted
                        // opening belongs to this sweep alone.
                        float t=firstOpening(f,other);
                        elements[bit]=t<1 ? asuint(t) : 0;
                    }
                }
            }
        }
#ifndef PHYSIKA_CPP
        // Pass 4 precedes the snapshot. The first sweep of each attempt
        // starts invalid, including after a rejected frame or a restart.
        if(p.batchSize!=0) {
            for(uint j=0;j<3;j++) {
                uint u=faces[3*order[i]+j],v=anchorIndex(p,u);
                float3 x=asfloat(uint3(visits[v],visits[v+1],visits[v+2]));
                if(length(pointAt(u)-x)>.49*p.slack || length(previousAt(u)-x)>.49*p.slack) {
                    uint unused;
                    InterlockedOr(visits[1],1u,unused);
                    break;
                }
            }
        }
#endif
    } else if(p.passId==9) for(uint i=begin;i<end;i++) {
        WallFace w=boundary[i];
        Pose a=poses[2*w.body],b=poses[2*w.body+1];
        float3 x=float3(w.ax,w.ay,w.az),y=float3(w.bx,w.by,w.bz),z=float3(w.cx,w.cy,w.cz);
        SweepTri s={transform(a,b,p.begin,x),transform(a,b,p.begin,y),transform(a,b,p.begin,z),
                    transform(a,b,p.frac,x),transform(a,b,p.frac,y),transform(a,b,p.frac,z)};
        sweptWalls[i]=s;
    }
}

// The other corners can already be responding. Search the immutable
// sweep start for a second layer towards the opposing jaw.
bool interveningLayer(Params p,uint i,float3 axis,float spacing) {
    float3 center=previousAt(i);
    uint cursor=1,effort=0;
    uint t,target; Bounds box;
    while(nextLeaf(cursor,effort,p,p.leaves,0,center-spacing,center+spacing,t,box,target)) {
        uint r=faces[3*t],s=faces[3*t+1],u=faces[3*t+2];
        if(owner[r]!=owner[i] || i==r || i==s || i==u) continue;
        float3 a=previousAt(r),b=previousAt(s),c=previousAt(u);
        float3 normal=cross(b-a,c-a);
        float3 q=closest(center,a,b,c)-center;
        if(abs(dot(normal,q))<=length(normal)*contactTolerance) continue;
        if(dot(q,axis)>length(cross(q,axis)) && length(q)<=spacing+contactTolerance) {
            return true;
        }
    }
    return false;
}
// A retained orientation follows the same triangle or a similarly oriented
// neighbour across a shared mesh edge, never a disconnected panel.
bool sameJaw(uint held,uint t) {
    if(held==t) return true;
    uint3 ids=uint3(faces[3*t],faces[3*t+1],faces[3*t+2]);
    if(owner[ids.x]!=owner[faces[3*held]]) return false;
    float3 origin=previousAt(ids.x);
    float3 normal=cross(previousAt(ids.y)-origin,previousAt(ids.z)-origin);
    if(dot(normal,normal)==0) return false;
    uint shared=0;
    for(uint k=0;k<3;k++) {
        uint v=faces[3*held+k];
        if(any(ids==v)) shared++;
    }
    if(shared<2) return false;
    SweepTri prior=clothFace(held);
    return dot(normal,cross(prior.b-prior.a,prior.c-prior.a))>0;
}
// A second wall at exactly its clearance has no positive contact depth.
// Measure the two finite surfaces at the free endpoint before applying
// either reaction. Only prescribed vertices are immutable in this pass.
bool pinch(Params p,uint i,float key,float4 plane,uint selected,float priorKey,inout uint opposite,out uint jaw,out float3 dx,out float3 axis,out float3 motion,out bool layered) {
    jaw=uint(key-2.);
    layered=false;
    dx=axis=motion=0;
    uint sheet=owner[faces[3*uint(key-2.)]];
    if(sheet==owner[i]) return false;
    float shell=materials[owner[i]].shell;
    float spacing=materials[owner[i]].selfGap;
    float radius=2*(shell+p.shell)+spacing;
    float3 x=pointAt(i);
    // An interior hit can extend a reaction to a corner beyond the
    // search box. Include its generating face even at that distance.
    uint ta=uint(key-2.),tb=0,node=1,work=0,t,target;
    SweepTri hit=clothFace(ta);
    float3 delta=x-closest(x,hit.x,hit.y,hit.z);
    float4 nearA=float4(delta,length(delta)),nearB=float4(0,0,0,radius);
    float bestRoom=radius;
    // An interior contact extends its plane to all three corners.
    // At a bevel, only the interior can be caught between the walls.
    float ga=shell+materials[sheet].shell;
    bool extended=selected!=0;
    // Other corners can already be responding. Test the incoming
    // triangle against the moving jaws using immutable positions.
    uint face=3*(selected/12);
    float3 a0=previousAt(faces[face]),b0=previousAt(faces[face+1]),c0=previousAt(faces[face+2]);
    SweepTri f={a0,b0,c0,a0,b0,c0};
    bool blocked=false;
    float3 lo=extended?min(f.x,min(f.y,f.z)):x;
    float3 hi=extended?max(f.x,max(f.y,f.z)):x;
    Bounds box;
    p.nodeLimit=2*p.leaves;
    // The nearest face of the keyed wall can differ from the one
    // which generated the contact. Finish choosing it before comparing
    // normals. A closer, perpendicular wall must not hide the other jaw.
    uint nextWall=p.sheets;
    while(nextLeaf(node,work,p,p.leaves,0,lo-radius,hi+radius,t,box,target)) {
        uint a=faces[3*t],b=faces[3*t+1],c=faces[3*t+2];
        if(owner[a]==owner[i] || weight[a]+weight[b]+weight[c]!=0) continue;
        if(owner[a]!=sheet) { nextWall=min(nextWall,owner[a]); continue; }
        float3 r=x-closest(x,pointAt(a),pointAt(b),pointAt(c));
        float d=length(r);
        if(d<nearA.w || (d==nearA.w && t<ta)) { nearA=float4(r,d); ta=t; }
    }
    if(nextWall==p.sheets) return false;
    SweepTri a=clothFace(ta);
    float3 na=cross(a.y-a.x,a.z-a.x),nb=0;
    // On two-sided meshes the swept start determines the side until
    // the gap closes. Carry that orientation through zero and overlap.
    bool paired=priorKey!=0;
    float3 prior=0;
    if(paired) {
        uint old=uint(abs(priorKey)-2.);
        SweepTri oldFace=clothFace(old);
        prior=cross(oldFace.b-oldFace.a,oldFace.c-oldFace.a);
        uint first=owner[faces[3*old]];
        if((priorKey<0)!=(first!=sheet)) prior=-prior;
        if(first!=sheet) {
            paired=sameJaw(opposite,ta);
            opposite=old;
        } else paired=sameJaw(old,ta);
    }
    float3 initial=cross(a.b-a.a,a.c-a.a);
    if(materials[sheet].backfaceCull==0 && dot(initial,paired?prior:previousAt(i)-a.a)<0) na=-na;
    if(dot(na,na)==0) return false;
    na=normalize(na);
    float da=dot(nearA.xyz,na)<0?-nearA.w:nearA.w;
    // An interior hit belongs to its generating face. A closer
    // facet at the free corner may face a different direction.
    float3 generator=cross(hit.y-hit.x,hit.z-hit.x);
    if(materials[sheet].backfaceCull==0 && dot(generator,plane.xyz)<0) generator=-generator;
    // Choose the nearest eligible feature of each wall before comparing
    // signed clearance across walls. Behind a curved surface a more
    // distant triangle can have a more negative signed distance.
    while(nextWall<p.sheets) {
        uint wall=nextWall,faceB=0;
        nextWall=p.sheets;
        float4 nearest=float4(0,0,0,radius);
        float3 normalB=0;
        float room=radius;
        bool stack=false;
        node=1;
        work=0;
        while(nextLeaf(node,work,p,p.leaves,0,lo-radius,hi+radius,t,box,target)) {
            uint u=faces[3*t],v=faces[3*t+1],w=faces[3*t+2];
            if(owner[u]==owner[i] || owner[u]==sheet || weight[u]+weight[v]+weight[w]!=0) continue;
            if(owner[u]!=wall) {
                if(owner[u]>wall) nextWall=min(nextWall,owner[u]);
                continue;
            }
            float3 y=pointAt(u),z=pointAt(v),h=pointAt(w);
            float3 n=cross(z-y,h-y);
            // Retain orientation through overlap only for the actual pair.
            // Other two-sided faces still take their side from the sweep start.
            float3 origin=previousAt(u);
            float3 incoming=cross(previousAt(v)-origin,previousAt(w)-origin);
            bool retained=paired && sameJaw(opposite,t);
            if(materials[owner[u]].backfaceCull==0) {
                float3 side=retained ? -prior : previousAt(i)-origin;
                if(dot(incoming,side)<0) n=-n;
            }
            float gb=shell+materials[owner[u]].shell;
            // An opposing face can block the interior even when this
            // corner lies beyond its footprint or the search radius.
            // An interior hit may oppose this wall even when the
            // facet nearest the free corner faces away at a bevel.
            bool oneSided=materials[wall].backfaceCull!=0;
            bool blocks=false;
            if(extended) {
                float3 q;
                SweepTri opposing=clothFace(t);
                float3 gap=separation(f,opposing,1,q);
                // A sloping triangle may touch both walls where both
                // margins fit. Only relax a genuinely narrow opening.
                // At zero distance the incoming side disambiguates
                // which of two coplanar contacts opposes the hit.
                float3 side=gap;
                if(all(gap==0)) side=separation(f,opposing,0,q);
                if(length(gap)<=gb+plane.w+contactTolerance && dot(side,plane.xyz)<0 &&
                   (dot(generator,n)<0 || !oneSided || !behindFace(f,opposing,incoming)) &&
                   length(separation(hit,opposing,1,q))<=ga+gb+contactTolerance) blocks=true;
                blocked=blocked || blocks;
            }
            // Seeing the triangle interior does not make a rear corner
            // eligible for a direct response from a one-sided wall.
            if(dot(na,n)>=0 || (!retained && oneSided && dot(previousAt(i)-origin,incoming)<0)) continue;
            float3 r=x-closest(x,y,z,h);
            float d=length(r);
            if(d>nearest.w || (d==nearest.w && t>=faceB)) continue;
            n=normalize(n);
            if(length(cross(r,n))>=gb) continue;
            // A nearer face with enough clearance for this corner and
            // its incident plane cannot displace a constraining jaw.
            float db=dot(r,n)<0?-d:d;
            bool ordinary=blocks || da+db<=ga+gb || (plane.w>0 && db<gb-plane.w*dot(plane.xyz,n));
            if(!ordinary && da+db>=ga+gb+spacing) continue;
            float3 direction=normalize(na-n);
            float opening=dot(nearA.xyz-r,direction);
            bool stacked=opening>ga+gb && opening<ga+gb+spacing && interveningLayer(p,i,direction,spacing);
            if(!ordinary && !stacked) continue;
            nearest=float4(r,d);
            normalB=n;
            faceB=t;
            stack=stacked;
            room=db-gb;
            if(stacked) room-=spacing-2.*(ga+gb+spacing-opening)/3.;
        }
        if(room>bestRoom || (room==bestRoom && faceB>=tb)) continue;
        bestRoom=room;
        layered=stack;
        nearB=nearest;
        nb=normalB;
        tb=faceB;
    }
    // The free corner has neither a correction nor a support.
    if(blocked && nearA.w>=ga && (nearB.w>=radius ||
       length(cross(delta,plane.xyz))>contactTolerance)) return true;
    if(nearB.w>=radius || (nearA.w>=radius && (selected==0 || plane.w<=0))) return false;
    SweepTri b=clothFace(tb);
    jaw=ta;
    opposite=tb;
    float gb=shell+materials[owner[faces[3*tb]]].shell;
    axis=normalize(na-nb);
    float span=dot(nearA.xyz-nearB.xyz,axis);
    float db=dot(nearB.xyz,nb)<0?-nearB.w:nearB.w;
    if(length(cross(nearA.xyz,na))>=ga) return false;

    if(layered) {
        float shortfall=(ga+gb+spacing-span)/3.;
        ga-=shortfall;
        gb+=spacing-2.*shortfall;
    }
    // Split the missing clearance equally, stopping each margin at zero.
    float offset=span<=0 ? 0 : clamp(ga-gb,-span,span);
    float lower=ga-da, upper=db-gb;
    dx=axis*(lower>upper?.5*(offset+db-da):clamp(0.,lower,upper));
    float va=dot(axis,surfaceTravel(a,float4(x-nearA.xyz,1)))/(p.dt*p.stride);
    float vb=dot(axis,surfaceTravel(b,float4(x-nearB.xyz,1)))/(p.dt*p.stride);
    float3 v=float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
    // Geometric recovery supplies no impulse. Keep normal speed
    // between the two wall speeds without adding tangential velocity.
    motion=axis*clamp(dot(v,axis),min(va,vb),max(va,vb));
    // The first layer follows the first wall plus one third of the
    // change in opening while the three margins share compression.
    if(layered) motion=axis*(va+(vb-va)/3.);
    return true;
}

// Each mobile corner may use at most half the remaining gap.
// This includes corrections prescribed by the walls of a press.
float3 boundFold(Params p,uint i,float3 dx,out uint blocker) {
    blocker=0;
    float scale=1.;
    for(uint j=offsets[i].x;j<offsets[i].y;j++) {
        uint link=12*p.leaves+cornerIndex(incident[j],i);
        for(uint side=0;side<4;side+=2) {
            float4 h=contact[link+side];
            float closure=-dot(dx,h.xyz);
            if(h.w<0 && closure>0) {
                float allowed=max(0.,-h.w-contactTolerance)*.5/closure;
                if(allowed<scale) {
                    scale=allowed;
                    blocker=link+side+1;
                }
            }
        }
    }
    return dx*scale;
}

void responsePass(Params p,uint begin,uint end,bool canPinch=true) {
    float dt=p.dt;
    if(p.passId==5) for(uint i=begin;i<end;i++) {
        uint base=supportBase(p);
        float4 held=contact[base+p.vertices+i];
        float3 reference=contact[base+i].xyz;
        float prior=0;
        uint opposite=0;
        if(held.w>=2 && contact[base+i].w<0) {
            uint pair=asuint(contact[base+i].w)-asuint(-1.);
            prior=(pair&1)==0?held.w:-held.w;
            opposite=pair>>1;
        }
        contact[base+p.vertices+i]=0;
        contact[base+i]=0;
        if(weight[i]==0) continue;
        uint selected;
        Corner c=directContact(i,selected);
        // The direct manifold owns its prescribed reactions. Only a
        // mobile or free vertex needs an inherited primary. For anchored
        // vertices apply the remaining inherited deficits after drag.
        if(!compactRods() && c.surface.w<=0) for(uint j=offsets[i].x;j<offsets[i].y;j++) {
            uint link=12*p.leaves+cornerIndex(incident[j],i);
            for(uint side=0;side<4;side+=2) {
                float4 h=contact[link+side];
                if(h.w<=0) continue;
                gather(c,i,h,contact[link+side+1],0,0);
                selected=0;
            }
        }
        // Anchored contacts carry their resolved normal and speed in
        // per-vertex support storage, including inherited planes.
        correction[3*p.vertices+i]=c.surface.w>0 ? 1. : float((selected+3)/4);
        for(uint k=3*i;k<3*i+3;k++) vel[k]+=correction[k]/dt;
        bool mobile=elements[3]!=0 && elements[elements[3]+6*i+2]!=0 && c.surface.w<0;
        if(elements[3]!=0) {
            float3 delta=rowChange(p,i);
            for(uint k=0;k<3;k++) vel[3*i+k]+=delta[k];
        }
        if(mobile) correction[3*p.vertices+i]=0;
        // After contactDrag the elastic increment is dead. Reuse its
        // first word for a blocking contact index, with zero meaning none.
        bool limitFold=foldPoint(i);
        uint blocker;
        float key=c.surface.w>=2 && prescribedSurface(c.surface.w)?c.surface.w:held.w;
        float3 shiftBy,axis,motion;
        bool layered;
        uint jaw;
        if(canPinch && key>=2 && c.surface.w!=1 && prescribedSurface(key) && !compactRods() &&
           pinch(p,i,key,c.plane,c.surface.w==key?selected:0,prior,opposite,jaw,shiftBy,axis,motion,layered)) {
            float3 v=float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
            float approach=dot(motion-v,axis);
            if(approach>0 && layered) {
                SweepTri patch=clothFace(jaw);
                float3 x=pointAt(i);
                float3 w=surfaceTravel(patch,float4(closest(x,patch.x,patch.y,patch.z),1.))/(dt*p.stride);
                float3 resistance=meshFriction(materials[owner[faces[3*jaw]]].friction,axis,approach,v-w);
                v-=resistance;
                shiftBy-=dt*p.stride*resistance;
            }
            v+=axis*approach;
            if(limitFold) correction[3*i]=0;
            correction[3*p.vertices+i]=0;
            if(all(axis==0)) continue;
            // A prescribed pair owns the normal speed. Limit position
            // without adding a free-mobility row after that clamp.
            if(limitFold) shiftBy=boundFold(p,i,shiftBy,blocker);
            // A paired support has no drag. Its unused friction slot
            // records the opposing face and the side of the keyed face.
            // Pack into negative normal floats so no face-index bit
            // is lost when adding the orientation bit.
            // Keep the selected wall, even when a distant triangle generated the hit.
            SweepTri face=clothFace(jaw);
            float side=dot(axis,cross(face.y-face.x,face.z-face.x));
            contact[base+i]=float4(motion,asfloat(asuint(-1.)+2*opposite+(side>=0?0u:1u)));
            contact[base+p.vertices+i]=float4(axis,2.+float(jaw));
            for(uint k=0;k<3;k++) {
                pos[3*i+k]+=shiftBy[k];
                vel[3*i+k]=v[k];
            }
            continue;
        }
        if(c.plane.w<=0) {
            if(limitFold) correction[3*i]=0;
            continue;
        }
        bool resolvedHit;
        float friction;
        float3 drag=contactDrag(c,i,p,friction,resolvedHit);
        if(limitFold) correction[3*i]=0;
        contact[base+i]=float4(c.surface.xyz,friction);
        if(c.surface.w>0) contact[base+p.vertices+i]=float4(c.plane.xyz,c.surface.w);
        float3 dx=c.plane.xyz*c.plane.w;
        // A prescribed hit changes speed instantly even for a partial
        // sweep. A split strain repair changes position without impulse.
        // Both friction calculations must respect the same support.
        float3 velocityDrag=drag;
        if(resolvedHit || splitRecovery(p)) {
            float3 slip=float3(vel[3*i],vel[3*i+1],vel[3*i+2])-c.surface.xyz;
            velocityDrag=dt*p.stride*meshFriction(friction,c.plane.xyz,max(0.,-dot(slip,c.plane.xyz)),slip);
        }
        bool backed=held.w>0 && c.surface.w<0;
        if(backed) {
            // The predictor may already have matched the support exactly.
            // A mobile neighbour may close the opening but cannot push us
            // through it. Friction must also stay tangent to the hit plane.
            float3 travel=pointAt(i)-previousAt(i)-dt*p.stride*reference;
            float opening=max(0.,dot(travel,held.xyz));
            float remaining=opening+dot(dx,held.xyz);
            dx+=held.xyz*max(0.,-remaining);
            drag=supportedDrag(drag,held.xyz,c.plane.xyz,max(0.,remaining));
            velocityDrag=supportedDrag(velocityDrag,held.xyz,c.plane.xyz,max(0.,remaining));
        }
        // Swept slip bounds the contact load, but elastic projection can
        // reverse the instantaneous slip before the impulse is applied.
        // Stop at the kinetic minimum along the admissible drag direction.
        uint strand=guideOf(i);
        if(strand!=0 && c.surface.w<0) {
            // Use the common clamp frame only if both guides share
            // its motion. Otherwise limit in the contact frame.
            uint partner=guideOf(faces[3*uint(-1.-c.surface.w)]);
            float3 frame=c.surface.xyz;
            if(partner!=0) {
                uint h=elements[1]+2;
                uint root=elements[elements[h+11*(strand-1)]];
                uint otherRoot=elements[elements[h+11*(partner-1)]];
                if(weight[root]==0 && weight[otherRoot]==0) {
                    // Compare whole-frame travel with an endpoint rounding
                    // bound. Subtracting interpolated pins amplifies ULPs
                    // at high substep counts. Pinned velocities are fixed.
                    float3 a=pinAt(root,0.),b=pinAt(root,1.);
                    float3 c0=pinAt(otherRoot,0.),d=pinAt(otherRoot,1.);
                    float3 error=1.1920929e-7*(abs(a)+abs(b)+abs(c0)+abs(d));
                    if(all(abs((b-a)-(d-c0))<=error))
                        for(uint k=0;k<3;k++)
                            frame[k]=.5*(vel[3*root+k]+vel[3*otherRoot+k]);
                }
            }
            float3 incoming=float3(vel[3*i],vel[3*i+1],vel[3*i+2])-frame;
            drag*=saturate(dt*p.stride*dot(incoming,drag)/max(dot(drag,drag),1e-30));
            velocityDrag*=saturate(dt*p.stride*dot(incoming,velocityDrag)/max(dot(velocityDrag,velocityDrag),1e-30));
        }
        dx-=drag;
        float4 other=selected==0?float4(0):contact[selected+1];
        float4 extra=0;
        float extraSpeed=0;
        // Serve the direct constraints before testing the remaining
        // deficits. A transmitted reaction cannot replace a direct
        // correction or introduce closure on an already served plane.
        if(c.surface.w>0) {
            dx=serveDirect(dx,other,c.second);
            if(!compactRods()) for(uint j=offsets[i].x;j<offsets[i].y;j++) {
                uint link=12*p.leaves+cornerIndex(incident[j],i);
                for(uint side=0;side<4;side+=2) {
                    float4 h=contact[link+side];
                    float residual=deficit(h,dx,c,other);
                    if(residual<=0) continue;
                    float speed=dot(contact[link+side+1].xyz,h.xyz);
                    if(residual>extra.w || (residual==extra.w && preferNormal(h.xyz,speed,extra.xyz,extraSpeed))) {
                        extra=float4(h.xyz,residual);
                        extraSpeed=speed;
                    }
                }
            }
            if(extra.w>0) {
                dx+=extra.xyz*extra.w;
                dx+=other.xyz*max(0.,other.w-dot(dx,other.xyz));
            }
        }
        float3 impulse=-velocityDrag/p.stride;
        if(!backed && c.surface.w<0 && c.second.w>0 && dot(c.plane.xyz,c.second.xyz)<0) {
            // Both neighbours share the impact with this vertex.
            dx+=c.second.xyz*c.second.w;
            // Compute both impulses from the same incoming velocity.
            // Applying the primary again in pass 7 would break symmetry.
            float3 v=float3(vel[3*i],vel[3*i+1],vel[3*i+2])+impulse/dt;
            impulse+=dt*(c.plane.xyz*max(0.,dot(c.surface.xyz-v,c.plane.xyz))+
                         c.second.xyz*max(0.,c.secondSpeed-dot(v,c.second.xyz)));
            correction[3*p.vertices+i]=0;
        } else if(!backed) {
            dx+=c.plane.xyz*max(0.,c.plane.w-dot(dx,c.plane.xyz));
        }
        // Keep geometric depenetration out of the velocity. Remove
        // closing velocity relative to each secondary moving plane.
        if(c.surface.w>0 && (other.w>0 || c.second.w>0 || extra.w>0)) {
            float3 dv=dt*float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
            if(other.w>0 && contact[selected+2].w>0) impulse+=other.xyz*max(0.,dt*contact[selected+2].z-dot(dv+impulse,other.xyz));
            if(c.secondKey>0 || (selected==0 && c.second.w>0))
                impulse+=c.second.xyz*max(0.,dt*c.secondSpeed-dot(dv+impulse,c.second.xyz));
            if(extra.w>0) impulse+=extra.xyz*max(0.,dt*extraSpeed-dot(dv+impulse,extra.xyz));
        }
        if(limitFold && !prescribedSurface(c.surface.w)) {
            dx=boundFold(p,i,dx,blocker);
            correction[3*i]=asfloat(blocker);
        }
        for(uint k=0;k<3;k++) {
            if(!mobile) vel[3*i+k]+=impulse[k]/dt;
            pos[3*i+k]+=dx[k];
        }
    } else if(p.passId==8) for(uint i=begin;i<end;i++) {
        float3 a=pointAt(faces[3*i]),b=pointAt(faces[3*i+1]),c=pointAt(faces[3*i+2]);
        uint q=p.vertices+4*i;
        put(q,(a+b)*.5);
        put(q+1,(b+c)*.5);
        put(q+2,(c+a)*.5);
        put(q+3,(a+b+c)/3);
    } else if(p.passId==11) for(uint i=begin;i<end;i++) {
        if(weight[i]>0 && dist[i]<0) {
            float3 n=float3(normal[3*i],normal[3*i+1],normal[3*i+2]);
            put(i,pointAt(i)+n*(materials[owner[i]].shell-dist[i]));
        }
    } else for(uint i=begin;i<end;i++) {
        if(weight[i]==0) continue;
        uint hit=i;
        if(p.solids>0) {
            for(uint j=offsets[i].x;j<offsets[i].y;j++) {
                uint t=incident[j],q=p.vertices+4*t;
                for(uint k=0;k<4;k++) {
                    if(k<3 && faces[3*t+(k+2)%3]==i) continue;
                    if(dist[q+k]<dist[hit]) hit=q+k;
                }
            }
        }
        float3 x=pointAt(i),v,n,w;
        for(uint k=0;k<3;k++) {
            v[k]=vel[3*i+k];
            n[k]=normal[3*hit+k]; w[k]=wall[3*hit+k];
        }
        if(uint(correction[3*p.vertices+i])!=0) {
            uint q=4*(uint(correction[3*p.vertices+i])-1);
            uint base=supportBase(p);
            float4 held=contact[base+p.vertices+i];
            float3 direction=held.w>0?held.xyz:contact[q].xyz;
            float3 motion=held.w>0?contact[base+i].xyz:contact[q+1].xyz;
            v-=min(0.,dot(v-motion,direction))*direction;
            // A fast slide can cross a feature before the next search.
            // Do not extrapolate the plane beyond the contact footprint.
            if(held.w>=2.) {
                uint sheet=owner[faces[3*uint(held.w-2.)]];
                // Implicit damping in the moving collider frame. The
                // hard contact already removed all inward velocity.
                float drag=materials[sheet].contactDrag;
                if(drag>0) v=motion+(v-motion)/(1+dt*p.stride*weight[i]*drag);
                float3 delta=x-previousAt(i)-motion*(dt*p.stride);
                if(length(delta-direction*dot(delta,direction))>materials[owner[i]].shell+(materials[owner[i]].includePartnerShell!=0?materials[sheet].shell:0)) {
                    correction[3*p.vertices+i]=0;
                    contact[supportBase(p)+p.vertices+i]=0;
                }
            }
        }
        Fabric mat=materials[owner[i]];
        if(dist[hit]<mat.shell) {
            x+=n*(mat.shell-dist[hit]);
            float vn=dot(v-w,n);
            float3 tangent=v-w-n*vn;
            v-=n*min(vn,0.0)+tangent*saturate(-mat.friction*vn/max(length(tangent),1e-8));
        }
        put(i,x);
        for(uint k=0;k<3;k++) vel[3*i+k]=v[k];
    }
}

#ifdef PHYSIKA_CPP
// A host invocation streams one independent range.
[shader("compute")]
[numthreads(1,1,1)]
void cloth_solve(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    uint begin=p.start+tid.x*p.laneWidth,end=min(begin+p.laneWidth,p.start+p.count);
    uint op=p.passId;
    if(op==10 || op==56) walkFaces(p,begin,end);
    else if(op==0 || op==17) predictPass(p,begin,end);
    else if(op==5 || op==7 || op==8 || op==11) {
        // As on device, a pinch needs three distinct owners. Each
        // sheet has one material record, including prescribed sheets.
        uint sheets,bytes;
        materials.GetDimensions(sheets,bytes);
        responsePass(p,begin,end,sheets>=3 || p.wallCount!=0);
    }
    else if(op>=14 && op<=16) pressurePass(p,begin,end);
    else if(op==18 || op==19 || op==50) ballsPass(p,begin,end);
    else if(op>=20 && op<=23) solidPass(p,begin,end);
    else if(op>=30 && op<=35) rodsPass(p,begin,end);
    else if(op>=40 && op<=45) linksPass(p,begin,end);

    else updatePass(p,begin,end);
}
#else
// Separate entry points let the driver compile independent passes in
// parallel and keep unused material models out of the first bake.
[shader("compute")]
[numthreads(64,1,1)]
void cloth_links(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) linksPass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_rods(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) rodsPass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_solid(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) solidPass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_pressure(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) pressurePass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_balls(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) ballsPass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_predict(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) predictPass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_update(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    // When the entire mesh fits one group, synchronize inside the
    // dispatch. Every lane reaches the barrier, including padding.
    if(p.passId==3 && p.laneWidth>1) {
        // One group owns the entire upper heap. Round the parent
        // boundary up for odd heaps and keep idle lanes at the barrier.
        for(uint limit=p.laneWidth;limit>1;limit=(limit+1)/2) {
            if(tid.x<limit/2) refitNode((limit+1)/2+tid.x);
            if(limit>2) DeviceMemoryBarrierWithGroupSync();
        }
        return;
    }
    if(tid.x<p.count) updatePass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_response(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) responsePass(p,p.start+tid.x,p.start+tid.x+1);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_unpaired(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) responsePass(p,p.start+tid.x,p.start+tid.x+1,false);
}

[shader("compute")]
[numthreads(64,1,1)]
void cloth_walk(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    if(tid.x<p.count) walkFaces(p,p.start+tid.x,p.start+tid.x+1);
}

#endif
