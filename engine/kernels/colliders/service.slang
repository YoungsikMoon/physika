// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
#include "colliders/clearance.slang"

// Scalar-packed host records, no float3 array ABI.
struct Params {
    uint op, base, count, bodies;
    uint starts, ends, knots, samples;
    uint localCount, capacity, pairs, stride;
    float h, seconds, frac, spacing;
    uint offset, pageBase, scanIn, scanOut;
    uint leaves, emitterLo, emitterHi, corners, groupFaces;
    float correctionReach;
    float lowX, lowY, lowZ, highX, highY, highZ;
    uint closed;
    float interval, elapsed, markerMass;
};
struct Body {
    uint2 id;
    uint kind, axis;
    uint first, triangles, tiles, tileCount;
    float sx, sy, sz, thickness;
    float x, y, z, radius;
    float tx, ty, tz, pitch;
    float qx, qy, qz, qw;
    float margin;
    uint boundsAndFlags, receiver;
    float lowX, lowY, lowZ;
    uint boundary, plane;
};
struct Frame {
    float3 p, v, w, scale, ds;
    float4 q;
    uint left, right;
    float alpha, rate;
    float3 span;
};
struct Bounds {
    // Two explicit 16-byte rows on both Metal and Vulkan. Match SweptBounds.
    int3 lo;
    uint flags;
    int3 hi;
    uint pad;
};
struct Sample { uint2 id; float frac; uint first; };

[[vk::binding(0,0)]] StructuredBuffer<Params> args;
[[vk::binding(1,0)]] StructuredBuffer<Body> bodies;
[[vk::binding(2,0)]] StructuredBuffer<float> geometry;
[[vk::binding(3,0)]] StructuredBuffer<int> bricks;
[[vk::binding(4,0)]] RWStructuredBuffer<float> sdf;
[[vk::binding(5,0)]] RWStructuredBuffer<Frame> frames;
[[vk::binding(6,0)]] RWStructuredBuffer<Bounds> boxes;
[[vk::binding(7,0)]] RWStructuredBuffer<uint2> sums;
[[vk::binding(8,0)]] StructuredBuffer<Sample> samples;
[[vk::binding(9,0)]] StructuredBuffer<float> vertices;
[[vk::binding(10,0)]] StructuredBuffer<uint2> startID;
[[vk::binding(11,0)]] StructuredBuffer<float> startP;
[[vk::binding(12,0)]] StructuredBuffer<float4> startQ;
[[vk::binding(13,0)]] StructuredBuffer<uint2> endID;
[[vk::binding(14,0)]] StructuredBuffer<float> endP;
[[vk::binding(15,0)]] StructuredBuffer<float4> endQ;
[[vk::binding(16,0)]] StructuredBuffer<uint> jump;
[[vk::binding(17,0)]] StructuredBuffer<uint2> knotID;
[[vk::binding(18,0)]] StructuredBuffer<float> knotF;
[[vk::binding(19,0)]] StructuredBuffer<float> knotP;
[[vk::binding(20,0)]] StructuredBuffer<float4> knotQ;
[[vk::binding(21,0)]] StructuredBuffer<int> inputData;
[[vk::binding(22,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(23,0)]] StructuredBuffer<uint> queryData;
[[vk::binding(24,0)]] RWStructuredBuffer<uint> resultD;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> resultN;
[[vk::binding(26,0)]] RWStructuredBuffer<uint> resultV;
[[vk::binding(27,0)]] RWStructuredBuffer<uint> resultID;

[[vk::binding(28,0)]] StructuredBuffer<float> startScale;
[[vk::binding(29,0)]] StructuredBuffer<float> endScale;
static const uint none = 0xffffffffu;
static const float farAway = 3.402823466e+38f;
float3 read3(StructuredBuffer<float> data, uint i) {
    return float3(data[i*3],data[i*3+1],data[i*3+2]);
}
float3 scaleOf(Body b) { return float3(b.sx,b.sy,b.sz); }
float4 orientation(Body b) { return float4(b.qx,b.qy,b.qz,b.qw); }
float3 shift(Body b) { return float3(b.tx,b.ty,b.tz); }
float3 rotateQ(float4 q, float3 v) {
    return v + 2*cross(q.xyz, cross(q.xyz,v)+q.w*v);
}
float4 inverseQ(float4 q) { return float4(-q.xyz,q.w); }
float4 mulQ(float4 a, float4 b) {
    return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));
}
bool lessID(uint2 a, uint2 b) {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
uint findID(StructuredBuffer<uint2> ids, uint n, uint2 id) {
    uint lo=0;
    while(lo<n) {
        uint m=lo+(n-lo)/2;
        if(lessID(ids[m],id)) lo=m+1;
        else n=m;
    }
    return lo;
}
float3 vertex(Body b, uint first, uint i) {
    if(first==none) return read3(geometry,b.first+i);
    return read3(vertices,first+i);
}
float3 angleVector(float4 a, float4 b) {
    float4 delta=mulQ(b,inverseQ(a));
    if(delta.w<0) delta=-delta;
    float s=length(delta.xyz);
    if(s==0) return 0;
    return (2*atan2(s,delta.w)/s)*delta.xyz;
}
uint product(uint a, uint b) {
    // Saturate without a variable unsigned division (NVVM 595 fails to
    // compile the nested quotient checks). Each partial product fits u32.
    uint x=min(a,b), y=max(a,b);
    if(x>65535u) return none;
    uint low=x*(y&65535u);
    uint high=x*(y>>16)+(low>>16);
    return high>65535u ? none : (high<<16)|(low&65535u);
}

// Both the swept envelope and the instantaneous pose walk the same path.
uint3 tileSpan(Bounds b) {
    return (uint3(tile_origin(b.hi))-uint3(tile_origin(b.lo)))/8+1;
}

uint firstSample(Params c,uint2 id) {
    uint begin=0, end=c.samples;
    while(begin<end) {
        uint m=begin+(end-begin)/2;
        if(lessID(samples[m].id,id)) begin=m+1;
        else end=m;
    }
    return begin;
}

// Rate bounds are per unit tick, even for very short interior segments.
Frame pose(Params c, uint i) {
    Body b=bodies[i];
    uint e=findID(endID,c.ends,b.id);
    uint s=findID(startID,c.starts,b.id);
    Frame f=(Frame)0;
    Bounds box=(Bounds)0;
    bool hasEnd=e<c.ends && all(endID[e]==b.id);
    bool hasStart=s<c.starts && all(startID[s]==b.id);
    uint first=findID(knotID,c.knots,b.id);
    // Impact paths include both interval endpoints. A new child has no
    // preceding ID and a departing parent can have no end ID.
    bool path=first<c.knots && all(knotID[first]==b.id) &&
              (!hasStart || !hasEnd || knotF[first]==0);
    bool partialPath=path && (!hasEnd || knotF[first]!=0);
    uint finish=first;
    if(path) while(finish+1<c.knots && all(knotID[finish+1]==b.id)) ++finish;
    // A shard born exactly at the endpoint has no interval to sweep.
    if(path && finish==first && hasEnd && (c.op==1 || c.frac==1)) {
        partialPath=true;
        path=false;
    }
    if(path && knotF[finish]!=1) partialPath=true;
    if((!hasEnd && !path) || (path && (finish==first ||
       (c.op==4 && (c.frac<knotF[first] || c.frac>knotF[finish] || (!hasEnd && c.frac==knotF[finish])))))) {
        // A point-in-time query must not erase another substep's sweep.
        if(c.op==1) {
            boxes[c.leaves+i]=box;
            sums[i]=uint2(0,0);
        }
        return f;
    }
    bool reset=c.seconds==0 || (!path && (jump[e]!=0 || !hasStart));
    float3 target=path ? read3(knotP,finish) : read3(endP,e);
    float4 rotation=normalize(path ? knotQ[finish] : endQ[e]);
    float3 p=target;
    float4 q=rotation;
    if(path) { p=read3(knotP,first); q=normalize(knotQ[first]); }
    else if(!reset) { p=read3(startP,s); q=normalize(startQ[s]); }
    float3 lo=p, hi=p;
    float3 sc1=hasEnd ? read3(endScale,e) : hasStart ? read3(startScale,s) : float3(1);
    float3 sc0=sc1;
    if(!reset && hasStart) sc0=read3(startScale,s);
    if((b.boundsAndFlags&1)!=0) sc0=sc1=1;
    f.scale=lerp(sc0,sc1,c.frac);
    if(!reset) f.ds=(sc1-sc0)/c.seconds;
    float3 largest=max(abs(sc0),abs(sc1));
    float scaleRate=max(abs(sc1.x-sc0.x),max(abs(sc1.y-sc0.y),abs(sc1.z-sc0.z)));
    float maxScale=max(largest.x,max(largest.y,largest.z));
    float radius=b.radius;
    float deformSpeed=0;
    f.left=f.right=none;
    uint prev=none;
    float t=0;
    uint begin=firstSample(c,b.id);
    for(uint j=begin;j<c.samples;++j) {
        Sample sample=samples[j];
        if(any(sample.id!=b.id)) break;
        if(c.op==1) {
            for(uint k=0;k<3*b.triangles;++k) {
                float3 x=vertex(b,sample.first,k);
                radius=max(radius,length(x));
                if(sample.frac>t)
                    deformSpeed=max(deformSpeed,length(x-vertex(b,prev,k))/(sample.frac-t));
            }
        }
        if(reset || (c.frac>=sample.frac && sample.frac<1)) {
            f.left=f.right=sample.first;
            f.alpha=f.rate=0;
        } else if(c.frac>=t) {
            f.left=prev;
            f.right=sample.first;
            f.alpha=(c.frac-t)/(sample.frac-t);
            f.rate=1/((sample.frac-t)*c.seconds);
        }
        prev=sample.first;
        t=sample.frac;
    }
    t=path ? knotF[first] : 0;
    // A box stretching along its thin axis only sweeps the change in
    // that half-extent. Scaling its full diagonal would over-subdivide
    // motion and can overflow the tile count for a growing panel.
    bool centeredBox=b.kind==1 && all(shift(b)==0);
    float3 halfSize=abs(scaleOf(b))*float3(b.x,b.y,b.z);
    deformSpeed=centeredBox ? length((sc1-sc0)*halfSize) : deformSpeed*maxScale+scaleRate*radius;
    radius=radius*maxScale+0.5*b.thickness+b.margin;
    float speed=0;
    bool turning=false, poseChanged=false;
    uint knot=path ? first+1 : reset ? c.knots : first;
    for(;;++knot) {
        bool last=path ? knot==finish : knot>=c.knots || any(knotID[knot]!=b.id);
        float u=path ? knotF[knot] : 1;
        float3 x=target;
        float4 r=rotation;
        if(!last) { u=knotF[knot]; x=read3(knotP,knot); r=normalize(knotQ[knot]); }
        poseChanged=poseChanged || any(x!=p) || any(r!=q);
        float3 angle=angleVector(q,r);
        float a=length(angle);
        turning=turning || a>0;
        speed=max(speed,(length(x-p)+a*radius)/(u-t));
        lo=min(lo,x);
        hi=max(hi,x);
        if(c.frac>=t && (last || c.frac<u)) {
            float alpha=(c.frac-t)/(u-t);
            f.p=lerp(p,x,alpha);
            f.q=q;
            if(a>0) {
                float halfAngle=0.5*a*alpha;
                f.q=normalize(mulQ(float4(angle*(sin(halfAngle)/a),cos(halfAngle)),q));
            }
            if(!reset) {
                f.v=(x-p)/((u-t)*c.seconds);
                f.w=angle/((u-t)*c.seconds);
            }
        }
        if(last) break;
        p=x; q=r; t=u;
    }
    if(c.op==4) {
        if(c.correctionReach>=0 && b.receiver!=none) {
            uint base=b.receiver*10;
            // Project and Release still need the path during resampling.
            // Use the idle uint2 lookup table, never marker output.
            if(lookup[base+9].y!=0) return (Frame)0;
            float3 dx=asfloat(uint3(lookup[base],lookup[base+1].x));
            float3 turn=asfloat(uint3(lookup[base+1].y,lookup[base+2]));
            float3 dv=asfloat(uint3(lookup[base+3],lookup[base+4].x));
            float3 dw=asfloat(uint3(lookup[base+4].y,lookup[base+5]));
            float3 offset=asfloat(uint3(lookup[base+6],lookup[base+7].x));
            if(c.interval>0) {
                dx+=c.interval*dv;
                turn+=c.interval*dw;
            }
            float4 orientation0=asfloat(uint4(lookup[base+7].y,lookup[base+8],lookup[base+9].x));
            if(any(orientation0!=0)) {
                // Mobile receivers follow the last accepted rigid pose.
                // Preserve sampled scale and mesh deformation.
                f.q=orientation0;
                f.p=-rotateQ(f.q,f.scale*offset);
                f.v=0;
                f.w=0;
            }
            float3 arm=rotateQ(f.q,f.scale*offset);
            float angle=length(turn);
            if(angle>0) f.q=normalize(mulQ(float4(turn*(sin(.5*angle)/angle),cos(.5*angle)),f.q));
            float3 nextArm=rotateQ(f.q,f.scale*offset);
            f.p+=dx+arm-nextArm;
            f.v+=dv+cross(f.w,arm)-cross(f.w+dw,nextArm);
            f.w+=dw;
        }
        return f;
    }
    // Full-tick paths may contain identical impact samples. A partial
    // path still invalidates coverage on birth or departure at zero speed.
    bool moving=partialPath || prev!=none || poseChanged || speed!=0 || scaleRate!=0;
    // The unsigned max scan preserves the ordering of nonnegative floats.
    // Defer rounding until after reduction so contact sweeps can use the
    // actual rate bound even for stationary or slowly moving walls.
    uint travel=reset ? 0 : asuint((speed+deformSpeed)/c.h);
    float3 pad=radius;
    // A stationary or translating wall should cost its oriented extent,
    // even if it spans hundreds of tiles along just one axis.
    if(b.kind==1 && !turning) {
        // Compound child offsets rotate with the parent and are constant
        // over a translation. Bound each child around its own centre.
        float3 centerOffset=rotateQ(rotation,shift(b));
        lo+=centerOffset;
        hi+=centerOffset;
        float3 extent=largest*halfSize;
        float4 rot=mulQ(rotation,orientation(b));
        pad=abs(rotateQ(rot,float3(extent.x,0,0)))+
            abs(rotateQ(rot,float3(0,extent.y,0)))+
            abs(rotateQ(rot,float3(0,0,extent.z)))+b.margin;
    }
    float3 low=floor((lo-pad)/c.h-0.5);
    float3 high=ceil((hi+pad)/c.h+0.5);
    if(any(low < -2147483648.0f) || any(high >= 2147483648.0f)) {
        sums[i]=uint2(none,none);
    } else {
        // Traverse in voxel coordinates. Rounding the tree to whole tiles
        // makes nearby rubble overlap even when the sample misses every piece.
        box.lo=int3(low);
        box.hi=int3(high);
        box.flags=moving ? 3u : 1u;
        uint3 span=tileSpan(box);
        sums[i]=uint2(product(product(span.x,span.y),span.z),travel);
    }
    boxes[c.leaves+i]=box;
    return f;
}

void scan(Params c, uint i) {
    uint2 v=sums[c.scanIn+i];
    if(i>=c.stride) {
        uint2 a=sums[c.scanIn+i-c.stride];
        v=uint2(v.x+min(none-v.x,a.x),max(v.y,a.y));
    }
    sums[c.scanOut+i]=v;
    // Refit one level of a binary hierarchy over the same contiguous
    // ranges as the scan. Missing leaves are never read.
    uint width=2*c.stride;
    if(i%width!=0) return;
    uint node=(c.leaves+i)/width;
    Bounds b=boxes[2*node];
    if(i+c.stride<c.bodies) {
        Bounds a=boxes[2*node+1];
        if(b.flags==0) b=a;
        else if(a.flags!=0) {
            b.lo=min(a.lo,b.lo);
            b.hi=max(a.hi,b.hi);
            b.flags|=a.flags;
        }
    }
    boxes[node]=b;
}
void emitTiles(Params c, uint i) {
    uint2 total=uint2(0,0);
    if(c.bodies>0) total=sums[c.scanIn+c.bodies-1];
    if(i==0) {
        resultID[0]=c.localCount;
        resultID[1]=total.x;
        resultID[2]=total.x;
        resultID[3]=total.y;
        resultV[0]=min(total.x,min(c.capacity,c.pairs));
    }
    if(i>=total.x || i>=c.capacity || i>=c.pairs) return;
    uint l=0,r=c.bodies;
    while(l<r) {
        uint m=l+(r-l)/2;
        if(sums[c.scanIn+m].x<=i) l=m+1;
        else r=m;
    }
    Bounds b=boxes[c.leaves+l];
    uint j=i;
    if(l>0) j-=sums[c.scanIn+l-1].x;
    uint3 span=tileSpan(b);
    uint3 cellIndex=uint3(j%span.x,(j/span.x)%span.y,j/span.x/span.y);
    int3 key=tile_origin(b.lo)+int3(cellIndex)*8;
    resultD[3*i]=asuint(key.x);
    resultD[3*i+1]=asuint(key.y);
    resultD[3*i+2]=asuint(key.z);
    resultN[i]=l;
}

struct Hit { float d; float3 n, v; uint2 id; uint corner, owner, crossing; float3 crossingMotion, weights; float4 moment; float bodyDistance; };
float3 unit(float3 d, float3 fallback) {
    if(dot(d,d)>0) return normalize(d);
    return fallback;
}
float3 basis(uint axis) { return float3(axis==0?1:0,axis==1?1:0,axis==2?1:0); }
float3 closestWeights(float3 p, float3 a, float3 b, float3 c) {
    float3 ab=b-a, ac=c-a, n=cross(ab,ac);
    float area=dot(n,n);
    float u=dot(cross(p-a,ac),n), v=dot(cross(ab,p-a),n);
    if(area>0 && u>=0 && v>=0 && u+v<=area)
        return float3(area-u-v,u,v)/area;
    float best=farAway;
    float3 weights=0;
    [unroll] for(uint i=0;i<3;++i) {
        float3 x=i==0?a:i==1?b:c;
        float3 y=i==0?b:i==1?c:a;
        float3 edge=y-x;
        float len=dot(edge,edge);
        float t=len>0 ? saturate(dot(p-x,edge)/len) : 0;
        float3 diff=p-lerp(x,y,t);
        float d=dot(diff,diff);
        if(d<best) { best=d; weights=lerp(basis(i),basis((i+1)%3),t); }
    }
    return weights;
}
// Half-open ray crossings: adjacent triangles own opposite sides of an edge.
bool above(float2 a,float2 b) {
    return (a.y>0)!=(b.y>0) && (b.y>a.y ? a.x*b.y>b.x*a.y : a.x*b.y<b.x*a.y);
}
float3 movingVertex(Body b, Frame f, uint j, out float3 vel) {
    float3 a=vertex(b,f.left,j), z=vertex(b,f.right,j);
    float3 x=lerp(a,z,f.alpha);
    vel=(z-a)*f.rate*f.scale+x*f.ds;
    return x*f.scale;
}
bool triangleCrosses(float3 p, float3 edge, float3 a, float3 b, float3 c, float pad);
// Connected meshes use the body span. Disconnected meshes have a
// component key per facet and one span per component, in rest order.
bool hasComponents(Body b) {
    return b.boundary!=0 && b.boundary!=none;
}
uint componentKey(Body b,uint j) {
    if(!hasComponents(b)) return b.boundary;
    return asuint(geometry[b.boundary+j/3]);
}
// The two high bits flag an open surface and its first facet.
uint componentIndex(uint key) {
    return key&0x3fffffffu;
}
uint componentBounds(Body b,uint key) {
    return (b.boundsAndFlags&~3u)+12*componentIndex(key);
}
float3 componentSpan(Body b,Frame f,uint key) {
    if(!hasComponents(b)) return f.span;
    uint k=componentBounds(b,key);
    return float3(sdf[k+3]-sdf[k],sdf[k+4]-sdf[k+1],sdf[k+5]-sdf[k+2]);
}

float3 pressureVertex(Body b,Frame f,uint j) {
    return lerp(vertex(b,f.left,j),vertex(b,f.right,j),f.alpha)*f.scale*scaleOf(b);
}
float3 supportEdge(Body b,Frame f,uint offset) {
    return pressureVertex(b,f,asuint(geometry[offset+1]))-pressureVertex(b,f,asuint(geometry[offset]));
}
float3 pressureSpan(Body b,Frame f) {
    float3 lo=farAway,hi=-farAway;
    float3 u=0,v=0,n=0;
    for(uint j=0;j<3*b.triangles;j+=3) {
        uint key=componentKey(b,j), k=componentBounds(b,key);
        bool first=hasComponents(b) ? (key&0x40000000u)!=0:j==0;
        if(first) {
            uint at=b.plane+(hasComponents(b) ? 6*componentIndex(key):0);
            n=unit(cross(supportEdge(b,f,at),supportEdge(b,f,at+2)),basis(2));
            u=unit(cross(n,supportEdge(b,f,at+4)),normalize(cross(n,abs(n.z)<.75 ? basis(2):basis(0))));
            lo=farAway; hi=-farAway;
            if(hasComponents(b)) {
                sdf[k+6]=n.x; sdf[k+7]=n.y; sdf[k+8]=n.z;
                sdf[k+9]=u.x; sdf[k+10]=u.y; sdf[k+11]=u.z;
            }
        } else if(hasComponents(b)) {
            lo=float3(sdf[k],sdf[k+1],sdf[k+2]);
            hi=float3(sdf[k+3],sdf[k+4],sdf[k+5]);
            n=float3(sdf[k+6],sdf[k+7],sdf[k+8]);
            u=float3(sdf[k+9],sdf[k+10],sdf[k+11]);
        }
        v=cross(n,u);
        for(uint a=0;a<3;++a) {
            float3 x=pressureVertex(b,f,j+a);
            float3 p=float3(dot(x,u),dot(x,v),dot(x,n));
            lo=min(lo,p);
            hi=max(hi,p);
        }
        if(hasComponents(b)) {
            sdf[k]=lo.x; sdf[k+1]=lo.y; sdf[k+2]=lo.z;
            sdf[k+3]=hi.x; sdf[k+4]=hi.y; sdf[k+5]=hi.z;
        }
    }
    return hi-lo;
}
// A zero-volume panel can intercept an individual ray at any size.
// Extending that intercept to every link sharing a buried pressure
// node requires a span of one cell in both tangent directions.
bool sheet(Body b,Frame f,uint key,float h,bool ray) {
    if(b.kind!=1 && b.triangles==0) return false;
    bool open=b.thickness==0 && (key&0x80000000u)!=0;
    // A padded open component occupies a shell of twice the margin.
    // Only a zero-volume sheet can intercept a ray at any span.
    if(ray && open && b.margin==0) return true;
    float3 span=b.triangles!=0 ? componentSpan(b,f,key):2.*abs(f.scale)*float3(b.x,b.y,b.z);
    float3 size=span+2.*b.margin+b.thickness;
    float middle=max(min(size.x,size.y),min(max(size.x,size.y),size.z));
    if(middle<h) return false;
    if(b.thickness>0 || open) return b.thickness+2.*b.margin<2*h;
    return min(size.x,min(size.y,size.z))<2*h;
}
// Rest meshes have a threaded BVH after the brick keys.
// Moving vertices cannot use rest bounds. Keep their original order.
struct Facets { uint base, node, stop, first, end; };
Facets facetsOf(Body b, Frame f, bool singleDistance=true) {
    Facets w=(Facets)0;
    if(b.kind==6 && singleDistance && b.axis!=0 && f.left==none && f.right==none) {
        w.base=b.axis;
        w.node=(b.triangles+2)/3;
        w.stop=asuint(bricks[w.base+3*w.node]);
    } else w.end=b.triangles;
    return w;
}
// Scale both ends for mirrored or nonuniform poses. Preserve all possible
// nearest points, padded segment hits and positive X parity crossings.
bool nextFacet(inout Facets w, Body b, Frame f, float3 p, float3 edge,
               float nearest, bool parity, out uint j) {
    j=0;
    while(w.first==w.end) {
        if(w.node>=w.stop) return false;
        uint at=w.base+3*w.node;
        float3 a=asfloat(int3(bricks[at+3],bricks[at+4],bricks[at+5]))*f.scale;
        float3 z=asfloat(int3(bricks[at+6],bricks[at+7],bricks[at+8]))*f.scale;
        float3 pad=32*1.1920929e-7*max(abs(p)+abs(edge),max(abs(a),abs(z)));
        float3 gap=max(min(a,z)-p,p-max(a,z))-pad;
        float3 d=max(gap,0.);
        bool ray=parity && all(gap.yz<=0);
        bool segment=any(edge!=0) && all(gap<=abs(edge)+b.margin+.5*b.thickness);
        if(!ray && !segment && dot(d,d)>nearest) w.node=asuint(bricks[at]);
        else {
            w.node+=3;
            w.first=asuint(bricks[at+1]);
            w.end=w.first+asuint(bricks[at+2]);
        }
    }
    j=w.base==0 ? 3*w.first : asuint(bricks[w.base+w.first]);
    w.first++;
    return true;
}
Hit mesh(Body b, Frame f, float3 p, float3 exclude=0, uint corner=none, float depth=0,
         float3 edge=0, float3 sheetEdge=0, float spacing=0, float upper=farAway, uint component=none) {
    Hit h=(Hit)0;
    h.d=farAway;
    bool inside=false, insideSheet=false;
    bool ray=any(sheetEdge!=0);
    bool crossed=false;
    Hit film=h, buried=h, padded=h;
    // At a boundary edge the radial contact normal need not be the
    // supporting plane normal. Use the actual moving facet for seams.
    float3 anchor=0, plane=0;
    if(corner!=none) {
        float3 unused;
        anchor=movingVertex(b,f,corner,unused);
        float3 e=movingVertex(b,f,corner+1,unused)-anchor;
        float3 g=movingVertex(b,f,corner+2,unused)-anchor;
        plane=unit(cross(e,g),exclude);
    }
    // Patch quadrature keeps independent winners for volume and sheet
    // hits. Neither distance can exclude the other.
    Facets walk=facetsOf(b,f,spacing==0);
    uint j;
    while(nextFacet(walk,b,f,p,edge,min(upper,min(h.d,film.d)),b.thickness==0 && b.boundary!=none,j)) {
        uint key=componentKey(b,j);
        if(component!=none && componentIndex(key)!=component) continue;
        float3 va,vb,vc;
        float3 a=movingVertex(b,f,j,va), z=movingVertex(b,f,j+1,vb), c=movingVertex(b,f,j+2,vc);
        float3 w=closestWeights(p,a,z,c);
        float3 diff=p-(a*w.x+z*w.y+c*w.z);
        float d=dot(diff,diff);
        bool closed=b.thickness==0 && (key&0x80000000u)==0;
        bool cut=spacing>0 && sheet(b,f,key,spacing,true);
        // At a pressure endpoint keep the nearest closed sheet
        // separate until parity says which volume contains the node.
        bool missed=cut && closed && !ray;
        if(cut && ray) {
            float pad=b.margin+.5*b.thickness;
            missed=d>pad*pad && !triangleCrosses(p,sheetEdge,a,z,c,pad);
            if(missed && !closed) continue;
        }
        // The entire ray can lie inside a closed plate without hitting
        // either face. Keep the nearest point until a crossing facet
        // supplies the motion. Parity needs all of the closed surface.
        bool use=true;
        if(any(edge!=0)) {
            float pad=b.margin+.5*b.thickness;
            bool hit=d<=pad*pad || triangleCrosses(p,edge,a,z,c,pad);
            if(hit && !crossed) { h.d=farAway; film.d=farAway; }
            crossed=crossed || hit;
            use=hit || (!crossed && closed);
        }
        float3 n=cross(z-a,c-a);
        // Only exclude the first contact from closest-point selection.
        // Ray parity still uses the complete closed surface.
        // Across a tessellation seam, the vector to the adjacent
        // triangle's edge tilts even though its plane is unchanged.
        bool duplicate=false;
        if(corner!=none) {
            float along=dot(diff,exclude);
            // Compare the plane across the full facet. A cosine close
            // to one loses the first-order tilt of a shallow crease.
            float3 heights=float3(dot(a-anchor,plane),dot(z-anchor,plane),dot(c-anchor,plane));
            bool coplanar=all(abs(heights)<=1.e-5*depth);
            // Distinct edges of a slit may be coplanar. Merge only
            // contacts indistinguishable within the radial clearance
            // tolerance when projected onto the first contact normal.
            bool sameContact=coplanar && length(diff)-along<=1.e-5*depth;
            duplicate=j==corner || (along>0 && (length(cross(diff,exclude))<=1.e-5*along || sameContact));
        }
        // A sheet embedded in a solid must not shorten the distance
        // to the outside of that solid.
        // Keep missed closed facets for interior distance only. They
        // must not displace the volume clip of a nearby thick solid.
        bool separate=cut || (spacing==0 && !closed && !any(edge!=0));
        bool shell=spacing>0 && !closed && !cut;
        float nearest=missed ? buried.d:(separate ? film.d:(shell ? padded.d:h.d));
        // Equal distances still pick the first facet in asset order.
        uint winner=missed ? buried.corner:(separate ? film.corner:(shell ? padded.corner:h.corner));
        if(use && (d<nearest || (d==nearest && j<winner)) && !duplicate) {
            Hit candidate=(Hit)0;
            candidate.d=d;
            candidate.n=unit(diff,unit(n,float3(1,0,0)));
            candidate.v=va*w.x+vb*w.y+vc*w.z;
            candidate.corner=j;
            candidate.weights=w;
            if(missed) buried=candidate;
            else if(separate) film=candidate;
            else if(shell) padded=candidate;
            else h=candidate;
        }
        float2 x=a.yz-p.yz, y=z.yz-p.yz, r=c.yz-p.yz;
        if(closed && n.x!=0 && ((above(x,y)!=above(y,r))!=above(r,x)) && dot(a-p,n)/n.x>0) {
            inside=!inside;
            if(cut) insideSheet=!insideSheet;
        }
    }
    // A thick exterior can enclose a thinner cavity. Being inside
    // the thick solid does not mean a missed sheet seals this ray.
    if(inside ? insideSheet && buried.d!=farAway : !ray && buried.d<h.d) h=buried;
    // Interior distance belongs to the closed volume. A small padded
    // panel is a volume clip only when the sample is outside it.
    if(!inside && padded.d<h.d) h=padded;
    if(film.d!=farAway && (ray || (!inside && film.d<h.d))) h=film;
    if(any(edge!=0) && !crossed && !inside) h.d=farAway;
    if(h.d==farAway) return h;
    h.d=sqrt(h.d);
    if(b.thickness>0) h.d-=0.5*b.thickness;
    else if(inside && h.d>0) { h.d=-h.d; h.n=-h.n; }
    return h;
}
Hit primitive(Body b, Frame f, float3 p) {
    Hit h=(Hit)0;
    float3 s=abs(f.scale);
    // At a collapsed axis the opposite skins coincide. Use their
    // mean material velocity while retaining motion on the other axes.
    float3 relativeRate=select(s>0,f.ds,0.)/select(s>0,f.scale,1.);
    if(b.kind==1) {
        float3 delta=abs(p)-float3(b.x,b.y,b.z)*s;
        float3 outer=max(delta,0);
        uint axis=delta.y>delta.x ? 1 : 0;
        if(delta.z>delta[axis]) axis=2;
        h.d=length(outer)+min(delta[axis],0);
        h.n=unit(outer,basis(axis))*select(p<0,-1.0f,1.0f);
    } else {
        uint k=b.axis;
        float3 axis=basis(k);
        uint radialAxis=s[(k+1)%3]>=s[(k+2)%3] ? (k+1)%3 : (k+2)%3;
        if(b.kind==2 && s[k]>s[radialAxis]) radialAxis=k;
        float radius=b.x*s[radialAxis];
        float axialRate=relativeRate[k];
        relativeRate=relativeRate[radialAxis];
        if(b.kind==4) relativeRate[k]=axialRate;
        float height=b.y*s[k];
        if(b.kind==4) {
            float3 radial=p-axis*p[k];
            float2 d=float2(length(radial)-radius,abs(p[k])-height);
            float2 outer=max(0,d);
            float2 weights=length(outer)>0 ? normalize(outer) : (d.x>d.y ? float2(1,0):float2(0,1));
            h.d=length(outer)+min(0,max(d.x,d.y));
            h.n=unit(radial,basis((k+1)%3))*weights.x+axis*(p[k]<0?-weights.y:weights.y);
        } else {

            float segment=max(0,height-radius);
            float3 v=p-axis*clamp(p[k],-segment,segment);
            h.d=length(v)-radius;
            h.n=unit(v,basis((k+1)%3));
            if(segment>0) h.v=axis*clamp(p[k]/segment,-1,1)*height*(axialRate-relativeRate[k]);
        }
    }
    h.v+=(p-h.n*h.d)*relativeRate;
    return h;
}

int3 keyAt(uint i) { return int3(bricks[4*i],bricks[4*i+1],bricks[4*i+2]); }
int3 unpack(uint i) { return int3(i&7,(i>>3)&7,(i>>6)&7); }
void bake(uint i) {
    uint row=i/512;
    Body b=bodies[bricks[4*row+3]];
    Frame f=(Frame)0;
    f.scale=1;
    f.left=f.right=none;
    b.thickness=0;
    sdf[i]=mesh(b,f,float3(keyAt(row)+unpack(i))*b.pitch).d;
}
// The local field supplies a Lipschitz lower bound. Refine potential
// winners on actual triangles so anisotropy and sub-voxel shells survive.
float lowerBound(Body b, Frame f, float3 p, out float upper) {
    upper=farAway;
    // The signed bake measures distance to the exterior. For a shell
    // an internal sheet can be closer. Refine mixed shells directly.
    if(b.thickness>0 && b.boundary!=0 && b.boundary!=none) return -farAway;
    if(any(f.scale==0)) return -farAway;
    float3 x=p/f.scale;
    if(any(abs(x/b.pitch)>=2147483648.0f)) return -farAway;
    int3 v=nearestVoxel(x/b.pitch);
    int3 key=tile_origin(v);
    uint l=b.tiles, r=l+b.tileCount;
    while(l<r) {
        uint m=l+(r-l)/2;
        int3 k=keyAt(m);
        if(all(k==key)) {
            float d=sdf[512*m+cell(v)];
            if(b.thickness>0) d=abs(d);
            float offset=length(x-float3(v)*b.pitch);
            float3 s=abs(f.scale);
            // The closest facet at the baked node is still a candidate.
            // Its distance bounds the initial search even inside a shell.
            float radius=(abs(d)+offset)*max(s.x,max(s.y,s.z));
            upper=radius*radius;
            d-=offset;
            return d*(d<0 ? max(s.x,max(s.y,s.z)) : min(s.x,min(s.y,s.z)))-0.5*b.thickness;
        }
        if(k.x!=key.x ? k.x<key.x : k.y!=key.y ? k.y<key.y : k.z<key.z) l=m+1;
        else r=m;
    }
    return -farAway;
}
Hit distanceAt(Body b, Frame f, float3 p, float3 exclude, uint corner, float depth, float upper=farAway) {
    Hit h;
    if(b.triangles>0) h=mesh(b,f,p,exclude,corner,depth+b.margin+.5*b.thickness,0,0,0,corner==none ? upper:farAway);
    else h=primitive(b,f,p);
    h.d-=b.margin;
    return h;
}
// A segment meets a padded triangle at its face, an edge or a vertex.
// Test the projection through the face, the two ends and all edge pairs.
float segmentGap(float3 p, float3 u, float3 a, float3 v) {
    float uu=dot(u,u), vv=dot(v,v), uv=dot(u,v);
    float3 r=p-a;
    float ur=dot(u,r), vr=dot(v,r);
    float3 n=cross(u,v);
    float det=dot(n,n);
    float s=det>0 ? saturate((uv*vr-vv*ur)/det) : 0;
    float t=vv>0 ? saturate((uv*s+vr)/vv) : 0;
    s=saturate((uv*t-ur)/uu);
    return length(r+u*s-v*t);
}
bool triangleCrosses(float3 p, float3 edge, float3 a, float3 b, float3 c, float pad) {
    float3 n=cross(b-a,c-a);
    float slope=dot(edge,n);
    if(slope!=0) {
        float t=dot(a-p,n)/slope;
        // Allow for roundoff at segment endpoints and shared edges.
        const float eps=8*1.1920929e-7;
        if(abs(t)<=1+eps) {
            // Evaluate each shared edge from the same two endpoints.
            // Computing the third barycentric weight as 1-u-v can
            // open a crack when adjacent triangles round differently.
            float3 x=p+t*edge;
            float tolerance=-eps*dot(n,n);
            if(dot(cross(a-x,b-x),n)>=tolerance && dot(cross(b-x,c-x),n)>=tolerance &&
               dot(cross(c-x,a-x),n)>=tolerance) return true;
        }
    }
    // Coplanar links have no plane intersection parameter. Preserve
    // the midpoint hit even when both edge gaps round above zero.
    for(int side=-1;side<=1;side+=slope==0 ? 1:2) {
        float3 x=p+edge*side;
        float3 w=closestWeights(x,a,b,c);
        if(length(x-(a*w.x+b*w.y+c*w.z))<=pad) return true;
    }
    return segmentGap(p-edge,2*edge,a,b-a)<=pad ||
           segmentGap(p-edge,2*edge,b,c-b)<=pad ||
           segmentGap(p-edge,2*edge,c,a-c)<=pad;
}
bool crosses(Body b, Frame f, float3 p, float3 edge, Hit center) {
    if(center.d<=0) return true;
    if(b.triangles>0) {
        Facets walk=facetsOf(b,f);
        uint j;
        while(nextFacet(walk,b,f,p,edge,0,false,j)) {
            float3 unused;
            float3 a=movingVertex(b,f,j,unused);
            float3 z=movingVertex(b,f,j+1,unused);
            float3 c=movingVertex(b,f,j+2,unused);
            if(triangleCrosses(p,edge,a,z,c,b.margin+0.5*b.thickness)) return true;
        }
        return false;
    }
    if(center.d>length(edge)) return false;
    // Primitive fields are convex outside. Bracket their minimum along
    // the edge using the normal derivative, down to float precision.
    // A supporting plane separates both endpoints from the convex body.
    if(center.d>abs(dot(center.n,edge))) return false;
    // Clip boxes by their planes. Sampling the minimum can step
    // completely over a narrow solid. Keep the same separating-plane
    // tests above for links tangent to a shared corner.
    if(b.kind==1 && b.margin==0) {
        float3 halfSize=abs(f.scale)*float3(b.x,b.y,b.z);
        // Two incident planes can round a shared corner to opposite
        // sides of the same ray. Bound the local-coordinate error
        // before division, including directions parallel to a plane.
        halfSize+=4*1.1920929e-7*max(abs(p),halfSize);
        float enter=-1, leave=1;
        for(uint a=0;a<3;++a) {
            if(edge[a]==0) {
                if(abs(p[a])>halfSize[a]) return false;
            } else {
                float x=(-halfSize[a]-p[a])/edge[a], y=(halfSize[a]-p[a])/edge[a];
                enter=max(enter,min(x,y));
                leave=min(leave,max(x,y));
            }
        }
        return enter<=leave;
    }
    if(dot(center.n,edge)>0) edge=-edge;
    float lo=0, hi=1;
    float t=1;
    for(uint k=0;k<=24;++k) {
        Hit h=primitive(b,f,p+edge*t);
        if(h.d<=b.margin) return true;
        if(dot(h.n,edge)<0) lo=t;
        else hi=t;
        if(lo==hi) break;
        t=(lo+hi)*0.5;
    }
    return false;
}
// Manifold emits outward-wound convex hulls. In asset coordinates the
// intersection of their inward half spaces clips the dual edge exactly,
// including negative scales. Rounded margins still need edge distances.
bool hullCrosses(Body b, float3 p, float3 edge) {
    float lo=-1, hi=1;
    for(uint j=0;j<3*b.triangles;j+=3) {
        float3 a=read3(geometry,b.first+j);
        float3 n=cross(read3(geometry,b.first+j+1)-a,read3(geometry,b.first+j+2)-a);
        float d=dot(a-p,n), slope=dot(edge,n);
        if(slope>0) hi=min(hi,d/slope);
        else if(slope<0) lo=max(lo,d/slope);
        else if(d<0) return false;
        if(lo>hi) return false;
    }
    return true;
}
float3 localPoint(Body b,inout Frame f,float3 x) {
    float3 p=rotateQ(inverseQ(f.q),x-f.p);
    p=rotateQ(inverseQ(orientation(b)),p-shift(b)*f.scale);
    f.scale*=scaleOf(b);
    f.ds*=scaleOf(b);
    return p;
}
// The local box and sparse distance band bound rigid meshes at
// any sampled pose. Missing bricks alone do not imply empty space.
bool outsideMesh(Body b,Frame f,float3 p,float limit,out float upper) {
    upper=farAway;
    if(b.triangles==0 || f.left!=none || f.right!=none) return false;
    // The pivot need not be inside the mesh. Scale both ends so
    // mirrored instances still use the actual interval on each axis.
    float3 a=f.scale*float3(b.lowX,b.lowY,b.lowZ);
    float3 z=f.scale*float3(b.x,b.y,b.z);
    // Midpoint rounding can put a touching endpoint just outside.
    // Pad the tighter side within the original pivot-centred box.
    float3 extent=max(abs(a),abs(z));
    float3 pad=32*1.1920929e-7*max(abs(p),extent);
    float3 outside=max(abs(p)-extent,max(min(a,z)-p,p-max(a,z))-pad);
    if(any(outside>max(0.,limit)+b.margin+.5*b.thickness)) return true;
    return lowerBound(b,f,p,upper)-b.margin>limit;
}
// Traverse the swept bounds once. Only a body whose own motion changes
// needs extra poses. Both record streams are sorted by ID and fraction.
float pathDistance(Params c,uint i,Body b,float3 endPoint,float3 velocity,float limit) {
    uint k=findID(knotID,c.knots,b.id), j=firstSample(c,b.id);
    float dt=min(c.interval,(1.-c.frac)*c.seconds);
    float finish=min(1.,c.frac+dt/c.seconds);
    Params at=c;
    at.op=4;
    for(;;) {
        float t=finish;
        if(k<c.knots && all(knotID[k]==b.id)) t=min(t,knotF[k]);
        if(j<c.samples && all(samples[j].id==b.id)) t=min(t,samples[j].frac);
        if(t<finish) {
            if(k<c.knots && all(knotID[k]==b.id) && knotF[k]==t) k++;
            if(j<c.samples && all(samples[j].id==b.id) && samples[j].frac==t) j++;
            if(t<=c.frac) continue;
        }
        // Keep the recorded fraction exact at births and always test
        // the displaced endpoint even if time rounds to the start.
        at.frac=t;
        at.interval=t==finish ? dt : (t-c.frac)*c.seconds;
        Frame f=pose(at,i);
        if(any(f.q!=0)) {
            float3 x=endPoint;
            if(t<finish) x-=velocity*(dt-(t-c.frac)*c.seconds);
            float3 p=localPoint(b,f,x);
            float upper;
            if(!outsideMesh(b,f,p,limit,upper)) limit=min(limit,distanceAt(b,f,p,0,none,0,upper).d);
        }
        if(t==finish) return limit;
    }
}
float3 surfaceRate(Body b,Frame f,float3 parentRate,float3 localRate) {
    return rotateQ(f.q,shift(b)*parentRate+rotateQ(orientation(b),localRate));
}
float3 wallSpeed(Frame f,float3 point,float3 deformation) {
    return f.v+cross(f.w,point-f.p)+deformation;
}
float4 boxMoment(Body b,Frame f,float3 center,float h,float3 extent);
bool inReach(Params c,Bounds region,float3 x,float reach) {
    float3 low=float3(region.lo)*c.h;
    float3 high=float3(region.hi)*c.h;
    // Cover rounding in division by h, conversion to lattice coordinates
    // and multiplication back to world space, even beyond 2^24 voxels.
    float3 error=4.76837158203125e-7*max(abs(low),abs(high));
    float3 delta=max(low-x,x-high)-error;
    return region.flags!=0 && all(delta<=reach+max(0.,c.correctionReach));
}
uint nextBody(Params c,float3 x,float reach,inout uint node,inout uint width,inout uint first) {
    // Stackless left-first traversal. Empty suffixes of the last
    // level need no padding, the first leaf of each node is known.
    while(first<c.bodies) {
        Bounds region=boxes[node];
        bool visit=inReach(c,region,x,reach);
        if(visit && width>1) {
            node*=2;
            width/=2;
            continue;
        }
        uint i=first;
        first+=width;
        if(first<c.bodies) {
            while((node&1)!=0) { node/=2; width*=2; }
            node++;
        }
        if(visit) return i;
    }
    return none;
}
// Only the face quadrature needs a clip. Specialize at the call site
// so point, stencil and contact kernels never compile box integration.
Hit query<let facePatch : bool = false>(Params c, float3 x, float3 face, float limitD, uint skipBody=none, float3 skipNormal=0, uint skipCorner=none, float skipDepth=0, bool resample=false, float skipSpeed=0, float3 velocity=0, float3 patchExtent=0, float3 samplePoint=0, uint onlyBody=none, uint embedded=none) {
    Hit best=(Hit)0;
    best.d=limitD;
    bool patch=facePatch && c.scanIn!=0;
    uint crossing=none; uint2 crossingID=0;
    float crossingDistance=limitD;
    float3 crossingMotion=0;
    uint node=1, width=c.leaves, first=0;
    for(;;) {
        float reach=patch ? limitD : (any(face!=0) ? length(face) : max(0.0f,best.d));
        if(resample) reach+=length(velocity)*c.interval;
        uint i=nextBody(c,x,reach,node,width,first);
        if(i==none) break;
        if(i==embedded || (facePatch && onlyBody!=none && i!=onlyBody)) continue;
        Body b=bodies[i];
        if(i==skipBody && b.triangles==0) continue;
        uint2 filter=uint2(c.emitterLo,c.emitterHi);
        if(any(filter!=0) ? any(b.id!=filter) : (b.boundsAndFlags&2)!=0) continue;
        if(resample) {
            best.d=pathDistance(c,i,b,x,velocity,best.d);
            continue;
        }
        Frame f=frames[i];
        if(all(f.q==0)) continue;
        float3 parentRate=f.ds;
        float3 p=localPoint(b,f,x);
        float upper;
        if(outsideMesh(b,f,p,patch ? reach:min(best.d,any(face!=0)?reach:farAway),upper)) continue;
        // Uncached force integration repeats the coverage query.
        bool pressureNode=(c.op==6 || c.op==7) && c.scanIn!=0 && !any(face!=0);
        bool facets=(patch || pressureNode) && hasComponents(b);
        bool segment=patch ? (!facets && sheet(b,f,b.boundary,c.spacing,true)) : any(face!=0);
        float3 edge=0;
        bool hull=segment && b.kind==5 && b.margin==0 && all(f.scale!=0);
        if(segment || facets) {
            edge=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),face));
            if(hull) {
                if(!hullCrosses(b,p/f.scale,edge/f.scale)) continue;
                // Segment visibility only needs an intersection. Neither
                // wall speed nor the nearest triangle affects the mask.
                if(c.op==11 || c.op==12) { best.d=0; return best; }
            }
        }
        float3 exclude=i==skipBody ? rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),skipNormal)):0;
        bool shell=patch && segment && b.triangles>0;
        Hit h;
        if(shell) {
            h=mesh(b,f,p,0,none,0,edge);
            if(h.d==farAway) continue;
            h.d-=b.margin;
        } else if(facets) {
            h=mesh(b,f,p,0,none,0,0,edge,c.spacing);
            if(h.d==farAway) continue;
            h.d-=b.margin;
            if(patch && sheet(b,f,componentKey(b,h.corner),c.spacing,true)) { segment=true; shell=true; }
        } else h=distanceAt(b,f,p,exclude,i==skipBody ? skipCorner:none,skipDepth,upper);
        // The coverage centre only asks whether any solid is in reach.
        if(c.op==6 && !patch && !segment && h.d<limitD && limitD>.5*c.spacing) return h;
        if(segment && !hull && !shell && !crosses(b,f,p,edge,h)) continue;
        if(segment && (c.op==11 || c.op==12)) return h;
        float3 deformation=surfaceRate(b,f,parentRate,h.v);
        // A closer partial volume cannot reopen a crossed sheet.
        if(patch && segment && (h.d<crossingDistance ||
           (h.d==crossingDistance && crossing!=none && lessID(b.id,crossingID)))) {
            crossing=i; crossingID=b.id;
            crossingDistance=h.d;
            crossingMotion=deformation;
        }
        h.n=rotateQ(f.q,rotateQ(orientation(b),h.n));
        if(h.d>best.d || (h.d==best.d && any(best.id!=0) && !lessID(b.id,best.id))) continue;
        // The spherical search bound encloses more than the rectangular
        // patch. Reject empty clips before allowing a candidate to hide
        // another solid. Preserve the lattice coordinates for thin cuts.
        if(patch && !segment && h.d>-limitD) {
            if(b.kind==1 && b.margin==0) {
                h.moment=boxMoment(b,frames[i],samplePoint,c.spacing,patchExtent);
                if(h.moment.w<=endpointPadding(abs(samplePoint)+.5)) continue;
            } else {
                if(h.d/c.spacing>=dot(abs(h.n),patchExtent)-endpointPadding(abs(samplePoint)+.5)) continue;
                if(b.kind==1) {
                    // At a rounded corner the tangent plane can cross
                    // a disjoint patch. Bound the closest approach by
                    // enclosing the patch in the box's local axes.
                    float4 inv=inverseQ(mulQ(f.q,orientation(b)));
                    float3 radius=0;
                    for(uint a=0;a<3;a++)
                        radius+=abs(rotateQ(inv,basis(a)))*patchExtent[a];
                    float3 gap=abs(p)-abs(f.scale)*float3(b.x,b.y,b.z)-radius*c.spacing;
                    if(length(max(gap,0.))>=b.margin) continue;
                }
            }
        }
        h.id=b.id; h.owner=i;
        float3 wall=x-h.n*h.d;
        // On a liquid patch the rigid twist is applied after the
        // geometry lookup. Deformation belongs to the frozen pose.
        h.v=patch ? deformation : wallSpeed(f,wall,deformation);
        // The same stationary face can be present as both a closed
        // side and a collision box. Counting it twice hides the next
        // independent constraint. Skip duplicates in either query order.
        if(skipBody!=none && skipBody>=c.bodies && all(abs(skipNormal-h.n)<1.e-6) &&
           abs(h.d-skipDepth)<=c.spacing*endpointPadding(x/c.spacing) && dot(h.v,h.n)==0) continue;
        best=h;
    }
    float bodyDistance=best.d;
    // Standalone domains can specify closed sides without exporting
    // box colliders. Include these planes in the same nearest-distance
    // query as the solid geometry, including every release candidate.
    if(c.closed!=0 && (c.op==10 || c.op==11)) {
        float3 lo=x-float3(c.lowX,c.lowY,c.lowZ);
        float3 hi=float3(c.highX,c.highY,c.highZ)-x;
        for(uint side=0;side<6;side++) {
            if((c.closed&(1u<<side))==0) continue;
            uint a=side/2;
            float sign=(side&1)!=0 ? -1. : 1.;
            float d=sign>0 ? lo[a]:hi[a];
            if(any(face!=0)) {
                if(d<=abs(face[a])) { best.d=0; return best; }
            } else if(d<best.d) {
                float3 axis=0;
                axis[a]=sign;
                if(skipSpeed==0 && all(abs(axis-skipNormal)<1.e-6) &&
                   abs(d-skipDepth)<=c.spacing*endpointPadding(x/c.spacing)) continue;
                best=(Hit)0;
                best.n[a]=sign;
                best.d=d;
                best.owner=c.bodies+side;
            }
        }
    }
    best.bodyDistance=bodyDistance;
    best.crossing=crossing;
    best.crossingMotion=crossingMotion;
    return best;
}
void stencilQuery(Params c, uint i) {
    float3 p=asfloat(int3(inputData[8*i],inputData[8*i+1],inputData[8*i+2]));
    float pad=8.*1.1920929e-7*(c.spacing+max(abs(p.x),max(abs(p.y),abs(p.z))));
    float reach=1.733*c.spacing+pad;
    Hit nearest=query(c,p,0,reach);
    uint mask=0;
    // Visit each swept body once for all 32 links. A link is at most
    // sqrt(3) cells long, with padding and midpoint roundoff at both ends.
    uint node=1,width=c.leaves,first=0;
    while(nearest.d<reach && mask!=0xffffffffu) {
        uint id=nextBody(c,p,reach+4*pad,node,width,first);
        if(id==none) break;
        Body b=bodies[id];
        Frame pose=frames[id];
        if((b.boundsAndFlags&2)!=0 || all(pose.q==0)) continue;
        Bounds region=boxes[c.leaves+id];
        for(uint a=0;a<4;++a) {
            float3 shift=0;
            if(a<3) shift[a]=.5;
            float3 base=floor(p/c.spacing+shift)-shift;
            for(uint k=0;k<8;++k) {
                uint bit=1u<<(8*a+k);
                if((mask&bit)!=0) continue;
                float3 x=(base+float3(k&1,(k>>1)&1,k>>2))*c.spacing;
                float3 edge=.5*(x-p);
                if(length(x-p)+pad<nearest.d) continue;
                // Extend both ends for rounding at wall corners.
                float3 span=edge*(1+pad/max(length(edge),pad));
                if(all(span==0)) { mask|=bit; continue; }
                float3 center=p+edge;
                if(!inReach(c,region,center,length(span))) continue;
                Frame f=pose;
                float3 local=localPoint(b,f,center);
                float upper;
                if(outsideMesh(b,f,local,length(span),upper)) continue;
                float3 ray=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),span));
                if(b.kind==5 && b.margin==0 && all(f.scale!=0)) {
                    if(hullCrosses(b,local/f.scale,ray/f.scale)) mask|=bit;
                    continue;
                }
                // Only a fixed mesh is guaranteed to have all its
                // seams closed between an exterior start and the midpoint.
                Hit h=(Hit)0;
                if(nearest.d>pad && b.triangles!=0 && f.left==none && f.right==none) h.d=length(ray);
                else h=distanceAt(b,f,local,0,none,0,upper);
                if(h.d<farAway && crosses(b,f,local,ray,h)) mask|=bit;
            }
        }
    }
    resultD[i]=mask;
}
// A feasible centre must have a feasible velocity over the same
// sweep sample. A closing wedge can have an instantaneous intersection
// far beyond the region sampled by the contact trajectory.
bool contactSet(Params c,float3 p,out Hit h,out Hit m,out Hit l) {
    float eps=c.spacing*sqrt(1.1920929e-7);
    float reach=c.spacing+eps;
    h=query(c,p,0,reach);
    m=l=(Hit)0;
    if(h.d<c.spacing*(1.-endpointPadding(p/c.spacing))) return false;
    if(any(h.n!=0)) m=query(c,p,0,reach,h.owner,h.n,h.corner,h.d,false,dot(h.n,h.v));
    if(any(m.n!=0)) {
        // Probe away from the pair to expose a third face even on a
        // single shell. Recheck its separation at the original centre.
        float3 step=4.*eps*(h.n+m.n);
        Hit face=query(c,p+step,0,reach+length(step));
        if(abs(dot(face.n,cross(h.n,m.n)))>1.e-4 &&
           face.d-dot(step,face.n)<=reach) l=face;
    } else if(c.op!=11) return true;
    float3 v=constrainedVelocity(0,h.n,h.v,m.n,m.v,l.n,dot(l.n,l.v));
    float tolerance=endpointPadding(v)*(1.+length(v));
    // At the endpoint there is no future pose to sample. The
    // intersection still has to be reachable over the incoming
    // sample, or a closing wedge can launch a marker along its edge.
    if(length(v)*max(c.elapsed,c.interval)>c.spacing || dot(v-h.v,h.n)<-tolerance ||
       dot(v-m.v,m.n)<-tolerance || dot(v-l.v,l.n)<-tolerance) return false;
    // Three independent planes pin a point. A fourth wall can close
    // the remaining exit. Check the next sampled pose here and
    // along every release path, including the other walls' travel.
    // At the final pose there is no remaining travel. Do not close
    // a valid exit by extrapolating the press beyond the supplied sweep.
    float remaining=min(c.interval,(1.-c.frac)*c.seconds);
    if((any(l.n!=0) || c.op==11) && remaining>0) {
        Hit check=query(c,p+remaining*v,0,c.spacing,none,0,none,0,true,0,v);
        if(check.d<c.spacing-eps) return false;
    }
    return true;
}
// Trace a path for the centre through the physical gap. A clearance
// radius need not fit until the exit, but no segment may cross a solid.
// Clip each trial step against all walls so a sloping shard or a third
// face can turn the path instead of terminating a straight ray.
Hit gapQuery(Params c,float3 x,float3 edge,float reach,uint embedded) {
    return query(c,x,edge,reach,none,0,none,0,false,0,0,0,0,none,embedded);
}
bool gapPoint(Params c,inout float3 p,uint embedded,float3 origin,float3 normal) {
    // A positive gap is traversable even if narrower than the
    // padding used to step out of an exact contact.
    float pad=c.spacing*endpointPadding(p/c.spacing);
    for(uint j=0;j<8;j++) {
        if(embedded!=none) p+=normal*max(0.,-dot(p-origin,normal));
        Hit wall=gapQuery(c,p,0,pad,embedded);
        if(wall.d>0) return true;
        // Round the contact step in the normal direction. At large
        // offsets the lattice tolerance can be less than a world ULP.
        float3 corrected=p+(pad-wall.d)*wall.n;
        if(all(corrected==p)) {
            float3 a=abs(wall.n);
            uint k=a.x>=max(a.y,a.z) ? 0 : a.y>=a.z ? 1:2;
            uint step=(p[k]<0)==(wall.n[k]<0) ? 1u:0xffffffffu;
            corrected[k]=asfloat(asuint(p[k])+step);
        }
        p=corrected;
    }
    return false;
}
// Eight independent clearance rays per trapped marker. Reduce by
// distance first and then direction, exactly as in the serial search.
// Only the winning lane publishes the contact manifold.
groupshared uint nearestExit[8];
// A share is five words. The high bits of the first word distinguish
// a marker refund, a link between receivers and a prescribed wrench.
// Keep the layout in step with liquid::ContactShare.
void contactShare(Params c,uint key,uint receiver,float3 value) {
    uint index;
    InterlockedAdd(resultV[24*c.localCount],1u,index);
    if(index<c.capacity) {
        uint slot=32*c.localCount+4+36*c.scanOut+5*index;
        resultV[slot]=key;
        resultV[slot+1]=receiver;
        for(uint k=0;k<3;++k) resultV[slot+2+k]=asuint(value[k]);
    }
}
uint mobileOwner(Params c,Hit hit) {
    if(c.capacity==0 || hit.owner>=c.bodies) return none;
    uint receiver=bodies[hit.owner].receiver;
    return resultV[24*c.localCount+4+8*receiver]!=0 ? receiver : none;
}
void contactReaction(Params c,uint marker,Hit hit,float3 point,float magnitude,float3 x,bool corrected,
                     uint group,inout float3 share) {
    if(magnitude==0 || hit.owner>=c.bodies) return;
    uint receiver=bodies[hit.owner].receiver;
    uint base=24*receiver;
    Frame frame=frames[hit.owner];
    float3 offset=asfloat(uint3(resultV[base+13],resultV[base+14],resultV[base+15]));
    float3 arm=point-frame.p-rotateQ(frame.q,frame.scale*offset);
    float3 load=hit.n*magnitude;
    if(c.capacity!=0) {
        uint count=24*c.localCount;
        uint state=count+4+8*receiver;
        if(resultV[state]!=0) {
            float3 initial=asfloat(uint3(resultV[state+1],resultV[state+2],resultV[state+3]));
            float4 q=asfloat(uint4(resultV[state+4],resultV[state+5],resultV[state+6],resultV[state+7]));
            // Return the moment relative to the group's original arm.
            // The host response adds that arm exactly once.
            arm+=rotateQ(frame.q,rotateQ(inverseQ(q),initial))-initial;
            // A slow particle can cross the clearance skin just after
            // the previous query. Bin the wrench at that crossing, not
            // at the next sampled pose. Times are local to this drift.
            uint drifts=resultV[count+1];
            if(drifts!=0 && c.seconds>0) {
                // A corner can touch several walls within one segment.
                // Each accepted plane has its own crossing. An escape
                // search can reach a new pocket with no such segment.
                float3 drift=asfloat(uint3(queryData[3*marker],queryData[3*marker+1],queryData[3*marker+2]));
                float depth=c.spacing-hit.d;
                float3 normal=hit.n, motion=hit.v;
                if(corrected && c.op==10 && c.elapsed>0) {
                    // The push from a different wall may be the only
                    // reason we touched this one. Observe the incident
                    // point on the same feature before dating the hit.
                    Body body=bodies[hit.owner];
                    float3 parentRate=frame.ds;
                    float3 local=localPoint(body,frame,x);
                    Hit raw=distanceAt(body,frame,local,0,none,0);
                    normal=rotateQ(frame.q,rotateQ(orientation(body),raw.n));
                    // A tangential push can cross a tessellation seam
                    // without changing the supporting contact plane.
                    bool samePlane=length(normal-hit.n)<1.e-5 &&
                        abs(raw.d+dot(point-x,normal)-hit.d)<1.e-5*c.spacing;
                    // The plane can also contain disconnected panels.
                    // A correction across a gap starts a new contact.
                    bool same=raw.corner==hit.corner || (samePlane && body.triangles!=0 &&
                        componentIndex(componentKey(body,raw.corner))==componentIndex(componentKey(body,hit.corner)));
                    depth=same && dot(normal,hit.n)>0 ? c.spacing-raw.d : 0.;
                    motion=wallSpeed(frame,x-raw.d*normal,surfaceRate(body,frame,parentRate,raw.v));
                }
                float closing=dot(motion-drift,normal);
                float after=c.op==10 && closing>0 ? depth/closing : 0.;
                float fraction=c.frac-clamp(after,0.,c.elapsed)/c.seconds;
                float t=saturate(fraction*float(resultV[count+2])-float(resultV[count+3]))*drifts;
                uint j=uint(max(0.,ceil(t)-1.));
                uint row=(resultV[state]-1)*drifts+j;
                uint dst=32*c.localCount+4+36*row;
                float3 turn=cross(arm,load);
                for(uint a=0;a<3;++a) {
                    accumulateImpulse(dst+2*a,load[a],dst+24+a);
                    accumulateImpulse(dst+6+2*a,turn[a],dst+27+a);
                    accumulateImpulse(dst+12+2*a,(t-j)*load[a],dst+30+a);
                    accumulateImpulse(dst+18+2*a,(t-j)*turn[a],dst+33+a);
                }
            }
            if(group==none) contactShare(c,marker,receiver,load);
            else if(receiver!=group) contactShare(c,0x40000000u|receiver,group,0);
            else {
                contactShare(c,marker,group,share);
                share=0;
            }
        } else if(group!=none) {
            // Only this load on the prescribed wall takes the group's
            // fraction. Other markers may touch a different free body.
            contactShare(c,0x80000000u|receiver,group,load);
            contactShare(c,0xc0000000u|receiver,group,cross(arm,load));
        }
    }
    float3 torque=cross(arm,load);
    for(uint a=0;a<3;a++) {
        accumulateImpulse(base+2*a,load[a],base+16+a);
        accumulateImpulse(base+6+2*a,torque[a],base+19+a);
    }
    accumulateImpulse(24*(group==none ? receiver:group)+22,-dot(load,hit.v));
}
void projectQuery(Params c,uint i,uint lane,bool valid) {
    uint row=lane/8, direction=lane%8;
    uint choice=direction;
    if(c.op==11) {
        if(direction==0) nearestExit[row]=none;
        GroupMemoryBarrierWithGroupSync();
    }
    float3 x=asfloat(int3(inputData[3*i],inputData[3*i+1],inputData[3*i+2]));
    float radius=c.spacing;
    // Padding joins both barriers without spending another marker's
    // triangle budget on the last real row.
    Hit h=(Hit)0;
    float skin=radius*(1.+endpointPadding(x/radius));
    // At the last marker sample retain clearance out to the neighbour
    // search radius. Only the original skin can create a contact.
    float reach=c.op==10 && c.interval==0 && c.markerMass>=0 ? max(skin,5*radius):skin;
    if(valid) h=query(c,x,0,reach);
    Hit other=(Hit)0, third=(Hit)0;
    float3 delta=0;
    float after=0;
    bool corrected=false;
    if(c.op==10) {
        // At an inlet endpoint the host checks closed planes along
        // the actual refill. Still reject shifts after a projection.
        resultD[10*c.stride+i]=asuint(c.scanIn==2 && h.d>=radius ? h.bodyDistance:h.d);
        if(h.d>skin) h=(Hit)0;
        if(c.markerMass>=0) {
            // A buried nozzle rejects this packet before it enters.
            // Neither rejected nor drained rows need a clearance exit.
            if((c.scanIn==1 && h.d<0) || asfloat(sums[4*i+1].y)==0) return;
        }
    }
    if(any(h.n!=0)) {
        float depth=max(0.,radius-h.d);
        float3 q=x+depth*h.n;
        other=query(c,q,0,radius*(1.+sqrt(1.1920929e-7)),h.owner,h.n,h.corner,h.d+depth,false,dot(h.n,h.v));
        float3 travel=asfloat(uint3(queryData[3*i],queryData[3*i+1],queryData[3*i+2]));
        float closing=dot(h.v-travel,h.n), second=dot(other.v-travel,other.n);
        if(closing>0) after=depth/closing;
        if(second>0) after=max(after,(radius-other.d+depth*dot(h.n,other.n))/second);
        delta=q-x;
        if(any(other.n!=0)) {
            // Recheck the whole union after each correction. Only the
            // squeezed rows search along the layer towards a free edge.
            float3 path=0;
            float3 seed=x;
            // Search along the edge shared by the two supports. A
            // world-axis spoke can point into both sides of a wedge.
            float3 edgeDirection=cross(h.n,other.n);
            if(dot(edgeDirection,edgeDirection)<1.1920929e-7)
                edgeDirection=cross(h.n,abs(h.n.z)<.75 ? float3(0,0,1) : float3(0,1,0));
            float3 u=normalize(edgeDirection);
            // Travel down the bisector of an opening wedge. The
            // tangent to just one wall can stay in contact for the
            // entire ray even as the clearance in the middle grows.
            float3 v=h.n+other.n;
            v=dot(v,v)>1.1920929e-7 ? normalize(v):cross(h.n,u);
            uint embedded=none;
            bool active=true, inside=false;
            if(c.op==11) {
                // The actual rigid contact step can leave the centre
                // inside a convex wall at the next sampled pose. Trace
                // along its supporting plane through the initial centre.
                // No segment may increase that overlap or cross any
                // other solid. The exit must clear the full union.
                if(h.d<0 && h.owner<c.bodies && bodies[h.owner].kind<=5)
                    embedded=h.owner;
                active=gapPoint(c,seed,embedded,x,h.n);
                inside=embedded!=none;
                // Move towards the middle of the slit only within the
                // free ball about this centre. The midpoint can be on
                // the far side of a third wall.
                float3 toward=q+.5*(radius-other.d)*other.n-seed;
                float distance=length(toward);
                if(distance>0 && embedded==none) {
                    float free=query(c,seed,0,2.*distance).d;
                    seed+=toward*saturate(.5*free/distance);
                }
            }
            bool accepted=false;
            for(uint k=0;k<=(c.op==10 ? 0 : 64) && active && !accepted;k++) {
                if(c.op==11) {
                    if(k==0) continue;
                    uint best;
                    InterlockedAdd(nearestExit[row],0u,best);
                    if(best<8*k+direction) break;
                }
                uint dir=c.op==10 ? 0:direction;
                float3 at=q;
                if(k!=0) {
                    float3 axis=dir<2 ? u : dir<4 ? v : normalize(u+(dir<6 ? v : -v));
                    float3 ray=axis*((dir&1)!=0 ? -radius:radius);
                    float3 prev=k==1 ? seed : path;
                    at=prev+ray;
                    uint owner=inside ? embedded:none;
                    bool open=gapPoint(c,at,owner,x,h.n);
                    float3 segment=.5*(at-prev);
                    if(!open || dot(segment,ray)<=0 ||
                       gapQuery(c,prev+segment,segment,farAway,owner).d<farAway) {
                        break;
                    }
                    path=at;
                    // Once a ray emerges, the entire wall is an
                    // obstacle again, including on its final push.
                    if(owner!=none && query(c,at,0,radius).d>0) inside=false;
                }
                Hit wall=k==0 ? other : query(c,at,0,radius);
                for(uint j=0;j<8;j++) {
                    // Sequential pushes at an obtuse corner can
                    // separate from the first wall and lose its
                    // normal impulse. Solve both supporting planes
                    // together before rechecking curved features.
                    if(k==0 && j==0 && dot(h.n,wall.n)>=0)
                        at=projectPair(x,h.n,q,wall.n,q+(radius-wall.d)*wall.n);
                    else at+=wall.n*max(0.,radius-wall.d);
                    Hit a,b,d;
                    if(contactSet(c,at,a,b,d)) {
                        // A second push must not eject an embedded
                        // centre through the far side of its wall.
                        if(k==0 && h.d<0 && dot(at-x,h.n)<0) break;
                        // The final radius correction must stay in
                        // the same pocket as the traced centre.
                        if(k!=0) {
                            float3 edge=.5*(at-path);
                            uint owner=inside ? embedded:none;
                            if(owner!=none && dot(at-x,h.n)<0) break;
                            if(any(edge!=0) && gapQuery(c,at-edge,edge,farAway,owner).d<farAway) break;
                        }
                        corrected=true;
                        h=a; other=b; third=d;
                        delta=at-x;
                        accepted=true;
                        choice=8*k+dir;
                        if(c.op==11) InterlockedMin(nearestExit[row],choice);
                        break;
                    }
                    if(a.d>=radius || dot(wall.n,a.n)<-.9999) break;
                    wall=a;
                }
            }
            if(!accepted) {
                if(c.op==10) {
                    uint row;
                    InterlockedAdd(resultD[11*c.stride],1u,row);
                    resultD[11*c.stride+1+row]=i;
                    return;
                }
                choice=none;
            }
        }
    }
    if(c.op==11) {
        if(choice<8) InterlockedMin(nearestExit[row],choice);
        GroupMemoryBarrierWithGroupSync();
        if(!valid) return;
        if(choice==none || choice!=nearestExit[row]) {
            if(direction==0 && nearestExit[row]==none) InterlockedOr(resultD[11*c.stride],0x80000000u);
            return;
        }
    }
    // Only the accepted exit has both the contact set and its owners.
    // The liquid transport pass still projects drift, which carries no mass.
    if(c.markerMass>=0 && (any(h.n!=0) || any(delta!=0))) {
        float weight=asfloat(sums[4*i+1].y);
        if(weight!=0) {
            float3 velocity=asfloat(uint3(sums[4*i+2],sums[4*i+3].x));
            float3 incident=velocity, dv;
            velocity=constrainedVelocity(velocity,h.n,h.v,other.n,other.v,
                                         third.n,dot(third.n,third.v),dv);
            sums[4*i+2]=asuint(velocity.xy);
            sums[4*i+3].x=asuint(velocity.z);
            if(weight>0 && c.markerMass>0) {
                float3 j=-weight*c.markerMass*dv;
                // Three active planes can have at most one coupled
                // set. Orthogonal normals do independent work. Subtract
                // them from the net impulse before sharing recoil.
                bool ab=j.x!=0 && j.y!=0 && abs(dot(h.n,other.n))>1.e-6;
                bool ac=j.x!=0 && j.z!=0 && abs(dot(h.n,third.n))>1.e-6;
                bool bc=j.y!=0 && j.z!=0 && abs(dot(other.n,third.n))>1.e-6;
                bool3 linked=bool3(ab||ac,ab||bc,ac||bc);
                uint group=none;
                float3 share=weight*c.markerMass*(incident-velocity);
                if(ab || ac || bc) {
                    if(linked.x) group=mobileOwner(c,h); else share-=h.n*j.x;
                    if(linked.y) group=min(group,mobileOwner(c,other)); else share-=other.n*j.y;
                    if(linked.z) group=min(group,mobileOwner(c,third)); else share-=third.n*j.z;
                }
                contactReaction(c,i,h,x+delta,j.x,x,corrected,linked.x ? group:none,share);
                contactReaction(c,i,other,x+delta,j.y,x,corrected,linked.y ? group:none,share);
                contactReaction(c,i,third,x+delta,j.z,x,corrected,linked.z ? group:none,share);
            }
        }
    }
    resultD[9*c.stride+i]=asuint(after);
    uint t=3*c.stride+4*i;
    resultN[t+3]=asuint(dot(third.n,third.v));
    for(uint a=0;a<3;++a) {
        resultD[3*i+a]=asuint(delta[a]);
        resultD[3*(c.stride+i)+a]=asuint(other.n[a]);
        resultD[3*(2*c.stride+i)+a]=asuint(other.v[a]);
        resultN[t+a]=asuint(third.n[a]);
        resultN[3*i+a]=asuint(h.n[a]);
        resultID[3*i+a]=asuint(h.v[a]);
    }
}
void pointQuery(Params c, uint i) {
    uint j=i-c.pageBase;
    float3 x=asfloat(int3(inputData[3*(i-c.offset)],inputData[3*(i-c.offset)+1],inputData[3*(i-c.offset)+2]));
    Hit h=query(c,x,0,c.spacing);
    resultD[i-c.stride]=asuint(h.d);
    bool flow=(c.emitterLo|c.emitterHi)!=0;
    uint k=(flow ? 3 : 2)*(i-c.scanIn);
    resultID[k]=h.id.x;
    resultID[k+1]=h.id.y;
    if(flow) {
        float value=1;
        if(c.corners!=0 && any(h.id!=0) && h.corner+2<c.corners) {
            // Point queries do not need the face directory. Binding 23
            // carries scalar weights for the queried mesh's corners.
            value=0;
            for(uint a=0;a<3;++a) value+=h.weights[a]*asfloat(queryData[h.corner+a]);
        }
        resultID[k+2]=asuint(value);
    }
    for(uint a=0;a<3;++a) {
        resultN[3*j+a]=asuint(h.n[a]);
        resultV[3*j+a]=asuint(h.v[a]);
    }
}
float2 gasAt(int3 x, bool thermal);
bool faceCenter(Params c, uint i, out float3 p, out uint axis, out uint j) {
    uint row=c.offset+i/1728;
    uint slot=i%1728;
    j=(row-c.pageBase)*1728+slot;
    p=0; axis=0;

    if(row>=queryData[0]) return false;
    p=float3(inputData[3*row],inputData[3*row+1],inputData[3*row+2]);
    axis=slot/512;
    if(slot<1536) {
        p+=float3(unpack(slot))-0.5*basis(axis);
    } else {
        axis=(slot-1536)/64;
        int3 other=int3(p);
        if(other[axis]<2147483640) {
            other[axis]+=8;
            if(tile_row(other,inputData,lookup,queryData[1])!=none) return false;
        }
        p[axis]+=7.5;
        p[axis==0?1:0]+=slot%8;
        p[axis==2?1:2]+=(slot/8)%8;
    }
    if(c.op==7) {
        if(resultID[j]==0) return false;
        // Equal pressures cancel exactly, including on a moving sheet.
        int3 right=int3(round(p+.5*basis(axis)));
        float2 a=gasAt(right-int3(basis(axis)),c.corners!=0);
        float2 b=gasAt(right,c.corners!=0);
        if(c.scanOut!=0 && slot<1536 && (resultN[4*j+1]!=0 || resultN[4*j+3]!=0)) return true;
        return a.x!=b.x || max(a.y,b.y)>=623.;
    }
    if(c.localCount!=0 && c.capacity==0) return resultD[j]!=0;
    float reach=(c.scanIn!=0 ? .867 : .75)*c.spacing;
    return query(c,p*c.spacing,0,reach).d<reach;
}

// Signed fixed point. Propagate carries (or borrows) at each word,
// independent of atomic ordering. Liquid impulses and gas work use
// 64 fractional bits without changing the whole-number range.
void accumulateImpulse(uint slot, float x, uint fineSlot=none) {
    if(x==0) return;
    bool negative=x<0;
    float scaled=frac(abs(x))*4294967296.;
    uint low=uint(round(scaled)), old;
    if(fineSlot!=none) {
        low=uint(scaled);
        uint fine=uint(round(frac(scaled)*4294967296.));
        if(fine!=0) {
            InterlockedAdd(resultV[fineSlot],negative ? 0u-fine:fine,old);
            // A float with a fractional part has fewer than 24
            // integer bits, so this carry fits in the middle word.
            low+=uint(negative ? old<fine:old+fine<old);
        }
    }
    uint high=uint(abs(x));
    if(low!=0) {
        InterlockedAdd(resultV[slot],negative ? 0u-low:low,old);
        high+=uint(negative ? old<low:old+low<old);
    }
    if(high!=0) InterlockedAdd(resultV[slot+1],negative ? 0u-high:high);
}
// Pose has already run. Its three position slots now hold projected flux.
// Whole-face projected velocity on either side of the adjacent cell.
float incident(int3 x, uint row, uint axis, bool high) {
    if(row==none) return 0;
    uint2 slot=uint2(row,negative_face(axis,cell(x)));
    if(high) {
        int3 y=x+int3(basis(axis));
        uint next=tile_row(tile_origin(y),inputData,lookup,queryData[1]);
        slot=positive_face(row,axis,cell(x),next);
    }
    uint i=1728*slot.x+slot.y;
    const uint n=(268435456/6912)*1728;
    if(i<n) return startP[i];
    if(i<2*n) return endP[i-n];
    return knotP[i-2*n];
}
float2 gasAt(int3 x, bool thermal) {
    uint row=tile_row(tile_origin(x),inputData,lookup,queryData[1]);
    if(row==none) return 0;
    uint i=512*row+cell(x);
    return float2(asfloat(resultD[i]),thermal ? asfloat(resultN[i]) : 0.);
}
// Intersect an oriented box with a rectangular piece of a MAC dual
// cell. Each clipped polygon bounds signed tetrahedra with the origin.
// A tetrahedron contributes volume and its centroid times that volume.
float4 boxMoment(Body b,Frame f,float3 center,float h,float3 extent) {
    float4 q=mulQ(f.q,orientation(b));
    float3 offset=(f.p+rotateQ(f.q,shift(b)*f.scale))/h-center;
    float3 size=abs(f.scale*scaleOf(b))*float3(b.x,b.y,b.z)/h;
    // For aligned boxes the clipped polyhedron is itself a box.
    if(all(q.xyz==0)) {
        float3 lo=max(-extent,offset-size);
        float3 hi=min(extent,offset+size);
        float3 span=max(0.,(hi-lo)/(2.*extent));
        return float4(.5*(lo+hi),1)*span.x*span.y*span.z;
    }
    float4 sum=0;
    float eps=endpointPadding(center);
    for(uint side=0;side<12;side++) {
        bool local=side>=6;
        uint a=(side/2)%3;
        float sign=(side&1)!=0 ? 1.:-1.;
        float3 radius=local ? size:extent;
        float3 normal=basis(a)*sign;
        float3 origin=normal*radius[a];
        float3 u=radius*basis((a+1)%3), v=radius*basis((a+2)%3)*sign;
        if(local) {
            origin=rotateQ(q,origin)+offset;
            normal=rotateQ(q,normal);
            if(abs(dot(origin,normal))>dot(abs(normal),extent)+eps) continue;
            u=rotateQ(q,u);
            v=rotateQ(q,v);
        }
        float3 vertices[10];
        vertices[0]=origin-u-v;
        vertices[1]=origin+u-v;
        vertices[2]=origin+u+v;
        vertices[3]=origin-u+v;
        uint count=4;
        for(uint j=0;j<6 && count>=3;j++) {
            uint axis=j/2;
            float3 n=basis(axis)*((j&1)!=0 ? 1.:-1.);
            float limit=extent[axis];
            if(!local) {
                n=rotateQ(q,n);
                limit=size[axis]+dot(offset,n);
            } else if(dot(n,normal)>1.-1.e-7 && abs(dot(n,origin)-limit)<eps) {
                // Coincident planes belong to the dual cell.
                count=0;
                break;
            }
            float3 clipped[10];
            uint written=0;
            float3 last=vertices[count-1];
            float d=dot(n,last)-limit;
            for(uint k=0;k<count;k++) {
                float3 next=vertices[k];
                float e=dot(n,next)-limit;
                if((d>0)!=(e>0)) clipped[written++]=lerp(last,next,d/(d-e));
                if(e<=0) clipped[written++]=next;
                last=next; d=e;
            }
            count=written;
            for(uint k=0;k<count;k++) vertices[k]=clipped[k];
        }
        for(uint k=2;k<count;k++) {
            float3 x=vertices[0],y=vertices[k-1],z=vertices[k];
            sum+=dot(x,cross(y,z))*float4((x+y+z)*.25,1);
        }
    }
    return sum/(48.*extent.x*extent.y*extent.z);
}
bool coversSlab(uint owner,float3 center,float3 delta,float3 extent,float h,float pad);

// If a shared edge ends inside the dual, liquid can turn the corner
// unless a third solid closes one wedge over the remaining span.
bool cappedEnd(Params c,float3 center,uint axis,uint b,uint k,float3 side,
               float3 offset,float end,float dir,float pad) {
    offset[k]=dir*end;
    for(int sign=-1;sign<=1;sign+=2) {
        float3 diagonal=sign*(side[axis]*basis(axis)-side[b]*basis(b));
        // Reach from the common corner to the far faces of this
        // dual. Probe in the fluid quadrant, away from either wall.
        float3 extent=max(4.*pad,.5-diagonal*offset);
        float3 delta=diagonal*extent;
        delta[k]=dir*(.5-end);
        float3 middle=offset+.5*delta;
        Hit cap=query(c,(center+middle)*c.spacing,0,0.);
        if(cap.d<0 && coversSlab(cap.owner,center,middle,.5*abs(delta),c.spacing,pad)) return true;
    }
    return false;
}

// Two aligned boxes touching along an edge leave opposite fluid
// wedges. A single pressure sample cannot connect them. Find the
// shared edge in face-local coordinates and clip the link against
// the bisector through the two solid quadrants. Either endpoint on
// the bisector counts, just as for a sheet in linkSeal.
uint edgeCap(Params c,float3 center,uint axis,uint first,float pad) {
    Body a=bodies[first];
    Frame fa=frames[first];
    if(a.triangles!=0 || a.kind!=1 || a.margin!=0 || any(mulQ(fa.q,orientation(a)).xyz!=0)) return none;
    float h=c.spacing;
    float3 p=(fa.p+rotateQ(fa.q,shift(a)*fa.scale))/h-center;
    float3 ra=abs(fa.scale*scaleOf(a))*float3(a.x,a.y,a.z)/h;
    float3 d=abs(p)-ra;
    if(abs(d[axis])>1.+pad) return none;
    float3 side=-sign(p);
    float3 offset=p+side*ra;
    for(uint turn=1;turn<=2;turn++) {
        uint b=(axis+turn)%3, k=(axis+3-turn)%3;
        if(abs(offset[b])>1.+pad || d[k]>.5+pad) continue;
        // k runs along the edge. In the other two coordinates
        // the bisector is x=y after reflecting toward the edge.
        // Its intercept t along the link must lie in [-.5,.5].
        float t=side[axis]*offset[axis]-side[b]*offset[b];
        if(abs(t)>.5+pad) continue;
        // Probe just across both planes, staying inside the span
        // along k so an end wall cannot mask the edge. Then verify
        // both contacts from the actual box extents. A narrow gap
        // wider than endpoint roundoff remains an open link.
        float3 probe=offset+2.*pad*side;
        probe[k]=clamp(0.,p[k]-ra[k]+2.*pad,p[k]+ra[k]-2.*pad);
        Hit other=query(c,(center+probe)*h,0,0.,first);
        if(other.d>=0) continue;
        Body m=bodies[other.owner];
        Frame fm=frames[other.owner];
        if(m.triangles!=0 || m.kind!=1 || m.margin!=0 || any(mulQ(fm.q,orientation(m)).xyz!=0)) continue;
        float3 q=(fm.p+rotateQ(fm.q,shift(m)*fm.scale))/h-center;
        float3 rb=abs(fm.scale*scaleOf(m))*float3(m.x,m.y,m.z)/h;
        float3 gap=(q-p)*side-ra-rb;
        if(max(abs(gap[axis]),abs(gap[b]))>pad || abs(q[k])-rb[k]>.5+pad) continue;
        float low=min(ra[k]-p[k],rb[k]-q[k]);
        float high=min(ra[k]+p[k],rb[k]+q[k]);
        if(low<.5-pad && !cappedEnd(c,center,axis,b,k,side,offset,low,-1.,pad)) continue;
        if(high<.5-pad && !cappedEnd(c,center,axis,b,k,side,offset,high,1.,pad)) continue;
        // Keep the complementary patch on the opposite wall.
        return t>0 ? other.owner:first;
    }
    return none;
}

bool sheetAt(Hit hit,float h) {
    Body b=bodies[hit.owner];
    Frame f=frames[hit.owner];
    f.scale*=scaleOf(b);
    return sheet(b,f,componentKey(b,hit.corner),h,false);
}
// A buried pressure point may only borrow occupancy from one side.
// Follow the closest point normal through the solid, including at a
// turn from a vessel floor to its side. Use the facet normal when
// the point lies on the skin and the displacement is roundoff.
bool localSheet(Params c,Hit hit,float3 x,float3 travel,float pad,bool shared) {
    Body b=bodies[hit.owner];
    if(b.kind!=6 || b.thickness!=0 || b.boundary==none || (b.boundsAndFlags&2)!=0) return false;
    Frame f=frames[hit.owner];
    float3 p=localPoint(b,f,x);
    uint key=componentKey(b,hit.corner);
    if((key&0x80000000u)!=0 || any(componentSpan(b,f,key)+2*b.margin<2*c.spacing)) return false;
    float3 axis=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),hit.n));
    if(hit.d>=-pad) {
        float3 temp;
        float3 anchor=movingVertex(b,f,hit.corner,temp);
        axis=unit(cross(movingVertex(b,f,hit.corner+1,temp)-anchor,
                        movingVertex(b,f,hit.corner+2,temp)-anchor),0);
    }
    float3 q=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),travel));
    float along=dot(q,axis);
    // Neighbours along the same wall can share tangential flow.
    if(shared && abs(along)<=pad) return false;
    // sheet() uses a two-cell thickness. Look one pressure step
    // further on either side: across a narrow bore the opposite wall
    // lies in this stencil too. Keep the partial passage in that case.
    float3 edge=3*c.spacing*axis;
    Facets w=facetsOf(b,f);
    uint j;
    float lo=hit.d>=-pad ? 0:-(hit.d+b.margin)/c.spacing,hi=lo;
    while(nextFacet(w,b,f,p,edge,0,false,j)) {
        if(componentIndex(componentKey(b,j))!=componentIndex(key)) continue;
        float3 unused;
        float3 a=movingVertex(b,f,j,unused);
        float3 z=movingVertex(b,f,j+1,unused);
        float3 v=movingVertex(b,f,j+2,unused);
        float3 n=cross(z-a,v-a);
        float slope=dot(axis,n);
        if(slope==0 || !triangleCrosses(p,edge,a,z,v,0)) continue;
        float t=dot(a-p,n)/(slope*c.spacing);
        lo=min(lo,t);
        hi=max(hi,t);
    }
    // The midpoint lies towards the far skin. Keep links leading
    // out through the near skin. At a tie neither side may borrow.
    if(abs(lo+hi)>pad/c.spacing && along*sign(lo+hi)<-pad) return false;
    return lo<=pad/c.spacing && hi>=-pad/c.spacing && hi-lo>pad/c.spacing && hi-lo<2;
}
// A closed wall can cross the line between two fluid nodes while
// missing an outer quadrature ray. Look for distinct entry and exit
// points on the segment. Both endpoints are already known to be in
// fluid, so neither a nearest point nor a parity walk is required.
uint3 throughWall(Params c,float3 x,float3 delta) {
    uint node=1,width=c.leaves,first=0;
    for(;;) {
        uint i=nextBody(c,x,.5*c.spacing,node,width,first);
        if(i==none) break;
        Body b=bodies[i];
        if(b.kind!=6 || b.thickness!=0 || b.boundary==none || (b.boundsAndFlags&2)!=0) continue;
        Frame f=frames[i];
        if(all(f.q==0)) continue;
        float3 p=localPoint(b,f,x);
        float3 edge=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),delta));
        Facets w=facetsOf(b,f);
        uint j;
        float lo=1,hi=-1;
        uint key=none;
        while(nextFacet(w,b,f,p,edge,0,false,j)) {
            uint component=componentKey(b,j);
            if((component&0x80000000u)!=0) continue;
            float3 unused;
            float3 a=movingVertex(b,f,j,unused);
            float3 z=movingVertex(b,f,j+1,unused);
            float3 v=movingVertex(b,f,j+2,unused);
            float3 n=cross(z-a,v-a);
            float slope=dot(edge,n);
            if(slope==0) continue;
            float t=dot(a-p,n)/slope;
            if(abs(t)>=1 || !triangleCrosses(p,edge,a,z,v,0)) continue;
            // The overlapping caps of two pipe sections are separate
            // cuts. Entry and exit must be on the same closed piece.
            if(key!=none && key!=componentIndex(component)) continue;
            key=componentIndex(component);
            lo=min(lo,t);
            hi=max(hi,t);
            if(hi-lo>endpointPadding(p/c.spacing)) return uint3(i,i,j);
        }
    }
    return uint3(none,none,0);
}
// A buried node on a thin sheet cannot connect opposite fluid sides.
// Two different solids also seal a link if their interior distance
// balls cover the centre segment and their surfaces face each other.
// Carry both owners so the other wall fills the selected clip's complement.
// For a single owner the complementary patch inherits its endpoint
// facet. A pair of owners gets one facet per clip from the queries.
uint3 linkSeal(Params c,float3 center,uint axis) {
    if(c.scanIn==0) return uint3(none,none,0);
    float pad=c.spacing*endpointPadding(abs(center)+.5);
    float3 step=.5*basis(axis);
    Hit low=query(c,(center-step)*c.spacing,0,pad);
    Hit high=query(c,(center+step)*c.spacing,0,pad);
    if(min(low.d,high.d)>=pad) return throughWall(c,center*c.spacing,step*c.spacing);
    // An open corner of the dual volume cannot carry flux through
    // a pressure cell buried entirely in one solid. Otherwise the
    // two ghost centres can borrow occupancy from opposite sides.
    if(low.owner==high.owner && max(low.d,high.d)<0 &&
       min(low.d,high.d)<=-sqrt(.75)*c.spacing)
        return uint3(low.owner,low.owner,low.d<high.d ? low.corner:high.corner);
    if(low.d<0 && high.d<0 && low.owner!=high.owner &&
       low.n[axis]>0 && high.n[axis]<0 && low.d+high.d<=-c.spacing)
        return uint3(low.owner,high.owner,0);
    if(low.d<pad && sheetAt(low,c.spacing)) return uint3(low.owner,low.owner,low.corner);
    if(high.d<pad && sheetAt(high,c.spacing)) return uint3(high.owner,high.owner,high.corner);
    bool shared=max(low.d,high.d)<pad && low.owner==high.owner;
    float3 x=center*c.spacing,delta=step*c.spacing;
    if(low.d<pad && localSheet(c,low,x-delta,delta,pad,shared))
        return uint3(low.owner,low.owner,low.corner);
    if(high.d<pad && localSheet(c,high,x+delta,-delta,pad,shared))
        return uint3(high.owner,high.owner,high.corner);
    if(min(low.d,high.d)<pad) {
        uint cap=edgeCap(c,center,axis,low.d<high.d ? low.owner:high.owner,pad/c.spacing);
        if(cap!=none) return uint3(cap,cap,0);
    }
    return uint3(none,none,0);
}
void applyPatch(Params c,float3 center,uint axis,uint face,float3 x,float3 shift,Hit hit,float weight) {
    // The two fluid cells exert opposite tractions on the same blocked
    // patch. Outside sparse support the gauge pressure is zero.
    int3 right=int3(round(center+.5*basis(axis)));
    float2 a=gasAt(right-int3(basis(axis)),c.corners!=0);
    float2 b=gasAt(right,c.corners!=0);
    uint base=24*bodies[hit.owner].receiver;
    float impulse=weight*(a.x-b.x)*c.spacing*c.spacing*c.seconds/16;
    Frame frame=frames[hit.owner];
    float3 offset=asfloat(uint3(resultV[base+13],resultV[base+14],resultV[base+15]));
    float3 arm=(x*c.spacing-frame.p)+shift*c.spacing-rotateQ(frame.q,frame.scale*offset);
    float3 load=basis(axis)*impulse;
    if(c.scanOut!=0 && face%1728<1536) {
        for(uint t=1;t<=2;t++) {
            uint dir=(axis+t)%3;
            uint slot=4*face+2*(t-1);
            float mass=asfloat(resultN[slot+1]);
            if(mass<=0) continue;
            float shear=asfloat(resultN[slot])-mass*hit.v[dir];
            load[dir]+=weight*shear;
        }
    }
    // query evaluates the rigid velocity at the projected wall.
    // Gas applies normal pressure at the original face sample. Liquid
    // uses the clipped centroid for the whole traction.
    float3 torque=c.scanIn==0 ? cross(arm,load)-cross(hit.n*hit.d,load-basis(axis)*impulse)
                              : cross(arm-hit.n*hit.d,load);
    if(impulse!=0 && c.scanIn==0) {
        bool high=abs(a.x)<abs(b.x);
        int3 near=high ? right : right-int3(basis(axis));
        // Closing speed is far-face inflow plus h times the column source.
        uint row=tile_row(tile_origin(near),inputData,lookup,queryData[1]);
        float sign=high ? -1. : 1.;
        float speed=incident(near,row,axis,!high);
        for(uint t=0;t<3;++t) if(t!=axis)
            speed+=sign*(incident(near,row,t,true)-incident(near,row,t,false));
        // Pressure acts even at stagnation. Only incoming flow
        // supplies closing speed: outflow at the far face cannot
        // pull the boundary. Count every patch in the denominator.
        accumulateImpulse(base+16,max(0.,impulse*(speed-hit.v[axis])),base+20);
        accumulateImpulse(base+18,abs(impulse),base+21);
    }
    accumulateImpulse(base+22,-dot(load,hit.v));
    for(uint j=0;j<3;++j) accumulateImpulse(base+2*j,load[j],c.scanIn!=0 ? base+16+j:none);
    for(uint j=0;j<3;++j) accumulateImpulse(base+6+2*j,torque[j],c.scanIn!=0 ? base+19+j:none);
    if(max(a.y,b.y)>=623.) InterlockedOr(resultV[base+12],0x80000000u);
}
// Overlapping clips can move the complementary centroid. Evaluate
// motion only once the split is final. A crossing sheet keeps its
// deformation at the actual intersection.
void patchDeformation(Params c,inout Hit hit,float3 x,float3 shift,bool resample) {
    Frame f=frames[hit.owner];
    if(resample && hit.crossing!=hit.owner && (any(f.ds!=0) || f.rate!=0)) {
        Body b=bodies[hit.owner];
        Frame local=f;
        float3 p=localPoint(b,local,(x+shift)*c.spacing);
        // Only the covering component can supply the patch velocity.
        // A closer sheet may have missed this link altogether.
        uint component=hasComponents(b) ? componentIndex(componentKey(b,hit.corner)):none;
        Hit surface=b.triangles>0 ? mesh(b,local,p,0,none,0,0,0,0,farAway,component)
                                  : primitive(b,local,p);
        hit.v=surfaceRate(b,local,f.ds,surface.v);
    }
}
void patchMotion(Params c,inout Hit hit,float3 x,float3 shift) {
    Frame f=frames[hit.owner];
    hit.v+=f.v+cross(f.w,x*c.spacing-f.p)+cross(f.w,c.spacing*shift);
    hit.d=0;
}
float clipPatch(Params c,Hit hit,float reach,float3 extent,float pad,out float3 shift) {
    shift=0;
    float weight=1;
    if(hit.d>=reach) return 0;
    if(c.scanIn!=0) {
        Body body=bodies[hit.owner];
        // query records every separating ray as a crossing, including
        // thin facets beside thick components. Only volumes need clipping.
        if(hit.d>-reach && hit.crossing!=hit.owner) {
            if(body.kind==1 && body.margin==0) {
                float4 moment=hit.moment;
                if(moment.w<=pad) weight=0;
                else if(moment.w<1-pad) {
                    weight=moment.w;
                    shift=moment.xyz/weight;
                }
            } else {
                float width=dot(abs(hit.n),extent);
                // Round the supporting plane at the same lattice
                // endpoints as a box clip. A floating-point slit
                // between touching shards is not a pressure outlet.
                float distance=hit.d/c.spacing;
                if(distance>=width-pad) weight=0;
                else if(distance>pad-width) {
                    weight=.5-.5*distance/width;
                    shift=-hit.n*width*(1-weight);
                }
            }
        }
    }
    return weight;
}
// Convexity makes the eight corners a containment proof. Keep
// subcell displacements local even on translated lattices.
bool coversSlab(uint owner,float3 center,float3 delta,float3 extent,float h,float pad) {
    Body b=bodies[owner];
    if(b.triangles!=0 || b.kind>5) return false;
    Frame f=frames[owner];
    float4 q=inverseQ(mulQ(f.q,orientation(b)));
    float3 offset=(f.p+rotateQ(f.q,shift(b)*f.scale))/h-center;
    f.scale*=scaleOf(b);
    for(uint k=0;k<8;k++) {
        float3 corner=select((uint3(k,k,k)&uint3(1,2,4))!=0,extent,-extent);
        float3 p=rotateQ(q,(delta+corner-offset)*h);
        if(primitive(b,f,p).d>b.margin+h*pad) return false;
    }
    return true;
}
// One quadrature record contains only pose-dependent quantities.
// The pose scan storage binding is free in the face kernel.
// The split and deformation are fixed across pressure trials. Only
// the rigid twist changes. Each half uses four uint2s, including its
// local centroid, so replay needs no intersection or nearest search.
void storePatch(uint at,Hit h,float3 shift,float weight) {
    sums[at]=uint2(h.owner,asuint(weight));
    sums[at+1]=asuint(shift.xy);
    sums[at+2]=asuint(float2(shift.z,h.v.x));
    sums[at+3]=asuint(h.v.yz);
}
float loadPatch(uint at,out Hit h,out float3 shift) {
    h=(Hit)0;
    h.owner=sums[at].x;
    shift=asfloat(uint3(sums[at+1],sums[at+2].x));
    h.v=asfloat(uint3(sums[at+2].y,sums[at+3]));
    return asfloat(sums[at].y);
}
// Retain only the normal area and its two first moments for a moving
// receiver. Use the same clipped centroid as applyPatch. An axis-a
// force has moments r[c] and -r[b] about the two cyclic directions.
groupshared uint4 momentSamples[128];
uint4 patchMoment(Params c, uint axis, float3 x, float3 shift, Hit hit, float w) {
    if(w<=0) return uint4(none,0,0,0);
    uint receiver=bodies[hit.owner].receiver;
    if(receiver==none) return uint4(none,0,0,0);
    uint base=2+4*receiver;
    if(resultV[base]==0) return uint4(none,0,0,0);
    Frame f=frames[hit.owner];
    float3 offset=asfloat(uint3(resultV[base+1],resultV[base+2],resultV[base+3]));
    float3 arm=(x*c.spacing-f.p)+shift*c.spacing-rotateQ(f.q,f.scale*offset);
    return uint4(receiver,asuint((w/16.)*float3(1,arm[(axis+2)%3],-arm[(axis+1)%3])));
}
void emitMoments(Params c, uint lane, uint face) {
    uint first=32*lane;
    // Usually all 16 samples have a single owner. Coalesce in sample
    // order, including split patches shared by different receivers.
    for(uint j=0;j<32;++j) {
        uint4 v=momentSamples[first+j];
        if(v.x==none) continue;
        float3 sum=asfloat(v.yzw);
        for(uint k=j+1;k<32;++k) {
            uint4 other=momentSamples[first+k];
            if(other.x==v.x) {
                sum+=asfloat(other.yzw);
                momentSamples[first+k].x=none;
            }
        }
        uint entry;
        InterlockedAdd(resultV[1],1u,entry);
        if(entry<c.corners) {
            resultID[5*entry]=face;
            resultID[5*entry+1]=v.x;
            for(uint t=0;t<3;++t) resultID[5*entry+2+t]=asuint(sum[t]);
        }
    }
}
void splitPatch(Params c,float3 center,uint axis,float3 x,uint3 owners,uint record,
                out Hit hit,out float3 shift,out float weight,
                out Hit otherHit,out float3 complement,out float remaining) {
    if(record!=0 && c.capacity==0) {
        weight=loadPatch(record,hit,shift);
        remaining=loadPatch(record+4,otherHit,complement);
        return;
    }
    float pad=c.scanIn!=0 ? endpointPadding(abs(center)+.5*basis(axis)) : 0;
    float3 extent=.125+.375*basis(axis);
    float reach=c.scanIn!=0 ? length(extent)*c.spacing : farAway;
    hit=query<true>(c,x*c.spacing,(.5+pad)*c.spacing*basis(axis),reach,none,0,none,0,false,0,0,extent,x);
    weight=clipPatch(c,hit,reach,extent,pad,shift);
    remaining=0;
    complement=0;
    otherHit=(Hit)0;
    if(owners.x==none && hit.crossing!=none)
        owners=uint3(hit.crossing,hit.crossing,0);
    if(owners.x!=none && weight<1) {
        uint seal=hit.owner==owners.x ? owners.y:owners.x;
        if(owners.x!=owners.y) {
            // A third solid can be deeper at this sample than either
            // endpoint wall. Compare its clip with the facing pair as
            // a whole, without counting the intersection twice.
            bool third=hit.owner!=owners.x && hit.owner!=owners.y;
            Hit first=hit;
            float3 local=shift;
            float portion=weight;
            for(uint j=third ? 0:1;j<2;j++) {
                uint owner=j==0 ? owners.y:seal;
                otherHit=query<true>(c,x*c.spacing,(.5+pad)*c.spacing*basis(axis),reach,
                                     none,0,none,0,false,0,0,extent,x,owner);
                remaining=clipPatch(c,otherHit,reach,extent,pad,complement);
                if(j==0) {
                    first=otherHit;
                    local=complement;
                    portion=remaining;
                }
            }
            // A third solid may fill the missing corner of an
            // endpoint wall. Verify both portions of the proposed
            // split before replacing that endpoint.
            if(third && portion+remaining<1-pad) {
                bool low=shift[axis]<0;
                float opposed=low ? portion:remaining;
                float3 direction=(low ? -1.:1.)*basis(axis);
                float3 axisHalf=.5*basis(axis);
                if(opposed>0 && weight+opposed>=1-pad &&
                   coversSlab(hit.owner,x,.5*opposed*direction,extent-opposed*axisHalf,c.spacing,pad) &&
                   coversSlab(low ? first.owner:otherHit.owner,x,-.5*(1-opposed)*direction,
                              extent-(1-opposed)*axisHalf,c.spacing,pad)) {
                    if(low) {
                        otherHit=hit;
                        complement=shift;
                        remaining=weight;
                        seal=hit.owner;
                    } else {
                        first=hit;
                        local=shift;
                        portion=weight;
                    }
                }
            }
            if(third && portion+remaining<=weight) remaining=0;
            else {
                hit=first;
                shift=local;
                weight=portion;
                if(remaining>0 && remaining>=1-weight-pad) {
                    remaining=1-weight;
                    if(remaining>0) complement=-shift*(weight/remaining);
                }
            }
        } else {
            remaining=1-weight;
            complement=-shift*(weight/remaining);
            otherHit.owner=seal;
            otherHit.corner=owners.z;
            otherHit.crossing=hit.crossing;
            if(hit.crossing==seal) otherHit.v=hit.crossingMotion;
        }
    }
    if(c.scanIn!=0) {
        if(weight>0) patchDeformation(c,hit,x,shift,weight<1);
        if(remaining>0) patchDeformation(c,otherHit,x,complement,true);
        if(record!=0) {
            storePatch(record,hit,shift,weight);
            storePatch(record+4,otherHit,complement,remaining);
        }
    }
}
float4 faceSample(Params c,uint lane, float3 center, uint axis, uint k, uint face, uint3 owners,uint record) {
    float3 u=basis((axis+1)%3), v=basis((axis+2)%3);
    float3 x=center+u*((k%4+0.5)*0.25-0.5)+v*((k/4+0.5)*0.25-0.5);
    Hit hit,otherHit;
    float3 shift,complement;
    float weight,remaining;
    splitPatch(c,center,axis,x,owners,record==0 ? 0:record+8*k,
               hit,shift,weight,otherHit,complement,remaining);
    if(c.scanIn!=0) {
        if(weight>0) patchMotion(c,hit,x,shift);
        if(remaining>0) patchMotion(c,otherHit,x,complement);
    }
    if(c.op==6 && c.corners!=0) {
        momentSamples[2*lane]=patchMoment(c,axis,x,shift,hit,weight);
        momentSamples[2*lane+1]=patchMoment(c,axis,x,complement,otherHit,remaining);
    }
    if(c.op==7) {
        if(weight>0) applyPatch(c,center,axis,face,x,shift,hit,weight);
        if(remaining>0) applyPatch(c,center,axis,face,x,complement,otherHit,remaining);
    }
    if(remaining==0) return float4(weight,hit.v);
    float total=weight+remaining;
    return float4(total,(weight*hit.v+remaining*otherHit.v)/total);
}
// Compact the surviving faces within a workgroup. Neighbouring lanes
// trace the same face's 16 segments, then sum in original sample order.
groupshared uint faceCount;
groupshared float3 centers[64];
groupshared uint axes[64], outputs[64], recordsAt[64];
groupshared uint3 seals[64];
groupshared float4 hits[64];
// Swept bounds include both entering and departing solids. On later
// substeps only moving leaves can invalidate cached coverage.
bool touches(Params c, float3 lo, float3 hi) {
    uint node=1, width=c.leaves, first=0;
    while(first<c.bodies) {
        Bounds b=boxes[node];
        float3 low=float3(b.lo)*c.h, high=float3(b.hi)*c.h;
        float3 error=4.76837158203125e-7*max(abs(low),abs(high));
        error+=max(0.,c.correctionReach);
        if(b.flags!=0 && (c.stride==0 || (b.flags&2u)!=0) && all(low-error<=hi) && all(high+error>=lo)) {
            if(width==1) return true;
            node*=2;
            width/=2;
            continue;
        }
        first+=width;
        if(first<c.bodies) {
            while((node&1)!=0) { node/=2; width*=2; }
            node++;
        }
    }
    return false;
}
void faceQuery(Params c, uint index, uint lane) {
    // A zero speed alone does not exclude birth, removal or deformation.
    if(c.op==6 && c.pairs!=0 && c.bodies>0 && (boxes[1].flags&2)==0) return;
    index=(index/64)*c.groupFaces+lane;
    bool valid=lane<c.groupFaces && index<c.count;
    uint row=c.offset+(c.base+index-lane)/1728;
    bool active=false;
    if(row<queryData[0]) {
        float3 origin=float3(inputData[3*row],inputData[3*row+1],inputData[3*row+2]);
        active=touches(c,(origin-1.25)*c.spacing,(origin+8.25)*c.spacing);
    }
    if(!active) {
        if(c.op==6 && c.stride==0 && valid) {
            uint j=(c.offset-c.pageBase)*1728+c.base+index;
            resultD[j]=resultN[j]=0;
        }
        return;
    }
    if(lane==0) faceCount=0;
    GroupMemoryBarrierWithGroupSync();
    if(valid) {
        float3 p;
        uint axis, j;
        if(faceCenter(c,c.base+index,p,axis,j)) {
            // Even a mixed tile can have stationary faces. Include the
            // centre test and all patch queries (3/8 offset + 1/2 reach).
            float3 x=p*c.spacing;
            if(c.op!=6 || c.stride==0 || touches(c,x-c.spacing,x+c.spacing)) {
                uint slot;
                InterlockedAdd(faceCount,1,slot);
                centers[slot]=p;
                axes[slot]=axis;
                outputs[slot]=j;
                // localCount begins the record arena after the directory.
                // On overflow keep the zero index and evaluate the same
                // sample directly. The allocation order never orders loads.
                uint record=0;
                if(c.localCount!=0) {
                    if(c.capacity!=0) {
                        uint id;
                        InterlockedAdd(resultV[0],1u,id);
                        if(id<c.capacity) record=c.localCount+16*8*id;
                        sums[c.pageBase*1728+j+1]=uint2(record,0);
                    } else record=sums[c.pageBase*1728+j+1].x;
                }
                recordsAt[slot]=record;
                seals[slot]=record!=0 && c.capacity==0 ? uint3(none,none,0):linkSeal(c,p,axis);
            }
        } else if(c.op==6) resultD[j]=resultN[j]=0;
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint first=0;first<faceCount;first+=4) {
        uint slot=first+lane/16, k=lane%16;
        if(slot<faceCount) {
            uint axis=axes[slot];
            hits[lane]=faceSample(c,lane,centers[slot],axis,k,outputs[slot],seals[slot],recordsAt[slot]);
        }
        GroupMemoryBarrierWithGroupSync();
        if(c.op==6 && lane<4 && first+lane<faceCount) {
            float covered=0;
            float3 velocity=0;
            for(uint sample=0;sample<16;++sample) {
                float4 h=hits[16*lane+sample];
                if(h.x>0) { covered+=h.x; velocity+=h.x*h.yzw; }
            }
            uint j=outputs[first+lane];
            if(c.corners!=0 && covered>0 && j%1728<1536)
                emitMoments(c,lane,c.pageBase*1728+j);
            resultD[j]=asuint(covered/16);
            uint a=axes[first+lane];
            resultN[j]=covered>0 ? asuint(velocity[a]/covered) : 0;
            // Only covered faces supply tangential shear. Keep both
            // components from the very same samples as the normal flux.
            if(c.scanOut!=0 && covered>0) {
                resultN[j+c.scanOut]=asuint(velocity[(a+1)%3]/covered);
                resultN[j+2*c.scanOut]=asuint(velocity[(a+2)%3]/covered);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}


[shader("compute")]
[numthreads(64,1,1)]
void collider_faces(uint3 tid : SV_DispatchThreadID) {
    faceQuery(args[0],tid.x,tid.x%64);
}

[shader("compute")]
[numthreads(64,1,1)]
void collider_service(uint3 tid : SV_DispatchThreadID) {
    Params c=args[0];
    uint index=c.op==11 ? tid.x/8 : tid.x;
    if(index>=c.count && c.op!=11) return;
    uint i=c.base+min(index,c.count-1);
    switch(c.op) {
        case 0: bake(i); break;
        case 1: case 4: {
            Frame f=pose(c,i);
            Body b=bodies[i];
            if(c.op==4 && c.spacing>0 && any(f.q!=0) && b.triangles!=0)
                f.span=pressureSpan(b,f);
            frames[i]=f;
            break;
        }
        case 2: scan(c,i); break;
        case 3: emitTiles(c,i); break;
        // Share the projection call. Separate call sites duplicate the whole
        // contact search when the SPIR-V optimizer inlines both passes.
        case 10: case 11: {
            // The trapped list already holds original marker indices.
            if(c.op==11) i=resultD[11*c.stride+1+i];
            else if(c.offset!=0) i=queryData[c.offset+i];
            projectQuery(c,i,tid.x%64,index<c.count);
            break;
        }
        case 9: {
            if(c.stride!=0) i=queryData[i];
            stencilQuery(c,i);
            break;
        }
        case 12: {
            float3 a=asfloat(int3(inputData[6*i],inputData[6*i+1],inputData[6*i+2]));
            float3 b=asfloat(int3(inputData[6*i+3],inputData[6*i+4],inputData[6*i+5]));
            float3 edge=.5*(b-a);
            resultD[i]=uint(query(c,a+edge,edge,farAway).d<farAway);
            break;
        }
        case 5: pointQuery(c,i); break;
        case 8: {
            uint base=24*i;
            // The sign bit marks any hot patch during this substep.
            uint exposure=resultV[base+12];
            float hot=abs(asfloat(exposure));
            if(hot<.25) hot=(exposure>>31)!=0 ? hot+c.seconds : 0.;
            resultV[base+12]=asuint(hot);
            break;
        }

    }
}
