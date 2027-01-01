// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
#include "colliders/clearance.slang"

// A packet occupies V = mass*h^3/8. Draw that volume into a
// cell-long rim segment of radius a. The fastest growing capillary
// wavelength is 9.02 a. Limit the daughter size on both routes into flight.
// Keep in sync with liquid_surface.carrier_count and sprayRadius.
float ligamentCount(float mass,float pitch) {
    float neck=sqrt(mass/(8.*3.14159265));
    // pitch is h / capillary length. Use the same bound for the
    // interface cost at release and for drag throughout the flight.
    float minimum=.02984155*mass*pitch*pitch*pitch;
    return clamp(max(floor(.5+1./(9.02*neck)),ceil(minimum)),1.,512.);
}

struct Config {
    uint op, count, mask, cells;
    float h, dt, diffusion, density;
    float gx, gy, gz, duration;
    float contactDt;
    uint fieldCount, apic;
    uint types;
    float airMin, airMax, crestMin, crestMax, energyMin, energyMax;
    float airRate, crestRate, buoyancy, drag, lifeMin, lifeMax;
    uint sources, boxes; float elapsed, inverseCapillary; uint receivers;
    float relaxation;
};

[[vk::binding(0,0)]] StructuredBuffer<Config> config;
[[vk::binding(1,0)]] StructuredBuffer<int> keys;
[[vk::binding(2,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(3,0)]] RWStructuredBuffer<float> positions;
[[vk::binding(4,0)]] RWStructuredBuffer<float4> particles;
[[vk::binding(5,0)]] RWStructuredBuffer<uint> whole;
[[vk::binding(6,0)]] RWStructuredBuffer<float4> initial;
[[vk::binding(7,0)]] RWStructuredBuffer<float4> forced;
[[vk::binding(8,0)]] RWStructuredBuffer<float4> projected;
[[vk::binding(9,0)]] RWStructuredBuffer<float> rhs;
[[vk::binding(10,0)]] RWStructuredBuffer<float> pressure;
[[vk::binding(11,0)]] RWStructuredBuffer<float> expansion;
static const uint none=0xffffffffu;
uint locate(int3 x) {
    uint r=tile_row(tile_origin(x),keys,lookup,config[0].mask);
    return r==none ? none : r*512+cell(x);
}
[[vk::binding(12,0)]] StructuredBuffer<float> distanceField;
[[vk::binding(13,0)]] StructuredBuffer<float> normals;
[[vk::binding(14,0)]] StructuredBuffer<float> speeds;
float3 speedAt(uint i) { return float3(speeds[3*i],speeds[3*i+1],speeds[3*i+2]); }
// Accumulate positive and negative momentum separately so overflow rejection
// is independent of atomic order. Also store three weights and centre mass.
[[vk::binding(15,0)]] RWStructuredBuffer<uint> failed;
[[vk::binding(16,0)]] StructuredBuffer<float> coverage;
[[vk::binding(17,0)]] StructuredBuffer<float> wallSpeed;
[[vk::binding(18,0)]] RWStructuredBuffer<float> apertureField;
[[vk::binding(19,0)]] RWStructuredBuffer<float> mac;
[[vk::binding(20,0)]] RWStructuredBuffer<float> wall;
[[vk::binding(21,0)]] RWStructuredBuffer<float> volume;
[[vk::binding(22,0)]] RWStructuredBuffer<float> drift;
[[vk::binding(23,0)]] StructuredBuffer<uint> records;
[[vk::binding(24,0)]] StructuredBuffer<uint> payload;
[[vk::binding(25,0)]] RWStructuredBuffer<float> affine;
[[vk::binding(26,0)]] StructuredBuffer<uint> blocked;
// Each word plane fits a 128 MiB Vulkan storage binding at full capacity.
[[vk::binding(27,0)]] RWStructuredBuffer<uint> fractionBits;
struct FlowBox {
    float cx,cy,cz,normalSpeed;
    float sx,sy,sz;
    uint first,nx,ny,nz,axis;
};
[[vk::binding(28,0)]] StructuredBuffer<FlowBox> flows;
[[vk::binding(29,0)]] RWStructuredBuffer<uint> filled;
#include "field_eval.slang"
uint faceIndex(uint i, uint a) { return i/512*face_slots+negative_face(a,i%512); }
// The incident velocity belongs to the marker stencil only. On a sealed
// face even rounding in a blend with that extension can change the flux.
float faceFlux(uint f, float fluid) {
    float covered=coverage[f];
    return covered>=1 ? wallSpeed[f] : lerp(fluid,wallSpeed[f],covered);
}
// Each nonnegative channel has 12+32 fractional bits in marker units.
// The low-word carry is independent of atomic arrival order. Keep the
// original signed high-word bound for overflow diagnostics.
void deposit(uint slot, float value) {
    if (!(value>=0 && value<2147483648.)) {
        InterlockedOr(failed[0],1u);
        return;
    }
    uint low=uint(round(frac(value)*4294967296.)), old;
    if(low!=0) InterlockedAdd(fractionBits[slot],low,old);
    else old=0;
    uint high=uint(value)+uint(old+low<old);
    if(high!=0) {
        InterlockedAdd(whole[slot],high,old);
        // Contained volume only needs the half-cell comparison. Its
        // single owner can receive more than any smoothed channel.
        // Every wrap restores the threshold, including concurrent wraps.
        if(slot%11==10) {
            if(old+high<old) InterlockedMax(whole[slot],16384u);
        } else if(old>=2147483648u-high) InterlockedOr(failed[0],1u);
    }
}
float amount(uint slot) {
    return float(whole[slot])+float(fractionBits[slot])/4294967296.;
}
float potential(float value, float lo, float hi) {
    return saturate((value-lo)/max(1.e-6,hi-lo));
}
float kineticHead(Config c,float speed2,float scale2) {
    return potential(.5*speed2/scale2,c.energyMin,c.energyMax);
}
// Only reservoirs replenish vacancies. Count the water in each stratum.
// The two integer words preserve deterministic sums across GPU schedules.
void account(Config c,uint i) {
    float4 particle=particles[2*i];
    if(particle.w<=0 || particles[2*i+1].w!=0) return;
    for(uint j=0;j<c.sources;++j) {
        FlowBox f=flows[j];
        if(f.axis==4) {
            if(any(particle.xyz<float3(f.cx,f.cy,f.cz)) || any(particle.xyz>float3(f.sx,f.sy,f.sz)))
                j=f.first-1;
            continue;
        }
        if(f.axis!=0) continue;
        float3 t=(particle.xyz-float3(f.cx,f.cy,f.cz))/float3(f.sx,f.sy,f.sz)+.5;
        if(any(t<0) || any(t>=1)) continue;
        uint3 n=uint3(f.nx,f.ny,f.nz);
        uint3 k=min(uint3(t*float3(n)),n-1);
        uint slot=2*(f.first+(k.x*n.y+k.y)*n.z+k.z);
        uint low=uint(round(frac(particle.w)*4294967296.)), old;
        InterlockedAdd(filled[slot],low,old);
        InterlockedAdd(filled[slot+1],uint(particle.w)+uint(old+low<old));
    }
}
bool crossesBox(float3 p,float3 q,float3 lo,float3 hi) {
    float enter=0, leave=1;
    for(uint a=0;a<3;++a) {
        float d=q[a]-p[a];
        if(d==0) {
            if(p[a]<lo[a] || p[a]>hi[a]) enter=2;
        } else {
            float t0=(lo[a]-p[a])/d, t1=(hi[a]-p[a])/d;
            enter=max(enter,min(t0,t1));
            leave=min(leave,max(t0,t1));
        }
    }
    return enter<=leave;
}
uint outlet(Config c,float3 p,float3 impact,float3 q) {
    for(uint j=c.sources;j<c.boxes;++j) {
        FlowBox f=flows[j];
        float3 center=float3(f.cx,f.cy,f.cz), size=float3(f.sx,f.sy,f.sz);
        if(f.axis!=0) return any(q<center) || any(q>size) ? 2:0;
        float3 lo=center-.5*size, hi=center+.5*size;
        if(crossesBox(p,impact,lo,hi) || crossesBox(impact,q,lo,hi)) return 1;
    }
    return 0;
}
// Share the cut as its two largest projections exchange order.
// Use the same clearance band as the endpoint transition.
float wallShare(float3 n,uint a) {
    float3 w=abs(n);
    float3 share=saturate(1.-(max(max(w.x,w.y),w.z)-w)/.22);
    return share[a]/(share.x+share.y+share.z);
}
// Integrate the dominant axis of a separable linear hat analytically.
// Quadrature on the two transverse marginals keeps oblique cuts
// symmetric, including a half-space through the centre.
float hatIntegral(float d,float3 n,int j,int k) {
    float t=clamp((d+.70710678*(j*n.y+k*n.z))/max(1.e-6,abs(n.x)),-1.,1.);
    float cap=.5*(1.-abs(t))*(1.-abs(t));
    return t<0 ? cap:1.-cap;
}
float accessible(float d,float3 normal,float other=0.,float3 opposite=float3(0)) {
    // Keep both planes in the same transverse coordinates. Their
    // intersection can close the gap over only part of the stencil.
    bool pair=any(opposite!=0);
    float3 n=pair ? normal : abs(normal);
    if(!pair) {
        if(n.y>n.x) n=n.yxz;
        if(n.z>n.x) n=n.zyx;
    }
    float sum=0;
    for(int j=-1;j<=1;j++) for(int k=-1;k<=1;k++) {
        float slice=hatIntegral(d,n,j,k);
        if(pair) slice=max(0.,slice+hatIntegral(other,opposite,j,k)-1.);
        sum+=(j==0 ? 4.:1.)*(k==0 ? 4.:1.)*slice;
    }
    return sum/36.;
}
// Point-query coordinates are dead once the wall field has been
// sampled. Use two entries per cell for the outgoing and incoming
// rates until the next particle gather.
float transferRate(uint i,uint j) {
    float d=forced[i].w-forced[j].w;
    return d*(d>0 ? min(positions[3*i],positions[3*j+1])
                  : min(positions[3*i+1],positions[3*j]));
}
// Four unit markers occupy half a control volume.
bool occupied(uint i) {
    // A disordered stencil can contain fewer than four marker centres
    // even inside a full column. Keep connected kernel support wet so
    // sampling holes cannot become atmospheric pressure boundaries.
    return whole[11*i+10]>=16384 || initial[i].w>=16384.;
}
// Clip a port to its incident MAC face. The two axes of the face
// run from 0 to 1. An empty rectangle prescribes no pressure flux.
float4 inletRect(Config c,FlowBox f,int3 x,float3 p,uint a,uint face) {
    float3 origin=float3(f.cx,f.cy,f.cz), size=float3(f.sx,f.sy,f.sz);
    float dir=sign(f.normalSpeed);
    float section=origin[a]-.5*dir*size[a];
    // Use the same downstream tie as FlowBudget::supply.
    int cell=int(dir*floor(dir*(section/c.h)+.5));
    if(x[a]!=cell+int(dir<0)) return 0;
    float3 lo=origin-.5*size, hi=origin+.5*size;
    if(c.boxes>c.sources) {
        FlowBox tank=flows[c.boxes-1];
        if(tank.axis!=0) {
            float3 lower=float3(tank.cx,tank.cy,tank.cz);
            float3 upper=float3(tank.sx,tank.sy,tank.sz);
            uint sides=tank.first>>(2*a);
            if(((sides&1)==0 && section<lower[a]) ||
               ((sides&2)==0 && section>upper[a])) return 0;
            lo=max(lo,lower);
            hi=min(hi,upper);
        }
    }
    uint b=(a+1)%3, d=(a+2)%3;
    lo=saturate((lo-p)/c.h+.5);
    hi=saturate((hi-p)/c.h+.5);
    if(hi[b]<=lo[b] || hi[d]<=lo[d]) return 0;

    // Gravity can slow a free jet below its launch speed. Never
    // throttle it unless there is a receiving pressure row.
    int3 left=x;
    left[a]--;
    uint other=locate(left);
    uint row=dir>0 ? face:other;
    if(row==none || initial[row].w<0 || !occupied(row)) return 0;
    uint up=dir>0 ? other:face;
    if(up!=none && initial[up].w>=0 && !occupied(up) &&
       dir*(initial[face][a]+float3(c.gx,c.gy,c.gz)[a]*c.dt)>=abs(f.normalSpeed))
        return 0;
    return float4(lo[b],lo[d],hi[b],hi[d]);
}

// Ports supply their own volumes, but only their union intercepts
// incident transport. Sweep strips between consecutive rectangle
// edges, merging the covered intervals in each strip.
float inletArea(Config c,int3 x,uint a,uint face) {
    float3 p=float3(x)*c.h;
    p[a]-=.5*c.h;
    float area=0, left=0;
    while(left<1) {
        float right=1, bottom=0, height=0;
        while(bottom<1) {
            float top=bottom, next=1;
            for(uint j=0;j<c.sources;++j) {
                FlowBox f=flows[j];
                if(f.axis==4) {
                    float3 lo=float3(f.cx,f.cy,f.cz), hi=float3(f.sx,f.sy,f.sz);
                    if(any(p+.5*c.h<lo) || any(p-.5*c.h>hi)) j=f.first-1;
                    continue;
                }
                if(f.axis!=a+1) continue;
                float4 r=inletRect(c,f,x,p,a,face);
                if(r.z<=left) continue;
                if(r.x>left) { right=min(right,r.x); continue; }
                right=min(right,r.z);
                if(r.y>bottom) next=min(next,r.y);
                else top=max(top,r.w);
            }
            height+=top-bottom;
            bottom=top>bottom ? top:next;
        }
        area+=(right-left)*height;
        left=right;
    }
    return saturate(area);
}

// Check the shortest lattice paths in the incident 2x2x2 block.
// An exterior marker across a separating wall cannot wet a buried node.
bool connectedCorner(int3 x,int3 offset) {
    for(uint k=0;k<6;k++) {
        int3 y=x;
        bool open=true;
        uint i=locate(y);
        for(uint t=0;t<3;t++) {
            uint a=(k%3+(k<3 ? t:3-t))%3;
            if(offset[a]==0) continue;
            int3 next=y;
            next[a]+=offset[a];
            uint j=locate(next);
            if(j==none) { open=false; break; }
            if(coverage[faceIndex(offset[a]>0 ? j:i,a)]>=1) { open=false; break; }
            i=j;
            y=next;
        }
        if(open) return true;
    }
    return false;
}

// Dimensionless conductance of the wall part of one diffusion link.
float wallLink(uint i,float open,float h) {
    return (1.-open)/max(.5,distanceField[i]/h);
}
// Only marker stencils that gather this face can carry its pressure kick.
float donorMass(uint i,uint a) {
    if(i==none) return 0;
    // The sample point on a blocked link can be on the far side
    // of a thin wall even when neither cell centre is buried.
    if(coverage[faceIndex(i,a)]>=1) return 0;
    return amount(11*i+3+a)/32768.;
}

uint axialNeighbour(int3 x,uint i,uint a,int step) {
    int next=(x[a]&7)+step;
    if(uint(next)<8) return uint(int(i)+step*(1<<(3*a)));
    x[a]+=step;
    return locate(x);
}

uint gravityAxis(float3 g) {
    uint a=abs(g.y)>abs(g.x) ? 1:0;
    return abs(g.z)>abs(g[a]) ? 2:a;
}

float pocketRadius(Config c,float gravity) {
    return min(2.*c.h,sqrt(.072/(c.density*max(gravity,1.e-12))));
}
float pocketWork(Config c,float gravity,float radius) {
    return 3.*.072/(radius*c.density)+gravity*radius;
}

// Only a supercritical current can overrun its support without
// sending a wave upstream. Use the downstream characteristic U+c
// as the speed of that front relative to the underlying material.
float frontSpeed2(float speed2,float wave2) {
    if(speed2<=wave2) return 0.;
    float speed=sqrt(speed2)+sqrt(wave2);
    return speed*speed;
}

// Each wet segment starts at a sealed link or a wet-air boundary
// on the gravity side. Its first cell alone labels the segment, so
// the total work is linear even in a deep tank. Reuse the volume
// flux page between projection and the residual gather in op 24.
void markSupport(int3 x,uint i,uint a,int down,float gh) {
    bool front=gh>0.;
    if(!occupied(i)) {
        if(front) forced[i].w=0;
        volume[faceIndex(i,a)]=0;
        return;
    }
    uint below=axialNeighbour(x,i,a,down);
    uint owner=down<0 ? i:below;
    bool sealed=owner!=none && coverage[faceIndex(owner,a)]>=1;
    if(!sealed && below!=none && occupied(below)) return;

    // Sample motion and normal at the same point. A bed must
    // intersect the link underneath the *end* of the wet column.
    // A partially covered link between two wet cells is not a bed.
    float3 bottom=0,bed=0,up=0,n=0;
    bool support=false;
    bool3 known=false;
    float work=0.;
    if(front) {
        Config c=config[0];
        float3 g=float3(c.gx,c.gy,c.gz);
        float gravity=length(g);
        up=-g/gravity;
        n=up;
        work=pocketWork(c,gravity,pocketRadius(c,gravity));
        if(distanceField[i]<c.h) {
            float3 normal=float3(normals[3*i],normals[3*i+1],normals[3*i+2]);
            support=normal[a]*down<0. && distanceField[i]<=-down*normal[a]*c.h;
            if(support) {
                n=normalize(normal);
                bed=speedAt(i);
            }
        }
    }
    float convergence=0.,energy=0.,depth=1.;
    for(;;) {
        volume[faceIndex(i,a)]=sealed ? 1.:0.;
        uint above=axialNeighbour(x,i,a,-down);
        bool last=above==none || !occupied(above) || coverage[faceIndex(down<0 ? above:i,a)]>=1;
        if(front) {
            // The pressure solve has retired the excess channel.
            forced[i].w=0.;
            float3 slip=0,current=0;
            bool complete=true;
            for(uint b=0;b<3;b++) {
                uint k=b==a && down<0 ? above:i;
                if(donorMass(k,b)==0.) { complete=false; continue; }
                float u=initial[k][b];
                if(!known[b]) bottom[b]=u;
                known[b]=true;
                slip[b]=u-bottom[b];
                current[b]=u-bed[b];
                if(a==b) continue;
                uint j=axialNeighbour(x,i,b,1);
                if(donorMass(j,b)>0.) {
                    float open=1.-max(coverage[faceIndex(i,b)],coverage[faceIndex(j,b)]);
                    convergence+=open*(u-initial[j][b]);
                }
            }
            // Sum signed horizontal inflow first. Depth can change by
            // piling up or by stretching into a thinning tongue. Remove
            // transport along the slope, including steady vertical shear.
            float3 rise=slip;
            rise[a]=-down*convergence;
            float lift=dot(n,rise);
            slip-=up*dot(up,slip);
            float speed2=dot(slip,slip);
            // Test the net rate of depth change against pocket work.
            if(last && .5*lift*lift>work) {
                // A crest can run over slower water in a deep pool.
                // Use its moving depth D = integral |du|² dz / |du_top|².
                // Motion along a solid bed sees the full column depth.
                float head=0.;
                if(speed2>0.) head=frontSpeed2(speed2,gh*(.5+energy/speed2));
                if(support && complete) {
                    current-=n*dot(n,current);
                    head=max(head,frontSpeed2(dot(current,current),gh*depth));
                }
                forced[i].w=head;
            }
            energy+=speed2;
            depth+=1.;
        }
        if(last) return;
        i=above;
        x[a]-=down;
    }
}

int3 cellPosition(uint i) {
    uint r=3*(i/512);
    return int3(keys[r],keys[r+1],keys[r+2])+int3(i&7,(i>>3)&7,(i>>6)&7);
}

// op 2 stores which real centre supplied a cut cell's occupancy. Once
// the half-cell test has read the integer count, its fractional word
// is no longer needed. Never search for a donor across a closed sheet.
uint wetSource(uint i) {
    if(i==none) return none;
    if(initial[i].w<0 || !occupied(i)) return none;
    // An independently occupied centre stays wet even when the
    // exterior sample selected for extension was dry.
    return whole[11*i+10]>=16384 ? i : fractionBits[11*i+10];
}
// An extrapolated cut can borrow its occupancy from just one corner.
// Use a one-cell ring of connected wet deposits around that source,
// so a stack of such cuts cannot all kick the same surface parcel.
// Visit the identical weights to measure support and return momentum.
float shareCentre(uint i,uint other,uint a,float dv) {
    if(i==none) return 0;
    int3 x=cellPosition(i);
    float mass=0;
    for(int k=0;k<27;k++) {
        int3 offset=int3(k%3,k/3%3,k/9)-1;
        uint j=locate(x+offset);
        if(j==none || j==other) continue;
        if(j!=i) {
            if(initial[j].w<0 || !occupied(j)) continue;
            if(!connectedCorner(x,offset)) continue;
        }
        // Weight each connected path by deposited mass and local
        // fill. Full cells can carry more of the spill than a thin rim.
        float m=amount(11*j+6)/32768.;
        m*=saturate(m);
        mass+=m;
        if(dv!=0 && m>0) deposit(11*j+a+(dv<0 ? 7:0),abs(dv)*m*32768.);
    }
    return mass;
}
float transferUnits(float weight,float mass) {
    return round(weight*mass*17592186044416.)/4294967296.;
}
// Transpose the unnormalised, visibility-masked centre deposit of op 1.
// A clipped sliver can round to zero even for a resolved marker. Only
// the mass actually credited to this cell can take its pressure kick.
float3 centreKick(float3 p,uint mask,float mass) {
    int3 lo=int3(floor(p));
    float3 t=p-float3(lo), delta=0;
    for(uint k=0;k<8;k++) {
        if((mask&(1u<<k))!=0) continue;
        int3 b=int3(k&1,(k>>1)&1,k>>2);
        uint j=locate(lo+b);
        if(j==none) continue;
        float3 w=lerp(1-t,t,float3(b));
        float weight=w.x*w.y*w.z;
        float units=transferUnits(weight,mass);
        if(units!=weight*mass*4096.) weight=units/(mass*4096.);
        delta+=weight*float3(rhs[j],pressure[j],expansion[j]);
    }
    return delta;
}

[shader("compute")]
[numthreads(128,1,1)]
void liquid_step(uint3 tid:SV_DispatchThreadID) {
    Config c=config[0];
    // Match liquidGroups. Keep each row within Vulkan dispatch limits.
    uint i=tid.x+tid.y*(1024u*128u);
    if(i>=c.count) return;
    if(c.op==14) { filled[2*i]=filled[2*i+1]=0; return; }
    if(c.op==15) { account(c,i); return; }
    // Group independent wall queries by the transfer tile. Reserve a
    // contiguous range for each tile, then fill it with original rows.
    // The work order alone is transient. Even a failed lookup must
    // produce a row for the transfer pass to diagnose as usual.
    if(c.op==25) { whole[i]=0; return; }
    if(c.op==27) {
        uint base;
        InterlockedAdd(whole[0],whole[1+i],base);
        whole[1+i]=base;
        return;
    }
    if(c.op==26 || c.op==28) {
        int3 x=int3(floor(particles[2*i].xyz/c.h));
        uint tile=tile_row(tile_origin(x),keys,lookup,c.mask);
        uint slot;
        InterlockedAdd(whole[1+(tile==none ? 0:tile)],1u,slot);
        if(c.op==28) fractionBits[slot]=i;
        return;
    }
    if(c.op==0) {
        filled[i]=0;
        for(uint a=0;a<11;a++) {
            whole[11*i+a]=0;
            fractionBits[11*i+a]=0;
        }
        return;
    }
    // The pressure solve has consumed the signed momentum channels.
    // Reuse them for the transfer residual, retaining the face masses.
    if(c.op==21) {
        int3 cellPos=cellPosition(i);
        float3 gravity=float3(c.gx,c.gy,c.gz);
        uint vertical=gravityAxis(gravity);
        for(uint a=0;a<3;a++) {
            float g=gravity[a];
            bool front=(c.types&6)!=0 && a==vertical;
            if((c.receivers!=0 || front) && g!=0)
                markSupport(cellPos,i,a,g<0 ? -1:1,front ? abs(g)*c.h : 0.);
            whole[11*i+a]=whole[11*i+7+a]=0;
            fractionBits[11*i+a]=fractionBits[11*i+7+a]=0;
        }
        return;
    }
    if(c.op==1 || c.op==6 || c.op==22) {
        float3 p=particles[2*i].xyz, v=particles[2*i+1].xyz;
        float3 transport=0;
        float mixing=0;
        float mass=particles[2*i].w;
        if(mass==0) {
            if(c.op==6) for(uint axis=0;axis<3;++axis) positions[3*i+axis]=p[axis];
            return;
        }
        // Air carries area, spray carries water. Neither deposits into FLIP.
        float age=particles[2*i+1].w;
        bool air=mass<0;
        if(c.op!=6 && (air || age!=0)) return;
        float3 incidentVelocity=0, preProjection=0, recovered=0;
        float approach=0;
        float3 wetSlip=0, wetWeight=0, scatter=0;
        // A negative face is half a cell below its owning centre.
        for(uint a=0;a<4;a++) {
            if(a==3 && c.op!=1) break;
            float3 x=p/c.h;
            if(a<3) x[a]+=.5;
            int3 lo=int3(floor(x));
            float3 t=x-float3(lo);
            float total=0, pic=0, delta=0, buried=0, correction=0;
            uint mask=(blocked[i]>>(8*a))&255u;
            bool visible=false, deposited=false;
            // Differentiate the normalized visible interpolant. The centre
            // density uses its physical kernel volume (accounted for in op 2).
            float support=1;
            float3 gradient=0;
            // Clipping moves the weighted centroid. Centre the affine
            // prediction there so its contribution sums to zero.
            float3 centroid=t;
            if(mask!=0 && a<3) {
                support=0;
                centroid=0;
                for(uint k=0;k<8;++k) {
                    if((mask&(1u<<k))!=0) continue;
                    float3 b=float3(k&1,(k>>1)&1,k>>2);
                    float3 w=lerp(1-t,t,b);
                    support+=w.x*w.y*w.z;
                    centroid+=b*(w.x*w.y*w.z);
                    gradient+=(2*b-1)*w.yzx*w.zxy;
                }
                if(support>0) centroid/=support;
            }
            // P is a complete marker-to-grid-to-marker transfer. Scatter
            // (I-P)v once more to isolate its grid-resolvable part. For
            // a normalized stencil the residual is the weighted sum of
            // velocity differences, even at a partially buried face.
            float residualVelocity=0;
            if(c.op==22 && support>0) for(uint k=0;k<8;k++) {
                if((mask&(1u<<k))!=0) continue;
                int3 b=int3(k&1,(k>>1)&1,k>>2);
                uint j=locate(lo+b);
                if(j==none || amount(11*j+3+a)==0 || (uint(projected[j].w)&(1u<<a))!=0) continue;
                float3 w=lerp(1-t,t,float3(b));
                residualVelocity+=w.x*w.y*w.z/support*(v[a]-initial[j][a]);
            }
            float3 slope=0;
            uint owner=none;
            float nearest=0;
            uint row=9*i+3*a;
            if(c.apic!=0 && c.op==1 && a<3)
                slope=float3(affine[row],affine[row+1],affine[row+2]);
            for(uint k=0;k<8;k++) {
                int3 b=int3(k&1,(k>>1)&1,k>>2);
                uint j=locate(lo+b);
                if(j==none) continue;
                float3 w=lerp(1-t,t,float3(b));
                float weight=w.x*w.y*w.z;
                total+=weight;
                if((mask&(1u<<k))!=0 || support==0) continue;
                weight/=support;
                if(c.op==22) {
                    float units=transferUnits(weight,mass);
                    deposit(11*j+a+(residualVelocity<0 ? 7:0),abs(residualVelocity)*units);
                } else if(c.op==1) {
                    if(a==3 && weight>nearest) {
                        nearest=weight;
                        owner=j;
                    }
                    // Rejoined spray may weigh only a few fixed-point units.
                    // Momentum must use exactly the mass that reaches the face.
                    float units=transferUnits(weight,mass);
                    deposit(11*j+3+a,units);
                    if(a<3) {
                        // Only face stencils transfer momentum and are
                        // normalized to carry the entire visible marker.
                        visible=visible || weight>0;
                        deposited=deposited || units>0;
                        float face=v[a];
                        if(c.apic!=0) face+=dot(slope,float3(b)-centroid);
                        deposit(11*j+a+(face<0 ? 7:0),abs(face)*units);
                    }
                } else {
                    float3 derivative=((2*float3(b)-1)*w.yzx*w.zxy-weight*gradient)/support;
                    if((mass>0 && age==0 && amount(11*j+3+a)==0) ||
                       (uint(projected[j].w)&(1u<<a))!=0) {
                        // APIC differentiates the same extension as PIC,
                        // including stencil corners with zero weight.
                        if(c.apic!=0) {
                            float incident=v[a]+float3(c.gx,c.gy,c.gz)[a]*c.dt;
                            slope+=incident*derivative;
                        }
                        buried+=weight;
                        continue;
                    }
                    // Staggered form of the approaching-neighbour sum:
                    // retain converging differences and suppress expansion.
                    float dv=v[a]-initial[j][a];
                    if(c.types!=0 && c.apic!=0 && !air && age==0) {
                        float residual=dv+dot(float3(affine[row],affine[row+1],affine[row+2]),float3(b)-centroid);
                        mixing+=.5*weight*residual*residual;
                    }
                    if(amount(11*j+3+a)>0) {
                        approach+=weight*(abs(dv)+dv*(2.*float(b[a])-1.));
                        wetSlip[a]+=weight*dv;
                        wetWeight[a]+=weight;
                        scatter[a]+=weight*dv*dv;
                    }
                    incidentVelocity[a]+=weight*initial[j][a];
                    if(c.apic==0 && !air && age==0)
                        recovered[a]+=weight*(amount(11*j+a)-amount(11*j+7+a))/amount(11*j+3+a);
                    preProjection[a]+=weight*forced[j][a];
                    // Gradient of the same trilinear face interpolant as PIC.
                    if(c.apic!=0)
                        slope+=projected[j][a]*derivative;
                    pic+=weight*projected[j][a];
                    delta+=weight*mac[faceIndex(j,a)];
                    if(c.receivers!=0) correction+=weight*volume[faceIndex(j,a)];
                }
            }
            // The largest visible hat weight selects the closest
            // accessible centre even when a wall masks the nearest
            // lattice point. Threshold only after summing all parcels.
            if(owner!=none) deposit(11*owner+10,4096.*mass);
            // A masked centre can borrow occupancy from this side of
            // a wall only if the pressure links lead back to the
            // marker's visible centre. Use the same paths as pass 2.
            if(owner!=none && mask!=0) {
                int3 source=cellPosition(owner);
                for(uint k=0;k<8;k++) if((mask&(1u<<k))!=0) {
                    int3 b=int3(k&1,(k>>1)&1,k>>2);
                    uint j=locate(lo+b);
                    if(j==none || !connectedCorner(lo+b,source-(lo+b))) continue;
                    float3 w=lerp(1-t,t,float3(b));
                    uint old, units=uint(round(min(524288.,mass*(w.x*w.y*w.z)*65536.)));
                    InterlockedAdd(filled[j],units,old);
                    // The vacancy comparison needs at most one cell.
                    if(old+units<old) InterlockedMax(filled[j],524288u);
                }
            }
            if(visible && !deposited) InterlockedOr(failed[0],4u);
            if(total<.999) InterlockedOr(failed[0],2u);
            if(c.op==6) {
                // A buried stencil can see both sides of a thin sheet.
                // The parcel itself supplies the incident extension on
                // its side. No pressure impulse acts inside the solid.
                if(support==0) buried=1;
                if(buried>0) {
                    incidentVelocity[a]+=buried*v[a];
                    // The buried fraction acts as identity in P, including
                    // on the residual. Omitting it leaks net momentum.
                    recovered[a]+=buried*(v[a]-incidentVelocity[a]);
                    float g=float3(c.gx,c.gy,c.gz)[a]*c.dt;
                    preProjection[a]+=buried*(v[a]+g);
                    pic+=buried*(v[a]+g);
                    delta+=buried*g;
                }
                transport[a]=pic;
                if(c.apic!=0) {
                    v[a]=pic;
                    for(uint axis=0;axis<3;++axis) affine[row+axis]=slope[axis];
                } else {
                    v[a]+=delta;
                }
                if(c.receivers!=0 && !air && age==0) v[a]+=correction;
            }
        }
        if(c.op!=6) return;
        if(c.receivers!=0 && !air && age==0 && failed[4]!=0) v+=centreKick(p/c.h,blocked[i]>>24,mass);
        // Transfer unresolved momentum at the gravity-capillary
        // critical damping rate of the shortest grid wave. Its wave
        // vector reaches the Nyquist limit on all three axes. One rate
        // keeps the FLIP residual from driving centre-of-mass motion.
        float kWave=sqrt(3.)*3.14159265/c.h;
        float omega=sqrt(kWave*(length(float3(c.gx,c.gy,c.gz))+.072*kWave*kWave/c.density));
        float retention=exp(-2.*c.dt*omega-9.8696044*c.diffusion);
        if(c.apic==0 && !air && age==0)
            // Relax (I-P)^2 v. Grid-scale noise still sees the full
            // rate while smooth modes lose only fourth-order terms.
            v-=(1.-retention)*(particles[2*i+1].xyz-incidentVelocity-recovered);
        // One-ring free-surface stencil. Reflect fill at solids so a
        // submerged wall is not an air interface.
        int3 center=nearestVoxel(p/c.h);
        uint row=locate(center);
        if(row==none) { InterlockedOr(failed[0],2u); return; }
        float fill=saturate(initial[row].w/32768.);
        float3 grad=0, g=float3(c.gx,c.gy,c.gz);
        float neighbours=0, connected=0, compression=0;
        bool fronts=(c.types&6)!=0 && any(g!=0.);
        float crestHead=fronts ? forced[row].w : 0.;
        bool exposed=false;
        bool backed=false;
        float3 shearRate=0, lowOpen=0;
        float3 convexity=0;
        for(uint k=0;k<6;k++) {
            uint axis=k/2;
            int3 y=center;
            float sign=(k&1)!=0 ? 1. : -1.;
            y[axis]+=int(sign);
            uint j=locate(y);
            float other=fill;
            if(j!=none && initial[j].w>=0) {
                float open=1-coverage[faceIndex(sign>0 ? j : row,axis)];
                if(open>0 && !occupied(j)) exposed=true;
                if(open==1. && initial[j].w>=32768.) backed=true;
                other=lerp(fill,saturate(initial[j].w/32768.),open);
                // A MAC face can carry water even when the cell on
                // its far side is dry. Test both face deposits, not
                // just the fill on the positive side of the stencil.
                if(sign<0) lowOpen[axis]=open;
                else if(fill>=.5 && amount(11*row+3+axis)>0 && amount(11*j+3+axis)>0) {
                    float closing=max(0.,initial[row][axis]-initial[j][axis]);
                    compression+=min(lowOpen[axis],open)*closing*closing;
                }
                if(initial[j].w>=16384) {
                    // The water driving an exposed lip can lie one
                    // cell behind it. Stay on connected wet links.
                    if(fronts && open>0) crestHead=max(crestHead,open*forced[j].w);
                    connected+=open;
                    if(sign>0 && fill>=.5) {
                        // Transverse velocity jumps also stretch entrained
                        // air. Count each link once and remove the axial
                        // term that was already tested for compression.
                        float3 jump=open*(initial[row].xyz-initial[j].xyz);
                        if(axis==0) shearRate.yz+=jump.zy;
                        if(axis==1) shearRate.xz+=jump.zx;
                        if(axis==2) shearRate.xy+=jump.yx;
                    }
                }
            }
            grad[axis]+=.5*sign*(fill-other);
            neighbours+=other;
            convexity[axis]+=fill-other;
        }
        float slope=length(grad);
        float3 normal=grad/max(.001,slope);
        float smoothFill=.5*fill+neighbours/12.-dot(grad,p/c.h-float3(center));
        float3 carried=particles[2*i+1].xyz;
        float3 relative=carried-incidentVelocity;
        // For P self-adjoint in marker mass, the work of (I-P)^2 is
        // ||(I-P)v||². Only this residual funds unresolved mixing.
        if(c.apic==0) mixing=.5*dot(relative,relative);
        // Pressure uses the old surface. Averaging the two velocities
        // gives a linear wave update determinant 1 + (omega*dt)^2/2.
        // Only work along the actual kick enters the drift. A pressure
        // reaction normal to a ramp does no such work, even when it
        // balances most of gravity. Opposing work near hydrostatic
        // balance leaves the drift at the projected velocity.
        if(!air && age==0) {
            float3 gravity=g*c.dt, impulse=transport-preProjection;
            float3 kick=impulse+gravity;
            float2 work=float2(dot(gravity,kick),dot(impulse,kick));
            float opposed=max(-work.x,-work.y);
            float net=dot(kick,kick);
            float ratio=net<opposed ? net/opposed:1.;
            transport-=.5*kick*ratio*ratio;
        }
        // Reconstruct the discontinuity at the inlet plane. Linear MAC
        // interpolation alone distributes the pump over the whole cell,
        // emptying the upstream half and overpacking the downstream half.
        // Change only the prescribed component. Both cell faces keep
        // their projected flux, including any moving wall contribution.
        if(!air && age==0) for(uint j=0;j<c.sources;++j) {
            FlowBox f=flows[j];
            float3 origin=float3(f.cx,f.cy,f.cz), size=float3(f.sx,f.sy,f.sz);
            if(f.axis==4) {
                if(any(p<origin) || any(p>size)) j=f.first-1;
                continue;
            }
            if(f.axis==0) continue;
            uint a=f.axis-1;
            float3 uv=(p-origin)/size+.5;
            uv[a]=.5;
            if(any(uv<0) || any(uv>=1)) continue;
            uint3 n=uint3(f.nx,f.ny,f.nz);
            uint3 b=min(uint3(uv*float3(n)),n-1);
            uint slot=2*(f.first+(b.x*n.y+b.y)*n.z+b.z);
            float jump=asfloat(filled[slot]);
            if(jump==0 || float(center[a])!=asfloat(filled[slot+1])) continue;
            float plane=origin[a]-.5*sign(jump)*size[a];
            float t=p[a]/c.h-float(center[a])+.5;
            uint hi=axialNeighbour(center,row,a,1);
            if(hi==none) continue;
            float low=faceFlux(faceIndex(row,a),projected[row][a]);
            float high=faceFlux(faceIndex(hi,a),projected[hi][a]);
            // Interpolate independently on each side of the prescribed
            // section. Incoming water must cross at the commanded speed.
            float cut=clamp(plane/c.h-float(center[a])+.5,0.,1.);
            float up=jump>0 ? low:high;
            if(jump<0) { t=1.-t; cut=1.-cut; }
            float down=jump>0 ? high:low;
            if(t<cut) transport[a]=lerp(up,0.,t/cut);
            else if(cut<1.) transport[a]=lerp(jump,down,(t-cut)/(1.-cut));
            else transport[a]=down;
            // The prescribed normal speed replaces the free FLIP
            // residual here. Otherwise the next scatter undoes the jet.
            v[a]=transport[a];
        }
        float outward=dot(relative,normal);
        float emission=0;
        // The seventh word is V/A. Surviving bubbles lose number,
        // hence area and gas volume decay together at fixed radius.
        float specific=0;
        if(air && c.types!=0) specific=drift[3*c.count+7*i+6];
        float3 kick=0;
        float breakup=0, strands=0;
        if(air) {
            // A dry sample without support has vented. Otherwise project
            // foam to the half-fill contour along the outward gradient.
            bool bubble=smoothFill>.57 || (slope<.06 && fill>.5);
            age=(abs(age)+c.dt)*(bubble ? -1. : 1.);
            if(bubble) {
                // Added mass of a sphere is half the displaced mass.
                // Integrate quadratic drag relative to the local water
                // implicitly. A bubble entering fast water should respond
                // within a few diameters, not coast across the whole pool.
                float radius=.75*specific;
                // Only the pressure impulse drives buoyant slip. A
                // co-moving bubble falls with a freely falling sheet.
                float3 slip=relative+2.*c.buoyancy*(transport-preProjection);
                float drag=.75*c.drag*c.dt/max(radius,1.e-10);
                transport+=slip*(2./(1.+sqrt(1.+4.*drag*length(slip))));
                v=transport;
            } else if(slope>.06 && smoothFill>.04) {
                // Projection is a geometric correction, not momentum to
                // carry back into the water on re-submergence.
                v=transport;
                transport+=normal*clamp((smoothFill-.47)/slope,-.35,.35)*c.h/c.dt;
            } else mass=-1.e-20;
            mass*=exp2(-c.dt/.65);
        } else if(age!=0) {
            // Schiller-Naumann sphere drag in still air.
            // A detached ligament can represent a cloud. Its drag is
            // set by the constituent radius, not the total packet volume.
            float volume=.02984155*mass*c.h*c.h*c.h;
            float drops=ligamentCount(mass,c.h*c.inverseCapillary);
            float radius=pow(volume/drops,1./3.);
            float3 freeV=carried+g*c.dt;
            float muAir=1.81e-5;
            float re=2.*radius*1.225*length(freeV)/muAir;
            // Evaluate Cd*Re, including the finite Stokes limit at rest.
            float cdRe=re<1000. ? 24.*(1.+.15*pow(re,.687)) : .44*re;
            float dragStep=c.dt*.1875*muAir*cdRe/(c.density*radius*radius);
            // Freeze the rate over this interval. Integrate both
            // velocity and displacement with gravity. A Stokes drop
            // stops after v0*tau, even when dt >> tau. Use the Taylor
            // limits of (1-exp(-x))/x and its integral near zero.
            float decay=exp(-dragStep);
            float mean=dragStep<.01 ? 1.-dragStep*(.5-dragStep/6.) : (1.-decay)/dragStep;
            float fall=dragStep<.01 ? .5-dragStep*(1./6.-dragStep/24.) : (1.-mean)/dragStep;
            v=decay*carried+mean*c.dt*g;
            transport=mean*carried+fall*c.dt*g;
            // An inward drop can land on a thin sheet whose peak fill
            // never reaches the upper edge of the launch band.
            age=smoothFill>.48 && (outward<=0 || smoothFill>.8) ? 0. : age+(age<0 ? -c.dt : c.dt);
        } else if(c.types!=0) {
            // Measure kinetic head in cell heights. Capillary waves give a
            // velocity scale even in zero gravity. The tangential trace of
            // -H(fill)/|grad(fill)| estimates convex curvature in grid units.
            float scale2=length(g)*c.h+.072/(c.density*c.h);
            bool surface=slope>.06 && smoothFill<1.;
            float curvature=surface ? dot(convexity,1.-normal*normal)/slope : 0.;
            // Use the compressive speed across a cell, excluding translation.
            // Symmetrize transverse differences to exclude rigid spin
            // in the interior. Use only the normal terms at interfaces.
            if(connected>=6) compression+=.25*dot(shearRate,shearRate);
            float strain=connected>=4 ? sqrt(compression) : 0.;
            // A centred band extends a cell on each side of the
            // marker. Reconstruct its end-to-end closing speed.
            approach=max(approach,2.*strain);
            float crest=surface ? potential(8.*curvature,c.crestMin,c.crestMax) : 0.;
            float trapped=potential(16.*approach/sqrt(scale2),c.airMin,c.airMax);
            float energy=.5*dot(relative,relative);
            float dissipation=mixing*(c.apic!=0 ? 1. : 1.-retention*retention);
            // At a thin rim, transverse slip can also draw out a
            // ligament. Only use motion relative to the incident liquid.
            float thin=surface ? saturate(1.-2.*smoothFill) : 0.;
            float3 slip=relative-normal*outward;
            // Opposing streams can have zero mean outward velocity
            // at impact. At an exposed convex lip their closing head
            // can drive a sheet into air. Use the compressive velocity
            // difference across wet faces. Particle slip alone also
            // occurs in an accelerating, stretching inlet.
            float ejection=exposed ? strain*saturate(curvature) : 0.;
            float3 draw=normal*max(outward,ejection)+thin*slip;
            float drive=length(draw);
            float head=kineticHead(c,max(approach*approach,drive*drive),scale2);
            float activity=head*(c.airRate*trapped+c.crestRate*crest);
            float loss=c.apic!=0 ? 1. : 1.-retention*retention;
            float drawWork=min(dissipation,.5*drive*drive*loss);
            // Outward motion cannot trap air. Reserve transverse or
            // converging work only if a ligament actually separates.
            float reserved=min(dissipation,.5*pow(max(0.,outward),2.)*loss);
            // A coherent stretching inlet also has relative motion.
            // Require dynamic pressure above Laplace pressure at the
            // prospective drop scale before concentrating that energy.
            // Instability starts on the donor ligament. Surface work
            // above pays for the much smaller drops after pinch-off.
            float ligament=c.h*pow(.02984155*mass,1./3.);
            float weber=c.density*drive*drive*ligament/.072;
            bool unstable=weber>4.;
            // Detached tips still require a breaking crest. Sample its
            // rate over this step using the donor's uniform neck draw.
            // Below pressure support a tip can have no interpolated
            // normal. Use the curvature of its equivalent free sphere
            // and relative wind stress, which persist after separation.
            float tip=potential(16.*c.h/ligament,c.crestMin,c.crestMax);
            // Unsupported tips exchange momentum with still air.
            float wind2=dot(carried,carried);
            float wind=1.225*wind2*ligament/.072;
            float windHead=kineticHead(c,wind2,scale2);
            float chance=1.-exp(-windHead*c.crestRate*tip*c.dt);
            // A detached parcel with less than half a cell of
            // surrounding water already lacks a supporting sheet.
            // Otherwise require dynamic pressure above Laplace pressure.
            bool detached=neighbours<.5 && fill<.25;
            // The host supplies a neck draw in [.5,1) only for a
            // complete parcel. A layer still filling has no free neck.
            float neck=drift[3*c.count+7*i+5];
            bool spray=(c.types&1)!=0 && neck>0;
            if(spray && mass>.25 && blocked[i]==0 && connected<1 &&
               exposed && !occupied(row) &&
               ((detached && (windHead>=1. || wind>4.)) || (outward>0 && unstable)) &&
               2.*neck-1.<chance) {
                // Relative wind must supply the new area. Carry the full
                // momentum across release. Drag starts during flight.
                float drops=ligamentCount(mass,c.h*c.inverseCapillary);
                float cost=3.*.072/(c.density*ligament)*(pow(drops,1./3.)-1.);
                if(dot(v,v)>2.*cost) age=c.dt;
            } else if(connected>=1 && spray && surface && unstable && mass>.25 &&
                      activity>0 && max(outward,ejection)>0 && smoothFill<.72 && drawWork>0) {
                // Weber excess gives the fraction of dynamic pressure left
                // after capillarity. Tangential slip broadens a sheared rim.
                float shear=saturate(dot(slip,slip)/max(2.*energy,1.e-20));
                breakup=(1.-4./weber)*(.5+.5*shear)*saturate(activity/40.);
                // A thinning sheet supplies proportionally less water.
                // Price the actual neck sampled by the host, including
                // every new drop and the opposite recoil of the donor.
                breakup*=pow(1.-thin,2.);
                float released=sqrt(breakup)*neck;
                float critical=4./weber;
                if(released>critical*critical*critical) {
                    float fraction=released/64.;
                    float drop=ligament*pow(fraction,1./3.);
                    // Balance turbulent stress at scale l against
                    // capillary pressure: l/h = We_h^(-3/5). Split a
                    // wider rim across its cross-section, keeping the
                    // same total released volume. As for gas, resolve
                    // at most 16 independent trajectories per donor.
                    float turbulentWe=2.*mixing*c.density*c.h/.072;
                    float neck2=mass*fraction/(8.*3.14159265);
                    float candidates=clamp(floor(neck2*pow(turbulentWe,1.2)),1.,16.);
                    float available=drawWork/fraction;
                    // Each strand then pinches into its own droplets.
                    // Pay for every new interface before taking recoil.
                    // The turbulent scale is a ceiling. A wider strand
                    // can still separate when finer ones cost too much.
                    [loop] for(;candidates>=1.;candidates-=1.) {
                        float pieces=candidates*ligamentCount(mass*fraction/candidates,c.h*c.inverseCapillary);
                        float separation=pow(pieces,1./3.)*3.*.072/(drop*c.density)+length(g)*drop;
                        if(available<=separation) continue;
                        strands=candidates;
                        kick=draw*min(1.,sqrt(2.*(1.-fraction)*(available-separation))/drive);
                        float spent=fraction*(separation+.5*dot(kick,kick)/(1.-fraction));
                        reserved=max(reserved,min(spent,dissipation));
                        break;
                    }
                }
            }
            // A fold has to close against capillarity and buoyant
            // escape before turbulent breakup makes smaller bubbles.
            // The gravity-capillary crossover sets the pocket scale,
            // bounded by the diameter of the measured stencil. A
            // vanishing gravity field does not remove surface work.
            float pocket=pocketRadius(c,length(g));
            float closure=pocketWork(c,length(g),pocket);
            float radius=min(pocket,ligament);
            // Apply the turbulent breakup scale of the jet to the gas
            // it traps as well. Strong mixing gives more area per
            // swept volume, at a correspondingly higher surface cost.
            float airWe=2.*mixing*c.density*c.h/.072;
            radius=min(radius,c.h*pow(max(1.,airWe),-.6));
            float work=pocketWork(c,length(g),radius);
            // At the foot of a plunging jet the centreline can be
            // unaccelerated. It is the velocity difference across its
            // wet shear layer that pulls the air down. Estimate the
            // velocity jump of two equal streams from their variance.
            // Only pairs of wet faces contribute. A missing deposit
            // has no velocity, even if it lies within the stencil.
            float variance=dot(wetWeight,scatter)-dot(wetSlip,wetSlip);
            float shear=2.*sqrt(max(0.,variance));
            float collapse=max(-dot(wetSlip,normal),0.)+.5*approach;
            float airSpeed=max(collapse,shear);
            float intake=potential(16.*max(approach,shear)/sqrt(scale2),c.airMin,c.airMax);
            // Front motion changes only the rate. Local collapse
            // or shear still has to close the pocket against a backing
            // pool. Only the local swept gas and lost work can pay for it.
            // A pocket closing at speed U must also overcome normal
            // viscous stress 4 mu U / R. Recover nu from the diffusion
            // number so water and viscous pours use the same test.
            float nu=c.diffusion*c.h*c.h/c.dt;
            float viscous=4.*nu*airSpeed/pocket;
            bool entrain=surface && .5*airSpeed*airSpeed>closure+viscous && backed && connected>=3;
            if((c.types&6)!=0 && exposed && entrain) {
                float head2=max(airSpeed*airSpeed,crestHead);
                float rate=kineticHead(c,head2,scale2)*(c.airRate*intake+c.crestRate*crest);
                float volumeWater=mass*.125*c.h*c.h*c.h;
                float dissipated=(dissipation-reserved)*c.density*volumeWater;
                // Limit entrainment by swept volume and by the work
                // actually lost to mixing after spray separation.
                // Convert the gas swept across the interface into optical
                // area. Spherical bubbles present pi r^2 per 4 pi r^3/3.
                // A thin sheet vents on either face. Only the wet
                // fraction of the interface can enclose swept gas.
                float gas=volumeWater*min(1.,airSpeed*c.dt/c.h)*saturate(1.-smoothFill)*(1.-thin);
                float flux=.75*gas/radius;
                emission=min(dissipated*.75/(work*c.density*radius),flux*saturate(rate/80.));
                specific=(4./3.)*radius;
            }
        }
        if(c.types!=0) {
            uint slot=3*c.count+7*i;
            drift[slot]=emission*(smoothFill>.57 ? -1. : 1.);
            for(uint a=0;a<3;a++) drift[slot+1+a]=kick[a];
            drift[slot+4]=any(kick!=0) ? breakup : 0;
            drift[slot+5]=strands;
            drift[slot+6]=specific;
        }
        // Only transport advances the contact trajectory. The FLIP
        // residual and the pre-drag velocity never move its endpoints.
        InterlockedMax(failed[3],asuint(length(transport)));
        // Carry FLIP momentum but advect along the projected grid field.
        for(uint a=0;a<3;a++) drift[3*i+a]=transport[a];
        for(uint a=0;a<3;a++) positions[3*i+a]=p[a];
        particles[2*i]=float4(p,mass);
        particles[2*i+1]=float4(v,age);
        return;
    }
    if(c.op==9 || c.op==10) {
        if(particles[2*i].w==0) return;
        // Do not create water inside a solid by projecting a buried
        // source to its outside. Only the clearance shell can slide.
        if(c.fieldCount!=0 && distanceField[10*c.count+i]<0) {
            particles[2*i]=float4(0,0,0,0);
            return;
        }
        float3 start=float3(positions[3*i],positions[3*i+1],positions[3*i+2]);
        float3 contact=start;
        float3 transport=float3(drift[3*i],drift[3*i+1],drift[3*i+2]);
        // Sweep only between accepted contact poses. An intermediate
        // trajectory endpoint can cross a closed domain face before
        // projection returns it to the fluid side.
        float3 previous=particles[2*i].xyz+max(0.,c.elapsed-c.contactDt)*transport;
        float3 impact=start;
        float3 offset=float3(distanceField[3*i],distanceField[3*i+1],distanceField[3*i+2]);
        float3 n=float3(normals[3*i],normals[3*i+1],normals[3*i+2]);
        if(any(n!=0) || any(offset!=0)) {
            contact+=offset;
            uint j=3*(c.count+i), k=j+3*c.count;
            float3 m=float3(distanceField[j],distanceField[j+1],distanceField[j+2]);
            float3 w=float3(distanceField[k],distanceField[k+1],distanceField[k+2]);
            float3 u=speedAt(i);
            // A chord to the projected endpoint cuts the corner before
            // impact. Split the sweep where relative motion first meets
            // the moving clearance plane, then follow the wall.
            float after=distanceField[9*c.count+i];
            impact-=transport*clamp(after,0.,min(c.elapsed,c.contactDt));
            uint t=3*c.count+4*i;
            float3 l=float3(normals[t],normals[t+1],normals[t+2]);
            float speed=normals[t+3];
            transport=constrainedVelocity(transport,n,u,m,w,l,speed);
            // Rebase the trajectory only at an impact. Subdivision must
            // not accumulate position rounding on a free flight.
            particles[2*i].xyz=contact-c.elapsed*transport;
        }
        uint exitKind=outlet(c,previous,impact,contact);
        if(exitKind!=0) {
            // Inactive slots retain their exit classification and water
            // weight for deterministic host reduction before compaction.
            particles[2*i]=float4(float(exitKind),max(0.,particles[2*i].w),0,0);
            return;
        }
        if(c.op==10) {
            float3 target=particles[2*i].xyz+min(c.dt,c.elapsed+c.contactDt)*transport;
            for(uint a=0;a<3;a++) {
                drift[3*i+a]=transport[a];
                positions[3*i+a]=target[a];
            }
        } else {
            particles[2*i].xyz=contact;
            // At the accepted endpoint only. Inlet and zero-time pose
            // corrections have no emission tail. Encode zero as -1 to
            // avoid depending on signed zero across shader backends.
            // Airborne water has no breakup donor. Use its vacant
            // breakup word for the six neighbouring pressure faces.
            if((c.types&1)!=0 && particles[2*i].w>0 && particles[2*i+1].w!=0) {
                // Compare against the midpoint itself. Subtracting
                // .5 first can round a value just above -.5 to -1.
                float3 q=contact/c.h;
                int3 key=int3(floor(q));
                for(uint a=0;a<3;a++) if(q[a]>float(key[a])+.5) key[a]++;
                uint mask=0;
                for(uint k=0;k<6;k++) {
                    int3 x=key;
                    if((k&1)!=0) x[k/2]++;
                    uint j=locate(x);
                    if(j==none || coverage[faceIndex(j,k/2)]>0) mask|=1u<<k;
                }
                drift[3*c.count+7*i+4]=-float(mask);
            }
            // A water marker without an entrained bubble has no gas
            // volume to report. Its last distance bounds visible links.
            if((c.types&1)!=0 && particles[2*i].w>0 && drift[3*c.count+7*i]==0)
                drift[3*c.count+7*i+6]=any(offset!=0) ? 0:distanceField[10*c.count+i];
            if((c.types&1)!=0 && any(n!=0)) {
                uint slot=3*c.count+7*i+5;
                drift[slot]=-1.-drift[slot];
            }
        }
        return;
    }
    int3 x=cellPosition(i);
    // Consume the accepted projection only. The old compatibility and
    // volume-flux pages are free once wall loads have been integrated.
    if(c.op==23 || c.op==24) {
        for(uint a=0;a<3;a++) {
            uint f=faceIndex(i,a);
            int3 lo=x,hi=x;
            lo[a]--; hi[a]++;
            uint l=locate(lo), r=locate(hi);
            if(c.op==23) {
                // Projection divides impulse by the physical dual mass.
                // Transfer multiplies by deposited mass instead. Share the
                // unmet impulse with parallel samples of the same column,
                // including when the pressure face itself has no markers.
                float area=1-coverage[f], coeff=abs(apertureField[f]);
                float here=donorMass(i,a);
                float support=here+donorMass(l,a)+donorMass(r,a);
                // A common part of gravity and pressure already cancels at
                // each marker. Exchange only the uncompensated pressure kick.
                // Free fall therefore stays uniform, and still water stays put.
                float dp=projected[i][a]-forced[i][a];
                float3 gravity=float3(c.gx,c.gy,c.gz)*c.dt;
                float kick=dp;
                if(dp*gravity[a]<0 && coeff>0) {
                    uint below=gravity[a]<0 ? l:i;
                    if(below!=none && volume[faceIndex(below,a)]>0) kick=clamp(dp+gravity[a],min(dp,0.),max(dp,0.));
                }
                // Do not amplify pressure roundoff into motion where
                // residual kinetic energy is below float precision.
                if(kick*kick<=1.1920929e-7*dot(gravity,gravity)) kick=0;
                float dual=coeff>0 ? area*area/coeff : 0;
                // Retain the bounded velocity on sparse axial samples.
                // The part they cannot carry goes to the connected water
                // that supplied the wet pressure cells, including corners.
                float impulse=coeff>0 ? (dual-here)*kick : 0;
                // An oversampled face has already given too much impulse
                // to its own donors. Take the surplus back there. Spreading
                // that debit across neighbours can reverse a weaker kick
                // at the blind end of a packed column. Aperture is dead
                // after this pass and carries the local velocity change.
                apertureField[f]=here>dual ? impulse/here : 0;
                if(here>dual) impulse=0;
                float axial=impulse!=0 ? impulse/max(support,.5*dual) : 0;
                wall[f]=axial;
                if(impulse!=0 && support<.5*dual) {
                    uint first=wetSource(i), second=wetSource(l);
                    if(first==second) second=none;
                    float mass=shareCentre(first,second,a,0)+shareCentre(second,first,a,0);
                    if(mass>0) {
                        float dv=(impulse-support*axial)/mass;
                        shareCentre(first,second,a,dv);
                        shareCentre(second,first,a,dv);
                        InterlockedOr(failed[4],1u);
                    } else InterlockedOr(failed[0],2u);
                }
            } else {
                float dv=wall[f]+apertureField[f];
                if(l!=none) dv+=wall[faceIndex(l,a)];
                if(r!=none) dv+=wall[faceIndex(r,a)];
                volume[f]=coverage[f]<1 ? dv : 0;
            }
        }
        if(c.op==24) if(failed[4]!=0) {
            // The signed transfer channels are free until the FLIP
            // residual pass. The accepted pressure pages are now scratch.
            float mass=amount(11*i+6);
            float3 dv=0;
            for(uint a=0;a<3;a++) {
                uint slot=11*i+a;
                if(mass>0) dv[a]=(amount(slot)-amount(slot+7))/mass;
                whole[slot]=whole[slot+7]=0;
                fractionBits[slot]=fractionBits[slot+7]=0;
            }
            rhs[i]=dv.x; pressure[i]=dv.y; expansion[i]=dv.z;
        }
        return;
    }
    if(c.op==8) {
        for(uint a=0;a<3;a++) positions[3*i+a]=float(x[a])*c.h;
        return;
    }
    if(c.op==2) {
        uint source=i;
        float4 field=float4(0,0,0,amount(11*i+6));
        for(uint a=0;a<3;a++) {
            float mass=amount(11*i+3+a);
            field[a]=mass>0 ? (amount(11*i+a)-amount(11*i+7+a))/mass : 0;
        }
        // Integrate the separable hat over the accessible marker
        // region. A corner clips two or three independent axes. Each
        // sign-changing edge locates its own solid intersection.
        float distance=distanceField[i];
        if(distance<=c.h*endpointPadding(float3(x))) {
            field.w=-1;
            bool cut=false;
            for(uint k=0;k<6;k++) {
                int3 y=x;
                y[k/2]+=(k&1)!=0 ? 1:-1;
                uint j=locate(y);
                if(j!=none && coverage[faceIndex((k&1)!=0 ? j:i,k/2)]<1) cut=true;
            }
            // A buried centre still owns a pressure when an incident
            // dual volume contains water. Extend occupancy from the
            // closest exterior deposit, including diagonal corners.
            if(cut) {
                field.w=0;
                float best=-4;
                for(int k=0;k<27;k++) {
                    int3 offset=int3(k%3,k/3%3,k/9)-1;
                    uint j=locate(x+offset);
                    if(j==none || distanceField[j]<=c.h*endpointPadding(float3(x+offset))) continue;
                    float score=distanceField[j]/c.h-dot(float3(offset),float3(offset));
                    if(score>best && connectedCorner(x,offset)) {
                        best=score;
                        source=j;
                        // Test the raw exterior deposit. Extending an already
                        // extrapolated fill can wet an unsupported sliver.
                        // A half hat at a solid plane is exactly four markers.
                        // Include ties within the precision of the lattice
                        // coordinates used to construct the hat weights.
                        float halfFill=16384.*(1.-endpointPadding(float3(x+offset)));
                        field.w=amount(11*j+6)>=halfFill || whole[11*j+10]>=16384 ? 32768. : 0.;
                    }
                }
            }
        }
        else if(field.w>0 && field.w<32768. && distance<1.22*c.h) {
            float fraction=1.;
            float3 gradient=0;
            for(uint a=0;a<3;a++) {
                float axis=1.;
                float first=0., weight=0., left=0., leftShare=0.;
                float3 plane=0;
                for(int side=-1;side<=1;side+=2) {
                    int3 y=x; y[a]+=side;
                    uint j=locate(y);
                    if(j==none) continue;
                    gradient[a]+=side*distanceField[j]/c.h;
                    float drop=(distance-distanceField[j])/c.h;
                    float pad=endpointPadding(float3(y));
                    // Taper over the exterior clearance, and only as
                    // much as the distance falls along this link.
                    float t=saturate(min(drop,.22+pad-distanceField[j]/c.h)/.22);
                    if(t<=0.) continue;
                    // Reconstruct the facing plane on the link. The
                    // closest face at the far node can be a back face.
                    float3 n=0;
                    n[a]=-side*drop;
                    for(uint b=0;b<3;b++) if(b!=a) {
                        int3 lo=y,hi=y;
                        lo[b]--; hi[b]++;
                        uint l=locate(lo), r=locate(hi);
                        if(l!=none && r!=none) {
                            // Minmod keeps another wall on just one side
                            // from tilting this plane at a corner.
                            float dl=distanceField[j]-distanceField[l];
                            float dr=distanceField[r]-distanceField[j];
                            n[b]=.5*(sign(dl)+sign(dr))*min(abs(dl),abs(dr))/c.h;
                        }
                    }
                    n=normalize(n);
                    float share=wallShare(n,a);
                    if(share<=0.) continue;
                    float depth=max(distanceField[j]/c.h-side*n[a],distance/c.h);
                    // Independent axes multiply. Split the exponent so a
                    // plane seen from two directions still counts once.
                    float single=pow(accessible(depth-.22,n),share);
                    // Slice a pair along its common link, even at an
                    // angular tie. Both cuts must use the same frame.
                    if(a==1) n=n.yxz;
                    if(a==2) n=n.zyx;
                    if(side<0) {
                        plane=n;
                        first=depth;
                        left=single;
                        leftShare=share;
                        weight=t;
                    } else if(weight>0.) {
                        // The same water must fit either one-wall estimate
                        // and the physical gap. Subtracting both clearances
                        // can pressurise a slit on a trace of water.
                        float gap=pow(accessible(first,plane,depth,n),min(leftShare,share));
                        float shared=lerp(left*single,min(gap,min(left,single)),saturate(-dot(n,plane)));
                        single=lerp(single,shared,weight);
                    }
                    axis=lerp(axis,single,t);
                }
                fraction*=axis;
            }
            // A back face at the far node cannot open the facing wall.
            // Reconstruct the centre slope from the same six distances
            // so a change of nearest collider cannot rotate this estimate.
            float d=distance/c.h-.22;
            float scale=length(gradient);
            float single=hatIntegral(d,float3(1,0,0),0,0);
            if(scale>0.) single=lerp(single,accessible(d,gradient/scale),saturate(min(scale,(1.-d)/.22)));
            fraction=min(single,fraction);
            field.w=fraction>0 ? min(32768.,field.w/fraction) : 32768.;
        }
        if(c.receivers!=0) fractionBits[11*i+10]=source;
        initial[i]=field;
        forced[i]=field;
        return;
    }
    float4 u=initial[i];
    if(c.op==20) {
        // Gather the transpose of the wall terms in the implicit solve.
        // A covered face participates in two staggered links per tangent,
        // each with fluid on either side. Store sum(K*u), sum(K) per
        // covered sample so the collider can evaluate K*(u-v_wall)
        // with the individual hit velocity, arm and receiver.
        for(uint axis=0;axis<3;axis++) {
            uint f=faceIndex(i,axis);
            float b=coverage[f];
            if(b<=0) continue;
            for(uint t=1;t<=2;t++) {
                uint a=(axis+t)%3;
                float2 pair=0;
                for(int side=0;side<=1;side++) {
                    int3 right=x,other=x;
                    right[a]+=side;
                    other[a]+=2*side-1;
                    int3 left=right;
                    left[axis]--;
                    uint r=locate(right), l=locate(left), adj=locate(other);
                    if(r==none || l==none || adj==none) continue;
                    float d=coverage[faceIndex(adj,axis)];
                    for(uint k=0;k<2;k++) {
                        uint m=k==0 ? r:l, n=k==0 ? l:r;
                        if(initial[m].w<0 || coverage[faceIndex(m,a)]>=1) continue;
                        float open=initial[n].w<0 ? 0. : 1.-max(b,d);
                        float mass=amount(11*m+3+a)*c.density*c.h*c.h*c.h/32768.;
                        float coefficient=mass*c.diffusion*wallLink(m,open,c.h)/(16.*(b+d));
                        pair+=coefficient*float2(forced[m][a],1.);
                    }
                }
                uint slot=4*f+2*(t-1);
                positions[slot]=pair.x;
                positions[slot+1]=pair.y;
            }
        }
        return;
    }
    if(c.op==17 || c.op==18) {
        // Backward Euler on each MAC component. Every link joins opposite
        // colours, so a pass can update its own faces in place. Weight the
        // conductance by shared liquid mass: a nearly empty face cannot
        // exert a full-cell impulse on the bulk.
        if(u.w<0 || uint((x.x^x.y^x.z)&1)!=c.op-17) return;
        float3 sum=0, degree=0;
        for(uint k=0;k<6;k++) {
            uint axis=k/2;
            int3 y=x; y[axis]+=(k&1)!=0 ? 1:-1;
            uint j=locate(y);
            if(j==none) continue;
            uint owner=(k&1)!=0 ? j:i;
            float link=1-coverage[faceIndex(owner,axis)];
            for(uint a=0;a<3;a++) {
                float mass=amount(11*i+3+a);
                if(mass<=0 || coverage[faceIndex(i,a)]>=1) continue;
                // A thin sheet can cover the shared edge without
                // burying either centre. Split shear between the wall
                // and the connected liquid. Air contributes no shear.
                float open=initial[j].w<0 ? 0. : link;
                if(a!=axis) {
                    int3 other=(k&1)!=0 ? y:x;
                    other[a]-=1;
                    uint side=locate(other);
                    if(side==none) continue;
                    uint patch=faceIndex(owner,axis), adjacent=faceIndex(side,axis);
                    float b=coverage[patch], d=coverage[adjacent];
                    open=min(open,1-d);
                    if(b+d>0) {
                        float wallWeight=wallLink(i,open,c.h);
                        degree[a]+=wallWeight;
                        // Each covered sample on either side of this MAC
                        // location contributes equally to the wall target.
                        uint offset=((a+3-axis)%3)*(c.cells/512)*face_slots;
                        float flux=(b>0 ? b*wallSpeed[patch+offset] : 0.)
                                  +(d>0 ? d*wallSpeed[adjacent+offset] : 0.);
                        float target=flux/(b+d);
                        sum[a]+=wallWeight*target;
                    }
                }
                float aperture=min(open,1-max(coverage[faceIndex(i,a)],coverage[faceIndex(j,a)]));
                float w=aperture*min(1.,amount(11*j+3+a)/mass);
                degree[a]+=w;
                sum[a]+=w*forced[j][a];
            }
        }
        float3 next=(u.xyz+c.diffusion*sum)/(1.+c.diffusion*degree);
        // Optimal red-black SOR for the full six-link spectral bound.
        float r=6.*c.diffusion/(1.+6.*c.diffusion);
        float omega=2./(1.+sqrt(1.-r*r));
        forced[i].xyz=lerp(forced[i].xyz,next,omega);
        return;
    }
    if(c.op==3) {
        float3 velocity=forced[i].xyz+float3(c.gx,c.gy,c.gz)*c.dt;
        // A clipped link can carry water even if its centre lies behind
        // the marker visibility mask. Resetting it to zero every step
        // makes the hull accelerate that same water repeatedly. Extend
        // the incident velocity from supported, connected MAC neighbours.
        if(u.w>=0) for(uint a=0;a<3;a++) {
            uint face=faceIndex(i,a);
            if(amount(11*i+3+a)>0 || coverage[face]>=1) continue;
            int3 left=x; left[a]--;
            uint l=locate(left);
            if(!occupied(i) && (l==none || !occupied(l))) continue;
            float sum=0, count=0;
            for(uint k=0;k<6;k++) {
                uint b=k/2;
                int3 y=x;
                y[b]+=(k&1)!=0 ? 1:-1;
                uint j=locate(y);
                if(j==none || amount(11*j+3+a)==0 || coverage[faceIndex(j,a)]>=1) continue;
                if(b!=a) {
                    int3 other=(k&1)!=0 ? y:x;
                    other[a]--;
                    uint m=locate(other);
                    if(coverage[faceIndex((k&1)!=0 ? j:i,b)]>=1 &&
                       (m==none || coverage[faceIndex(m,b)]>=1)) continue;
                }
                sum+=initial[j][a];
                count+=1;
            }
            if(count>0) velocity[a]+=sum/count;
        }
        if(c.fieldCount>0 && u.w>=0)
            velocity+=evaluateFields(c.fieldCount,float3(x)*c.h,u.xyz,0,0,0,0,c.dt);
        // Air can occupy the missing fraction of a surface cell. Treat
        // that deficit as air, not a request to draw water into the cell.
        float excess=u.w/32768.-1.;
        if(u.w>=0 && excess<=0 && occupied(i)) {
            // A wall row borrows occupancy for pressure. Measure its
            // room separately for local exchange. Across an offset
            // plane the two tangential face pairs give the centred
            // volume. The median rejects the normal pair's bias while
            // staying continuous as the wall turns.
            bool cutRow=distanceField[i]<(.5-endpointPadding(float3(x)))*c.h;
            if(cutRow) {
                float3 open=0;
                for(uint a=0;a<3;a++) {
                    uint j=axialNeighbour(x,i,a,1);
                    if(j!=none) open[a]=1.-.5*(coverage[faceIndex(j,a)]+coverage[faceIndex(i,a)]);
                }
                float room=max(min(open.x,open.y),min(max(open.x,open.y),open.z));
                float total=(amount(11*i+6)+filled[i]/16.)/32768.;
                // Replace only the wall-side half of the hat. At a
                // convex edge the apertures can also see around the
                // end of the wall. Taper the estimate over the last
                // half-cell, counting the full deposit against it.
                float reach=saturate(1.-2.*abs(distanceField[i])/c.h);
                // Weight the estimated deficit by the vacant fraction.
                // The response then goes to zero with zero slope at
                // equilibrium, where small sampling errors change sign.
                float volume=reach*min(.5,room);
                float gap=max(0.,volume-total);
                excess=volume>0 ? -gap*gap/volume : 0.;
            }
            float low=0;
            for(int k=0;k<6 && excess<0;k++) {
                int3 y=x; y[k/2]+=(k&1)!=0 ? 1:-1;
                uint j=locate(y);
                // Two clipped neighbours of a clear centre can indicate
                // opposite walls. Along a cut row both can be on the
                // same plane, already accounted for by the open area.
                float cut=j==none ? 0. : saturate(1.-distanceField[j]/(.22*c.h));
                if((k&1)==0) low=cut;
                else if(!cutRow) excess*=1.-min(low,cut);
                if(j!=none && initial[j].w>=0 && !occupied(j) &&
                   coverage[faceIndex((k&1)!=0 ? j:i,k/2)]<1) excess=0;
            }
        }
        // Keep the same uncovered fraction for the incident flux,
        // pressure coefficients and exchanges until pass 19.
        if(c.sources>0) {
            float3 blockedArea;
            for(uint a=0;a<3;a++) blockedArea[a]=inletArea(c,x,a,i);
            projected[i]=float4(blockedArea,0);
            velocity*=1.-blockedArea;
        }
        forced[i]=float4(velocity,excess);
        return;
    }
    // One full cell carries eight unit markers deposited at scale 4096.
    const float minSpacing=.25;
    bool wet=u.w>=0 && occupied(i);
    if(c.op==16) {
        // Limit the diffusive correction to the range of connected cells.
        // Sum incoming and outgoing separately so a neighbour reducing
        // its flux cannot create a new extremum. Dry cells accept
        // excess at zero compression.
        positions[3*i]=positions[3*i+1]=0;
        if(!wet) return;
        float2 span=0, total=0;
        for(uint k=0;k<6;++k) {
            int3 y=x; y[k/2]+=(k&1)!=0 ? 1:-1;
            uint j=locate(y);
            if(j==none || initial[j].w<0) continue;
            float open=1-coverage[faceIndex((k&1)!=0 ? j:i,k/2)];
            if(c.sources>0) open*=1.-projected[(k&1)!=0 ? j:i][k/2];
            if(open<=0) continue;
            float other=(occupied(j)) ? forced[j].w : 0.;
            float d=forced[i].w-other;
            float2 amount=max(0.,float2(d,-d));
            span=max(span,amount);
            total+=open*amount;
        }
        // A full cell has no space to take its neighbour's excess.
        // Limit each direction by its own available volume before
        // sharing the smaller admissible rate across each face.
        float fill=saturate(min(u.w/32768.,1.+forced[i].w));
        span=min(span,float2(fill,1.-fill));
        if(total.x>0) positions[3*i]=min(c.relaxation,span.x/(c.dt*total.x));
        if(total.y>0) positions[3*i+1]=min(c.relaxation,span.y/(c.dt*total.y));
        return;
    }
    if(c.op==19) {
        // Pack one row of the joint system. Dry cells can own an
        // atmospheric face on the high side of a wet neighbour.
        // A clamped surface distance moves the pressure sample
        // into the liquid. Shorten its interior link by the same
        // amount or the clamp adds to the hydrostatic head. Positive
        // aperture implies two wet neighbours. Both ends can move in
        // a two-sample film, where the spacing bound still applies.
        if(wet) for(uint axis=0;axis<3;++axis) {
            uint f=faceIndex(i,axis);
            float w=apertureField[f];
            if(w<=0) continue;
            uint below=axialNeighbour(x,i,axis,-1), above=axialNeighbour(x,i,axis,1);
            float shrink=max(0.,mac[faceIndex(below,axis)]);
            if(above!=none) shrink+=max(0.,-mac[faceIndex(above,axis)]);
            apertureField[f]=w/max(minSpacing,1.-shrink);
        }
        if(c.sources>0) {
            uint mask=0;
            for(uint a=0;a<3;a++) if(projected[i][a]>0) mask|=1u<<a;
            wall[2*c.cells+i]=float(mask);
        }
        projected[i]=float4(apertureField[faceIndex(i,0)],apertureField[faceIndex(i,1)],
                            apertureField[faceIndex(i,2)],rhs[i]*c.h);
        // Pack the signed fill error in the active row. Even a fully
        // deficient wet cell is positive. Zero still means no row.
        // A partially blocked hat can receive a local exchange. Its
        // missing tail is not empty space elsewhere in the component.
        float residual=distanceField[i]<(.5-endpointPadding(float3(x)))*c.h ? max(0.,forced[i].w):forced[i].w;
        wall[i]=wet ? 2.+residual : 0.;
        wall[c.cells+i]=pressure[i];
        pressure[i]=0.;
        return;
    }
    if(c.op==13) {
        // Read back the single projected velocity used by transport.
        // A sealed face carries the incident velocity for gather, but its
        // volume flux is entirely prescribed by the solid.
        float3 v=projected[i].xyz, low;
        for(uint a=0;a<3;a++) {
            uint f=faceIndex(i,a);
            mac[f]=v[a]-u[a];
            low[a]=faceFlux(f,v[a]);
            volume[f]=low[a];
        }
        if(!wet) return;
        // Measure actual, aperture-weighted flux after projection. Positive
        // divergence at zero pressure is separation, not compression.
        float div=0;
        for(uint a=0;a<3;++a) {
            int3 y=x;
            y[a]+=1;
            uint j=locate(y);
            if(j==none) return;
            div+=faceFlux(faceIndex(j,a),projected[j][a])-low[a];
        }
        float discarded=wall[i];
        // The host returned the part relieved through open water in
        // the old RHS slot. expansion still holds the local exchange.
        float error=(div-discarded)/c.h-expansion[i]-rhs[i];
        InterlockedMax(failed[1],asuint(pressure[i]>0 ? abs(error) : max(0.,-error)));
        InterlockedMax(failed[2],asuint(abs(discarded)/c.h));
        return;
    }
    if(c.op==7) {
        float3 v=forced[i].xyz;
        uint ghosts=0;
        float center=pressure[i];
        for(uint a=0;a<3;a++) {
            int3 y=x; y[a]-=1;
            uint j=locate(y);
            uint f=faceIndex(i,a);
            float open=1.-coverage[f];
            if(open>0) {
                if(j!=none && apertureField[f]!=0) {
                    float dp=(center-pressure[j])*abs(apertureField[f])/open;
                    v[a]-=dp*c.dt/(c.density*c.h);
                }
            } else if(j!=none) {
                // The wall already sets the volume flux. Leave incident
                // momentum for contact to clip and return to its owner.
                bool inside=initial[j].w<0;
                if(u.w<0 && inside) ghosts|=1u<<a;
                else if(center>0 || pressure[j]>0) {
                    // Extend hydrostatic balance through the stencil.
                    // Only the normal gravity step is supported. A thin
                    // floor can seal a link with both centres outside.
                    float3 g=float3(c.gx,c.gy,c.gz)*c.dt;
                    // Near a corner the closest wall at one end can be
                    // tangent to the link. Use the crossing normal.
                    float3 n=float3(normals[3*i],normals[3*i+1],normals[3*i+2]);
                    float3 m=float3(normals[3*j],normals[3*j+1],normals[3*j+2]);
                    if(inside || (u.w>=0 && abs(m[a])>abs(n[a]))) n=m;
                    // Two exterior samples can both see a nearer wall
                    // tangent to this link. Neither normal describes
                    // the seal then. The pressure supports the axial
                    // gravity step at the closed MAC face itself.
                    if(!inside && u.w>=0 && n[a]==0) v[a]-=g[a];
                    else v[a]-=n[a]*dot(n,g);
                }
            }
        }
        projected[i]=float4(v,float(ghosts));
        return;
    }
    // A wet-air face terminates at atmospheric pressure. The graph
    // represents a Dirichlet face with negative signed opening.
    float div=0;
    float redistribution=0, outlet=0;
    for(uint a=0;a<3;a++) {
        int3 y=x; y[a]-=1;
        uint j=locate(y);
        uint f=faceIndex(i,a);
        float mass=j==none ? 0 : initial[j].w;
        bool solid=u.w<0 || mass<0;
        float w=solid ? 0 : 1-coverage[f];
        bool otherWet=mass>=0 && j!=none && occupied(j);
        // The two deposits straddling an interface share a linear
        // hat. Their sum measures column length from half a cell behind
        // the wet centre. Use a connected full sample to cancel the
        // transverse wall footprint. For an isolated layer use the
        // accessible fraction reconstructed at the two centres.
        float distance=1.,shift=0.;
        if(w>0 && wet!=otherWet) {
            float column=(u.w+mass)/32768.;
            int3 back=x;
            back[a]+=wet ? 1 : -2;
            uint deeper=locate(back);
            if(deeper!=none && initial[deeper].w>16384 &&
               coverage[faceIndex(wet ? deeper:j,a)]<1) {
                float normalization=amount(11*deeper+6);
                if(normalization>0) column=(amount(11*i+6)+amount(11*j+6))/normalization;
            }
            // A cut column can lose either deposit to the wall.
            // Extend the free surface transversely from the first
            // unoccluded parallel column on the same side.
            if(j!=none && min(distanceField[i],distanceField[j])<c.h) {
                int3 origin=x;
                uint near=distanceField[i]<distanceField[j] ? i:j;
                float3 normal=float3(normals[3*near],normals[3*near+1],normals[3*near+2]);
                uint b=(a+1)%3;
                if(abs(normal[(a+2)%3])>abs(normal[b])) b=(a+2)%3;
                if(abs(normal[b])>abs(normal[a])) {
                    float best=-1;
                    for(int k=0;k<=4;k++) {
                        if(k==4) {
                            // A normal trace can stay inside the second
                            // wall of a corner. Only if it missed, try
                            // the aligned donors of the two cut samples.
                            if(best>=0 || c.receivers==0 || fractionBits[11*i+10]==i) break;
                            origin=cellPosition(fractionBits[11*i+10]);
                            int3 below=origin; below[a]--;
                            if(origin[a]!=x[a] || locate(below)!=fractionBits[11*j+10]) break;
                        } else if(k>0) origin[b]+=normal[b]>0 ? 1:-1;
                        int3 low=origin; low[a]--;
                        uint top=locate(origin),bottom=locate(low);
                        if(top==none || bottom==none) continue;
                        float clearance=min(distanceField[top],distanceField[bottom]);
                        if(clearance<=0 || coverage[faceIndex(top,a)]>=1) continue;
                        // A parallel wall clips all three deposits by
                        // the same factor. Only a changing footprint
                        // biases the normalized height.
                        float score=clearance;
                        if(clearance>=(.5-endpointPadding(float3(origin)))*c.h &&
                           distanceField[top]==distanceField[bottom]) score=c.h;
                        if(score<=best) continue;
                        if(occupied(top)==wet && occupied(bottom)==otherWet) {
                            int3 inside=origin;
                            inside[a]+=wet ? 1:-2;
                            uint base=locate(inside);
                            if(base!=none && coverage[faceIndex(wet ? base:bottom,a)]<1 &&
                               amount(11*base+6)>16384.) {
                                column=(amount(11*top+6)+amount(11*bottom+6))/amount(11*base+6);
                                best=score;
                            }
                        }
                        if(best>=c.h) break;
                    }
                }
            }
            // Measure from the wet centre, not the back of its cell.
            // A half-cell minimum adds a spurious head to every shallow
            // cut. Limit the inverse distance to four for small slivers.
            distance=clamp(column-.5,minSpacing,1.);
            // The MAC delta buffer is free until op 13. Positive
            // moves the upper sample up, negative the lower one down.
            shift=(wet ? 1.:-1.)*max(0.,.5+minSpacing-column);
        }
        // Redistribution already relieves crowding. Deposited excess
        // is not additional inertia: adjacent columns of the same water
        // need the same pressure gradient to balance gravity. Only the
        // atmospheric boundary shortens the pressure distance.
        if(c.sources>0) w*=1.-projected[i][a];
        apertureField[f]=wet!=otherWet ? -w/distance : (wet ? w : 0.);
        mac[f]=shift;
        wall[f]=0;
        if((x[a]&7)==7) {
            uint high=i/512*face_slots+high_face(a,x[(a==0?1:0)]&7,x[(a==2?1:2)]&7);
            apertureField[high]=0;
            mac[high]=wall[high]=volume[high]=0;
        }
        if(!wet) continue;
        // A fully blocked link can have air beyond a sub-cell slab.
        if(w>0 && otherWet) redistribution+=w*transferRate(i,j);
        if(!otherWet) outlet+=w;
        div-=faceFlux(f,forced[i][a]);
        y[a]+=2;
        j=locate(y);
        if(j==none) { InterlockedOr(failed[0],2u); continue; }
        f=faceIndex(j,a);
        otherWet=occupied(j);
        if(initial[j].w>=0) {
            float open=1-coverage[f];
            if(c.sources>0) open*=1.-projected[j][a];
            if(otherWet) redistribution+=open*transferRate(i,j);
            else outlet+=open;
        }
        div+=faceFlux(f,forced[j][a]);
    }
    // Exchange excess with neighbours across shared open faces.
    // Equal and opposite contributions sum to zero. Only the net
    // surplus in a connected region can displace air.
    // Keep the geometric area separate from the pressure coefficient,
    // which also contains the reciprocal free surface distance.
    pressure[i]=outlet;
    expansion[i]=wet ? redistribution : 0;
    rhs[i]=wet ? expansion[i]-div/c.h : 0;
}
