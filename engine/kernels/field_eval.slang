// SPDX-License-Identifier: MIT OR Apache-2.0
// Walks the records of the force fields, finds the nearest place of each source and adds up what laws/fields.slang makes of it.
// Only particle receivers use host callbacks and owner IDs.
float3 triple(uint i) { return asfloat(uint3(records[i],records[i+1],records[i+2])); }
float3 vertex(uint i) { return asfloat(uint3(payload[i],payload[i+1],payload[i+2])); }
float3 unit(float3 v) { float l = length(v); return l > 0 ? v/l : float3(0); }
#include "laws/random.slang"
// Improved noise (Perlin 2002) over the lattice of a permutation of 256 numbers, about -1 to 1.
float perlin(uint permutation, float3 p) {
    if (!isfinite(dot(p,p))) return asfloat(0x7fc00000u);
    float3 base = floor(p), d = p-base;
    float sum = 0;
    for (int i=0; i<8; ++i) {
        int h = 0;
        float w = 1;
        float3 q;
        for (int j=0; j<3; ++j) {
            int bit = (i>>j)&1;
            uint index = uint(h + int(fmod(base[j],256.)) + bit)&255;
            h = int((payload[permutation+index/4] >> (8*(index%4)))&255);
            q[j] = d[j]-bit;
            float x = d[j], t = x*x*x*(10+x*(6*x-15));
            w *= bit!=0 ? t : 1-t;
        }
        h &= 15;
        float u = h<8 ? q.x : q.y, v = h<4 ? q.y : (h==12 || h==14 ? q.x : q.z);
        sum += w*(((h&1)!=0 ? -u : u) + ((h&2)!=0 ? -v : v));
    }
    return sum;
}
#include "laws/fields.slang"
FieldSettings fieldAt(uint field) {
    uint r=32*field,flags=records[r+6];
    FieldSettings f;
    f.kind=records[r]; f.shape=records[r+1]; f.falloff=records[r+2]; f.side=asint(records[r+5]);
    f.inverseSquare=(flags&1)!=0; f.flat=(flags&2)!=0;
    f.seed=records[r+7];
    f.rate=asfloat(records[r+8]); f.weight=asfloat(records[r+9]);
    f.strength=asfloat(records[r+10]); f.damping=asfloat(records[r+11]); f.flow=asfloat(records[r+12]);
    f.size=asfloat(records[r+13]); f.noise=asfloat(records[r+14]);
    f.distance=triple(r+21); f.radial=triple(r+24); f.permutation=records[r+27];
    return f;
}
// How the source of a field with one place lies to p.
FieldPlace placeOf(uint field,float3 p) {
    uint r=32*field;
    FieldPlace place;
    place.at=p; place.centre=p-triple(r+15); place.axis=triple(r+18);
    place.reach=place.centre; place.normal=place.axis; place.sourceSize=0; place.source=0; place.looked=0;
    float3 along=place.axis*dot(place.axis,place.reach);
    if(records[r+1]==shapeLine) place.reach-=along;
    if(records[r+1]==shapePlane) place.reach=along;
    return place;
}
float3 segment(float3 a, float3 b) {
    float3 ab = b-a;
    float s = dot(ab,ab);
    return s>0 ? a+ab*saturate(-dot(a,ab)/s) : a;
}
float3 closer(float3 a,float3 b) { return dot(a,a)<=dot(b,b) ? a : b; }
float3 triangle(float3 a,float3 b,float3 c) {
    float3 ab=b-a, ac=c-a, n=cross(ab,ac);
    float nn=dot(n,n);
    if (nn>0 && dot(cross(ab,-a),n)>=0 && dot(cross(c-b,-b),n)>=0 && dot(cross(-ac,-c),n)>=0)
        return n*(dot(n,a)/nn);
    return closer(segment(a,b),closer(segment(b,c),segment(c,a)));
}
float3 evaluateFields(uint fieldCount,float3 p,float3 v,float3 total,
                      uint mode,uint i,uint count,float dt) {
    Push sum={float3(0),float3(0),0,0};
#ifndef PARTICLE_RECEIVERS
    float3 guided=0;
    float coupling=0;
    float guideWeight=0, coverage=0;
    p+=vertex(0);
#endif
    for (uint field=0;field<fieldCount;++field) {
        uint r=field*32;
        uint type=records[r], shape=records[r+1];
#if defined(PARTICLE_RECEIVERS) && !defined(PARTICLE_DYNAMICS)
        uint lo=records[r+3], hi=records[r+4];
        if ((lo|hi)!=0 && ids[2*i]==lo && ids[2*i+1]==hi) {
            total=0;
            sum.force=sum.magnetic=0; sum.resistance=0;
            break;
        }
#endif
        if (type==0) continue;
        float weight=asfloat(records[r+9]), size=asfloat(records[r+13]);
        float3 origin=triple(r+15), axis=triple(r+18);
        uint geo=records[r+28], vertices=records[r+29];
#ifndef PARTICLE_RECEIVERS
        if (type==10 && shape==7) {
            // Surface guide. Triangle positions alternate with vertex velocities.
            float best=3.402823466e38;
            float3 target=0;
            for(uint h=0;h<vertices;h+=6) {
                uint k=geo+3*h;
                float3 a=vertex(k)-p,b=vertex(k+3)-p,c=vertex(k+6)-p;
                float3 d=triangle(a,b,c);
                float distance2=dot(d,d);
                if(distance2>=best) continue;
                float3 n=cross(b-a,c-a);
                float nn=dot(n,n);
                if(nn<=0) continue;
                best=distance2;
                float u=dot(cross(b-d,c-d),n)/nn;
                float t=dot(cross(c-d,a-d),n)/nn;
                target=u*vertex(k+9)+t*vertex(k+12)+(1-u-t)*vertex(k+15);
            }
            if(best<size*size) {
                float influence=1-smoothstep(asfloat(records[r+10]),size,sqrt(best));
                float blend=1-exp(-weight*influence*dt);
                float modeValue=asfloat(records[r+11]);
                if(influence<=0) continue;
                if(modeValue==0) {
                    guideWeight+=influence;
                    guided=lerp(guided,target,influence/guideWeight);
                } else {
                    // Select only in the overlap. Preserve each guide on the
                    // rest of its band so a faint edge cannot take over.
                    float3 selected=target;
                    if(modeValue==2) selected=select(abs(guided)<abs(target),guided,target);
                    if(modeValue==3) selected=select(abs(guided)>abs(target),guided,target);
                    float overlap=coverage*influence;
                    guideWeight=coverage+influence-overlap;
                    guided=(guided*(coverage-overlap)+target*(influence-overlap)+selected*overlap)/guideWeight;
                }
                coverage=max(coverage,influence);
                coupling=max(coupling,blend);
            }
            continue;
        }
#endif
        if (type==13) {
            uint3 dims=uint3(vertex(geo));
            float3 x=(p-origin)/size;
#ifndef PARTICLE_RECEIVERS
            // Parent values live at cell centres. Extend the edge samples
            // through the remaining half cell, up to the actual cage.
            if (any(x<-.5) || any(x>float3(dims)-.5)) continue;
            x=clamp(x,0.,float3(dims-1));
#endif
            if (all(x>=0) && all(x<=float3(dims-1))) {
                uint3 base=uint3(floor(x));
                float3 f=x-float3(base);
                float3 force=0;
                for (uint corner=0;corner<8;++corner) {
                    uint3 bit=uint3(corner,corner>>1,corner>>2)&1u;
                    uint3 cell=min(base+bit,dims-1);
                    float3 w=lerp(1-f,f,float3(bit));
                    uint index=cell.x+dims.x*(cell.y+dims.y*cell.z);
                    force+=vertex(geo+3+3*index)*(w.x*w.y*w.z);
                }
#ifdef PARTICLE_RECEIVERS
                total+=force*(weight*asfloat(records[r+10]));
#else
                guided=force;
                coupling=1-exp(-weight*dt);
#endif
            }
            continue;
        }
        FieldSettings settings=fieldAt(field);
        bool points=shape>=shapePoints && shape<=shapeParticlePlane;
#ifdef PARTICLE_DYNAMICS
        const uint stride=9;
        Receiver receiver={v,sizes[i],i,uint(mode==3)};
#else
        const uint stride=6;
#ifdef PARTICLE_RECEIVERS
        Receiver receiver={v,0,ids[2*i],0};
#else
        Receiver receiver={v*(fluidSight/asfloat(payload[3])),0,0,0};
#endif
#endif
        uint sources=points ? 3*vertices/stride : 1, first=0;
        bool paired=type==fieldHarmonic && shape==shapePoints;
#ifdef PARTICLE_DYNAMICS
        paired=points && sources>0 && type==fieldHarmonic && asfloat(payload[geo+8])!=0;
#endif
        if(paired && sources>0) {
            first=min(pairedSource(receiver.number,sources),sources-1);
            sources=first+1;
        }
        for (uint j=first;j<sources;++j) {
            FieldPlace place=placeOf(field,p);
            place.source=j;
            if (points) {
                uint row=geo+stride*j;
#ifdef PARTICLE_DYNAMICS
                if(asfloat(payload[row+7])==0) continue;
                place.sourceSize=asfloat(payload[row+6]);
#endif
                place.reach=p-vertex(row);
                place.normal=vertex(row+3);
            } else if (shape>=shapeSurface) {
                float best=3.402823466e38;
                bool edge=shape>=shapeEdges;
                for (uint h=0;h<vertices;h+=edge ? 2 : 3) {
                    uint a0=geo+3*h;
                    float3 a=vertex(a0)-p,b=vertex(a0+3)-p,c=edge ? a : vertex(a0+6)-p;
                    float3 d=edge ? -segment(a,b) : -triangle(a,b,c);
                    if (dot(d,d)<best) {
                        best=dot(d,d);
                        place.reach=d;
                        place.normal=unit(edge ? a-b : cross(b-a,c-a));
                    }
                }
            }
            float share=fieldShare(settings,place);
            if (!(share>0)) continue;
#ifdef PARTICLE_RECEIVERS
            if (mode==1) {
                float3 query=(records[r+6]&4)!=0 ? p-axis*dot(axis,p) : p;
                uint a=4*(i*sources+j);
                result[a]=query.x; result[a+1]=query.y; result[a+2]=query.z; result[a+3]=1;
                continue;
            }
            if (type==fieldTexture || type==fieldFluidFlow) {
                uint s=4*(mode==2 ? i*sources+j : field*count+i);
                place.looked=float4(samples[s],samples[s+1],samples[s+2],samples[s+3]);
            }
#endif
            Push push=fieldPush(settings,place,receiver,share);
            sum.force+=push.force; sum.resistance+=push.resistance; sum.quadratic+=push.quadratic; sum.magnetic+=push.magnetic;
        }
    }
#ifdef PARTICLE_RECEIVERS
#ifndef PARTICLE_DYNAMICS
    if (mode==4) {
        uint b=3*(count+i);
        result[6*count+i]=sum.resistance;
        result[b]=sum.magnetic.x; result[b+1]=sum.magnetic.y; result[b+2]=sum.magnetic.z;
        return total+sum.force;
    }
#endif
    return total+sum.force-v*sum.resistance+cross(v,sum.magnetic);
#else
    float3 kick=fluidKick(sum,v,dt,asfloat(payload[3]),asfloat(payload[4]));
    return lerp(kick,guided-v,coupling);
#endif
}
