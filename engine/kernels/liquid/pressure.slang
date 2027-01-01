// SPDX-License-Identifier: MIT OR Apache-2.0
// Single precision correction. The host checks the full double residual.
struct Task { uint op,start,count,water; };
struct Node { uint peer[6]; float w[6]; float vent; uint parent; };
struct Children { uint index[8]; };
struct Status { float rho,beta,alpha,worst,violation; };
[[vk::binding(0,0)]] StructuredBuffer<Task> task;
[[vk::binding(1,0)]] StructuredBuffer<Node> mesh;
[[vk::binding(2,0)]] StructuredBuffer<Children> members;
[[vk::binding(3,0)]] StructuredBuffer<float4> initial;
[[vk::binding(4,0)]] RWStructuredBuffer<float> rhs;
[[vk::binding(5,0)]] RWStructuredBuffer<float> z;
[[vk::binding(6,0)]] RWStructuredBuffer<float> tmp;
[[vk::binding(7,0)]] RWStructuredBuffer<float> inverse;
[[vk::binding(8,0)]] RWStructuredBuffer<float> direction;
[[vk::binding(9,0)]] RWStructuredBuffer<float> product;
[[vk::binding(10,0)]] RWStructuredBuffer<float> correction;
[[vk::binding(11,0)]] RWStructuredBuffer<float2> sums;
[[vk::binding(12,0)]] RWStructuredBuffer<Status> state;
[[vk::binding(13,0)]] StructuredBuffer<uint> wall;
[[vk::binding(14,0)]] RWStructuredBuffer<float> load;
[[vk::binding(15,0)]] StructuredBuffer<float> kick;
[[vk::binding(16,0)]] RWStructuredBuffer<float> rigid;

float diagonal(Node a) {
    float d=a.vent;
    [unroll] for(uint j=0;j<6;++j) d+=a.w[j];
    return d;
}

static const uint none=0xffffffff;
groupshared float2 parts[128];
float2 combine(float2 a,float2 b,bool peak) { return peak ? max(a,b) : a+b; }
void reduce(uint k,uint lane,uint op,uint groups,float2 x) {
    bool peak=op==15 || op==16;
    if(op==10 || op==14 || op==16) {
        for(uint j=lane;j<groups;j+=128) x=combine(x,sums[j],peak);
    }
    parts[lane]=x;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint w=64;w>0;w>>=1) {
        if(lane<w) parts[lane]=combine(parts[lane],parts[lane+w],peak);
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0) {
        float2 y=parts[0];
        if(op==10) {
            state[0].beta=state[0].rho>0 ? y.x/state[0].rho:0;
            state[0].rho=y.x;
        } else if(op==14) state[0].alpha=y.x>0 ? state[0].rho/y.x:0;
        else if(op==16) {
            state[0].worst=y.x;
            state[0].violation=y.y;
        } else sums[k/128]=y;
    }
}

[shader("compute")]
[numthreads(128,1,1)]
void liquid_pressure(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    const Task t=task[0];
    uint k=128*(group.x+1024*group.y)+lane;
    uint i=t.start+k;
    uint op=t.op;
    if(op==10 || op==14 || op==16) {
        reduce(k,lane,op,t.count,0);
        return;
    }
    // A rectangular dispatch may have unused groups in its final row.
    // Every lane in the last live group still participates in reduction.
    if(group.x+1024*group.y>=(t.count+127)/128) return;
    float2 pair=0;
    if(k<t.count) {
        if(op==0) {
            float d=diagonal(mesh[i]);
            inverse[i]=d>0 ? (2./3.)/d : 0.;
            if(i<t.water) {
                float4 f=initial[i];
                inverse[i]=f.z>0 ? (d>0 ? (2./3.)/d : .5) : 0.;
                rhs[i]=f.x;
                direction[i]=0;
                correction[i]=0;
                rigid[i]=0;
            }
            if(i==0) state[0]=(Status)0;
        } else if(op==1) {
            z[i]=rhs[i]*inverse[i];
        } else if(op==2 || op==4 || op==5 || op==8) {
            // Restrict the residual, or smooth once with diagonal damping.
            Node a=mesh[i];
            float v=rhs[i];
            bool reverse=op==5 || op==8;
            float u=reverse ? tmp[i]:z[i];
            v-=a.vent*u;
            [unroll] for(uint j=0;j<6;++j)
                v+=a.w[j]*((reverse ? tmp[a.peer[j]] : z[a.peer[j]])-u);
            if(op==2) tmp[i]=inverse[i]>0 ? v:0;
            else if(reverse) z[i]=u+inverse[i]*v;
            else tmp[i]=u+inverse[i]*v;
        } else if(op==3) {
            Children child=members[i-t.water];
            float v=0;
            [unroll] for(uint j=0;j<8;++j) if(child.index[j]!=none) v+=tmp[child.index[j]];
            rhs[i]=v;
            z[i]=inverse[i]*v;
        } else if(op==6) {
            uint p=mesh[i].parent;
            float u=z[i];
            if(p!=none && inverse[i]>0) u+=1.6*z[p];
            tmp[i]=u;
        } else if(op==9) pair.x=z[i]*rhs[i];
        else if(op==11) direction[i]=z[i]+state[0].beta*direction[i];
        else if(op==12) load[i]=direction[wall[i]];
        else if(op==17) rigid[wall[i]]=kick[i];
        else if(op==13) {
            Node a=mesh[i];
            float u=direction[i];
            float v=a.vent*u+rigid[i];
            [unroll] for(uint j=0;j<6;++j) v+=a.w[j]*(u-direction[a.peer[j]]);
            product[i]=v;
            pair.x=v*direction[i];
        } else if(op==15) {
            float a=state[0].alpha;
            float q=correction[i]+a*direction[i];
            float r=rhs[i]-a*product[i];
            correction[i]=q;
            rhs[i]=r;
            pair.x=inverse[i]>0 ? abs(r):0;
            pair.y=inverse[i]>0 ? -(initial[i].y+q)*diagonal(mesh[i]):r;
        }
    }
    if(op==9 || op==13 || op==15) reduce(k,lane,op,0,pair);
}
