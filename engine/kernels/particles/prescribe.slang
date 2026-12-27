// SPDX-License-Identifier: MIT OR Apache-2.0
// A fixed-life keyed burst shares the current Hermite interval.
[[vk::binding(0,0)]] StructuredBuffer<uint> params;
[[vk::binding(1,0)]] StructuredBuffer<float> fromP;
[[vk::binding(2,0)]] StructuredBuffer<float> fromV;
[[vk::binding(3,0)]] StructuredBuffer<float> toP;
[[vk::binding(4,0)]] StructuredBuffer<float> toV;
[[vk::binding(5,0)]] RWStructuredBuffer<float> outP;
[[vk::binding(6,0)]] RWStructuredBuffer<float> outV;

[shader("compute")]
[numthreads(128,1,1)]
void particle_prescribe(uint3 tid:SV_DispatchThreadID) {
    uint i=params[1]+tid.x;
    if(i>=params[0]) return;
    uint a=3*(i%params[2]);
    for(uint axis=0;axis<3;axis++) {
        uint b=3*(i%params[3])+axis;
        float u=asfloat(params[4]),seconds=asfloat(params[5]);
        float start=fromP[a+axis],d=toP[b]-start,va=fromV[a+axis],vb=toV[b];
        float p=start+d*(u*u*(3-2*u))+(va*(1-u)-vb*u)*(seconds*u*(1-u));
        float v=d*(6*u*(1-u)/seconds)+va*((1-u)*(1-3*u))+vb*(u*(3*u-2));
        outP[3*i+axis]=p;
        outV[3*i+axis]=v;
    }
}
