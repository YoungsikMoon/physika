// SPDX-License-Identifier: MIT OR Apache-2.0
// Law 1: random numbers. pcg4d by Jarzynski and Olano, Hash Functions for GPU Rendering, JCGT 9(3), 2020.

// `what` keeps the uses apart.
static const uint drawNoise=1, drawBrown=2, drawWander=3, drawRule=4, drawSide=5;

// A number from 0 up to but not 1, evenly spread. The same four numbers give the same one, on every device.
float uniform(uint seed,uint who,uint what,uint draw) {
    uint4 v=uint4(seed,who,what,draw)*1664525u+1013904223u;
    for(uint round=0;round<2;++round) {
        v.x+=v.y*v.w; v.y+=v.z*v.x; v.z+=v.x*v.y; v.w+=v.y*v.z;
        if(round==0) v=v^(v>>16);
    }
    return float(v.x>>8)*(1./16777216.);
}
