// SPDX-License-Identifier: MIT OR Apache-2.0
// Law 5. Read by Slang and C++, so only what both know.
// From measurement (smoke.py). In a domain full of smoke a Wind of 1 adds .2 m/s each frame, at 24 and at 48 frames a
// second, at 1, 2 and 4 m, at 32 and 64 cells. With Flow or Drag the smoke ends at the speed at which push and drag balance if
// they see .4 of its speed over the longest side of the domain. At 2 m that is .415 m/s with a linear Drag of .5 (.417 by this law) and
// .471 with a quadratic one of .2 (.466). A ball of smoke in Wind 4 with Flow 2 goes .42 m/s at 2 m and .83 at 4 m (.42 and .83).
#pragma once

// Per-axis RMS of the ABC field. Wind 1 adds .2 m/s per frame and
// Turbulence 1 adds .0266 at Size .5 in the filled box (smoke.py).
static const float stirringRms=.134f;
static const float fluidGain=.2f;  // m/s that 1 N adds in a frame of 1 s
static const float fluidSight=.4f; // m: a field sees the speed times this over the longest side
static const float noiseMean=.17f, noiseWidth=.64f; // law 4: Noise 1 adds the first to the strength, and up to the second either way

// m/s2 that a still cell gets from fields that push with `push`. Grows with push and has a limit.
// Blender stops at Wind 120, which in a frame of 2 m makes a speed of half a domain a frame. Here the same is reached smoothly,
// and it goes with the domain, since that is what a cell must not cross in one go.
inline float fluidAcceleration(float push,float extent,float rate) {
    float most=.5f*extent*rate*rate;
    float x=(push<1e20f ? push : 1e20f)*(fluidGain*rate*rate/most);
    x=x<1e6f ? x : 1e6f;
    return most*x/sqrt(1+x*x);
}
