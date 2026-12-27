// SPDX-License-Identifier: MIT OR Apache-2.0
// Position multiplier times the distance gradient, before mass weighting.
float3 distanceImpulse(float3 d,float l,float error,float mobility,float compliance,float dt) {
    return d*(error/(l>1e-12?l:1e-12))/(mobility+compliance/(dt*dt));
}
