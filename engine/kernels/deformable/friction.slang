// SPDX-License-Identifier: MIT OR Apache-2.0
// Limit tangential
// displacement by the Coulomb cone over the same interval as the slip.
float3 meshFriction(float mu,float3 n,float depth,float3 slip) {
    float3 tangent=slip-n*dot(slip,n);
    return tangent*saturate(mu*depth/max(length(tangent),1e-12));
}
