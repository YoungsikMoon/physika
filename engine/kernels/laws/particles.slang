// SPDX-License-Identifier: MIT OR Apache-2.0
// Laws 6 to 9: what slows, shakes and holds a particle. Measured by particles.py.

// Law 6. Drag is c |v| v against the velocity. This is c, kg/m. size: radius, m.
// The drag of a body goes with its cross section: c = cd rho/2 pi r^2. Measured is c = setting r^2 (.0625, .25 and 1.00 for .25 at .5 m,
// 1 at .5 m and 1 at 1 m, for any mass), so a setting of 1 is about a ball in air: .47*1.2/2*pi = .89.
float dragCoefficient(float setting,float size) {
    return setting*size*size;
}
// Law 7. The share of its velocity that a particle loses to Damp in dt seconds, 0 to 1.
// Exponential decay. In a time step of .04 s, Blender's default, it takes the setting: .05, .1, .5 and 1 measured.
float dampedShare(float setting,float dt) {
    if(setting>=1) return dt>0 ? 1 : 0;
    return 1-pow(1-setting,25*dt);
}
// Law 8. Brownian: a random force, N. stage 0 and 1 in the two halves of a step.
// Langevin (1908): what it adds to the velocity spreads with the root of time, so the force goes with 1/sqrt(dt). Measured for steps of
// .04 s: an even spread of half the setting either way (.0115 m/s after one step at 1, .0603 after 25), over the mass.
float3 brownianForce(float setting,uint seed,uint particle,uint stage,float dt) {
    if(!(dt>0)) return float3(0);
    uint k=3*stage;
    float3 u=float3(uniform(seed,particle,drawBrown,k),uniform(seed,particle,drawBrown,k+1),uniform(seed,particle,drawBrown,k+2));
    return (u-.5)*(setting*sqrt(.04/dt));
}
// Law 9. A particle meets a sticky wall (stickiness above 0) at `approach` m/s. How fast it leaves along the normal, 0: it stays.
// The impulse of a bounce is (1+e) times the approach. Glue takes `stickiness` m/s off the approach that makes it. Measured with e = 1
// and .5: 8 m/s leaves at 7, 6 and 2 for a stickiness of .5, 1 and 3, and at 3.25 and 2.5. It stays below s (1+e)/e.
float stickyRebound(float approach,float restitution,float stickiness) {
    return max(0.,(1+restitution)*(approach-stickiness)-approach);
}
