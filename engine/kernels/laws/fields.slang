// SPDX-License-Identifier: MIT OR Apache-2.0
// Laws 2 to 5: what a force field does to whatever stands in it.
// Measured by fields.py and shapes.py, on Blender 5.2.1 and 4.5.18 with the same results. Numbers below are from there.
#include "fluid.h"

// The kinds and shapes have the numbers of world/forces.cpp.
static const uint fieldForce=1, fieldWind=2, fieldVortex=3, fieldMagnet=4, fieldHarmonic=5, fieldCharge=6,
                  fieldLennardJones=7, fieldTurbulence=8, fieldDrag=9, fieldGuide=10, fieldTexture=11, fieldFluidFlow=12;
static const uint shapePoint=0, shapeLine=1, shapePlane=2, shapePoints=3, shapeParticlePoint=4, shapeParticleLine=5,
                  shapeParticlePlane=6, shapeSurface=7, shapeCurve=8, shapeEdges=9, shapeCurveEdges=10;
static const uint falloffSphere=0, falloffTube=1, falloffCone=2;

struct FieldSettings {
    uint kind, shape, falloff;
    int side;            // 1: only where the axis points, -1: only behind, 0: both
    bool inverseSquare;  // Gravitation
    bool flat;           // Turbulence: in world coordinates. Texture: no push along the axis
    uint seed;           // another one each frame
    float rate;          // frames a second of the scene, 1 for particles
    float weight, strength, damping, flow, size, noise;
    float3 distance;     // least, greatest (below 0: none), power
    float3 radial;       // the same for tube (m) and cone (degrees)
    uint permutation;    // for perlin()
};
// A receiver and one source of the field. Metres, world axes. Directions have length 1.
struct FieldPlace {
    float3 at;           // the receiver
    float3 centre;       // from the field's object to it
    float3 axis;         // Z of the object
    float3 reach;        // from the nearest place of the source to the receiver
    float3 normal;       // of the source there. Where it has none, the axis
    float sourceSize;    // radius of the particle that is the source, else 0
    uint source;         // which of the field's sources it is
    float4 looked;       // Texture, Fluid Flow: what the host found there (xyz) and how much of it (w)
};
struct Receiver {
    float3 velocity;     // m/s
    float size;          // radius of a particle, else 0
    uint number;         // which one it is
    uint stage;          // 0, and 1 when a step asks a second time
};
// force - velocity*resistance + cross(velocity,magnetic) acts on the receiver.
struct Push {
    float3 force, magnetic;
    float resistance;    // never below 0
    float quadratic;     // fluid drag per unit of observed speed
};

// Particles that are sources carry the field along. What is measured from the object otherwise is measured from them.
bool carried(FieldSettings f) { return f.shape>=shapeParticlePoint && f.shape<=shapeParticlePlane; }

// Law 2. How much of the field arrives: weight times falloff. 0 where it doesn't act.
// The manual: 1/(r-least+1)^power, all of it within the least distance and nothing beyond the greatest.
float falloff(float r,float3 range) {
    return range.y>=0 && r>range.y ? 0 : pow(1+max(0.,r-range.x),-range.z);
}
// Sphere takes the distance from the source: 1.04, .67 and .8 m from a point, a line and a plane. Tube and Cone take the distance along
// the axis, on both sides, and across it or the angle from it, 0 to 180 degrees. Of a surface the axis is the normal of the nearest place.
float fieldShare(FieldSettings f,FieldPlace p) {
    float3 way=carried(f) ? p.reach : p.centre;
    float along=dot(way,p.normal), across=length(way-p.normal*along);
    if(f.side*along<0) return 0;
    if(f.falloff==falloffSphere) return f.weight*falloff(length(p.reach),f.distance);
    float aside=f.falloff==falloffTube ? across : (across>0 || along<0 ? degrees(atan2(across,along)) : 0);
    return f.weight*falloff(abs(along),f.distance)*falloff(aside,f.radial);
}
// Law 3. Harmonic between two sets of points with Multiple Springs off: the one source that this receiver hangs on.
uint pairedSource(uint receiver,uint sources) {
    return receiver%sources;
}
// Perlin's noise as he adds it up (An Image Synthesizer, 1985): waves of length 1, half as strong ones of half the length and so on. Three
// are enough to agree with the measured likeness of two pushes over their distance (waves.py), .77, .57, .37, .22, .10 and 0 at .19, .31,
// .44, .56, .69 and .81 of Size: .78, .55, .37, .21, .10, .01. One alone is too smooth, .88 and .68 at the first two. The root of the
// mean square is .31, and .57 of that is the .176 measured.
float waves(uint permutation,float3 p) {
    return perlin(permutation,p)+.5*perlin(permutation,2*p+7.39)+.25*perlin(permutation,4*p+20.09);
}
// Law 4. `share` is above 0.
Push fieldPush(FieldSettings f,FieldPlace p,Receiver r,float share) {
    Push push={float3(0),float3(0),0,0};
    float strength=f.strength;
    // Even, new for each receiver, source, frame and stage, and it fades with the field. With the mean and the width that are measured for
    // Noise 1, at any strength: .17 and a standard deviation of .367.
    if(f.noise>0) strength+=f.noise*(noiseMean+noiseWidth*(2*uniform(f.seed,r.number,drawNoise,2*p.source+r.stage)-1));
    float s=strength*share, distance=length(p.reach);
    float3 outward=unit(p.reach), way=carried(f) ? p.reach : p.centre;
    bool point=f.shape==shapePoint || f.shape==shapeParticlePoint;
    // Flow is a drag towards the field's own stream, whose speed is strength over flow. It fades with the field: 1, .5 and .25 of it at a share
    // of the same. Harmonic and Drag have parts of their own that go with the velocity, and Texture has no stream.
    if(f.kind!=fieldHarmonic && f.kind!=fieldDrag && f.kind!=fieldTexture) push.resistance=max(0.,f.flow)*share;

    if(f.kind==fieldForce) {
        push.force=outward*s;
        if(f.inverseSquare) {
            // Newton: 1/r^2, on top of the falloff. Two balls come no nearer than they touch, and within the least distance it is as strong as there.
            float near=max(distance,max(f.distance.x,r.size+p.sourceSize));
            push.force=near>0 ? push.force/(near*near) : float3(0);
        }
    } else if(f.kind==fieldWind) {
        push.force=p.normal*s;
    } else if(f.kind==fieldVortex) {
        if(point) {
            // Around the axis, and stronger with the distance from the source: r = .1, 1, 4 m push with .1, 1, 4 N.
            push.force=unit(cross(p.normal,p.reach))*(s*distance);
        } else {
            // Air that turns like a wheel, s radians a second. It drags with 1 N s/m and pulls inward with what keeps 1 kg on its circle, as the
            // pressure in a turning fluid does (Maxey and Riley 1983: the force on a small sphere has the acceleration of the stream in it).
            float3 arm=way-p.axis*dot(p.axis,way);
            push.force=cross(p.axis,arm)*s-arm*(s*s);
            push.resistance+=1;
        }
    } else if(f.kind==fieldMagnet) {
        // Point and line are a current along the axis: B goes round it (Biot and Savart). The others are a magnet whose B stands on the face.
        bool current=point || f.shape==shapeLine || f.shape==shapeParticleLine;
        push.magnetic=(current ? unit(cross(p.normal,way)) : p.normal)*s;
    } else if(f.kind==fieldHarmonic) {
        push.force=outward*(s*(f.size-distance));
        // Damping 1 is critical for 1 kg. Taken from the spring that arrives, it stays so in the falloff.
        push.resistance=2*max(0.,f.damping)*sqrt(abs(s));
    } else if(f.kind==fieldLennardJones) {
        // From the 12-6 potential, 0 where the two balls touch. As measured it pulls beyond and is gone at three diameters. Nearer it pushes with
        // the strength at most: the textbook's wall would throw a particle out of any step.
        float touch=r.size>0 && p.sourceSize>0 ? r.size+p.sourceSize : 0;
        float q=touch>0 ? touch/max(distance,.5*touch) : 0, q6=q*q*q*q*q*q;
        push.force=outward*(s*min(1.,q*q6*(q6-1)));
    } else if(f.kind==fieldTurbulence) {
        float3 at=(f.flat ? p.at : p.centre)/(f.size>0 ? f.size : 1);
#ifdef PARTICLE_RECEIVERS
        push.force=float3(waves(f.permutation,at),waves(f.permutation,at+float3(31.41,59.26,53.58)),
                          waves(f.permutation,at+float3(97.93,23.84,62.64)))*(s*.57);
#else
        // Incompressible flow needs a solenoidal driving field. Equal-amplitude
        // Arnold-Beltrami-Childress flow (Dombre et al., JFM 1986). Each component
        // has unit RMS and is independent of its own coordinate. The directional
        // mean correlation first vanishes at pi/k, .81 Size in waves.py.
        float3 phase=3.88*at;
        push.force=(sin(phase.zxy)+cos(phase.yzx))*(stirringRms*s);
#endif
    } else if(f.kind==fieldDrag) {
        // A linear and a quadratic part. `rate` is there for the reason below.
#ifdef PARTICLE_RECEIVERS
        push.resistance=max(0.,f.damping*share+s*f.rate*length(r.velocity));
#else
        push.resistance=max(0.,f.damping*share);
        push.quadratic=max(0.,s*f.rate);
#endif
    } else if(f.kind==fieldGuide) {
        // Leads particles along a curve. Bodies and smoke have no way along it and are pushed off, with 1 N for each metre from it. Measured by
        // guide.py: neither Strength nor weight nor the power of the falloff changes that, only where the field ends, its side and Flow.
        push.force=p.reach;
    } else if(f.kind==fieldTexture || f.kind==fieldFluidFlow) {
        push.force=p.looked.xyz*(p.looked.w*s);
    }
    // For a rigid body the strength is what it gets in a frame: Wind 100 gives 1 kg 4.17 m/s2 at 24 and 1.67 at 60 frames a second, and it sees
    // speeds in metres a frame. So a quadratic Drag grows with the rate, and what is linear in the velocity doesn't know of it.
    // A Texture is the exception: a slope of .5 a metre pushes with .5 N for each of its strength at any rate.
    if(f.kind!=fieldTexture) push.force/=f.rate;
    else if(f.flat) {
        // In the plane of the source. Points of a mesh have their own: 8 corners push as hard as 8 (1-1/3), field_checks in test_headless.py.
        float3 face=f.shape>=shapeSurface ? p.axis : p.normal;
        push.force-=face*dot(face,push.force);
    }
    return push;
}
#ifndef PARTICLE_RECEIVERS
// Law 5. How much a field changes the velocity of gas or liquid in dt, m/s.
// push: the sum over all fields, for fluidSight/extent*v. extent: longest side of the domain, m. rate: frames a second.
// Rotate in the magnetic field for one half step on either side of nonlinear drag.
float3 turnFluid(float3 v,float3 axis,float angle) {
    float3 parallel=axis*dot(axis,v);
    return parallel+(v-parallel)*cos(angle)+cross(v,axis)*sin(angle);
}
float3 fluidKick(Push push,float3 v,float dt,float extent,float rate) {
    float gain=fluidGain*rate*rate*fluidSight/extent, k=gain*push.resistance;
    float3 a=unit(push.force)*fluidAcceleration(length(push.force),extent,rate);
    float w=gain*length(push.magnetic), left=exp(-k*dt);
    float3 axis=unit(push.magnetic);
    if(push.quadratic>0) {
        // Exact scalar flow of du/dt = |a| - k u - b u^2 (Riccati). Apply its two
        // nonnegative weights to the incoming vector and the drive separately.
        // Equality holds along the drive. The triangle inequality bounds all other speeds.
        float b=gain*push.quadratic*fluidSight/extent;
        float root=sqrt(.25*k*k+b*length(a));
        float t=root*dt>1e-3 ? tanh(root*dt)/root : dt;
        float3 incoming=turnFluid(v,axis,.5*w*dt);
        float speed=length(v), denominator=1+t*(.5*k+b*speed);
        // Dampen the departure from the aligned solution with its integrating
        // factor exp(-integral(k+b*u)). Even an opposing stream must forget
        // its original direction in a long step. Evaluate sech without overflow.
        float e=exp(-root*dt);
        float memory=exp(-.5*k*dt)*(2*e/(1+e*e));
        float aligned=max(0.,1-.5*k*t);
        memory=length(a)>0 ? min(memory,aligned) : aligned;
        float3 driven=(memory*incoming+(aligned-memory)*speed*unit(a)+t*a)/denominator;
        return turnFluid(driven,axis,.5*w*dt)-v;
    }
    // Exact linear drag and magnetic rotation. What dt seconds make of a push that starts to decay (whole) and to turn (straight, aside).
    float whole=k*dt>1e-3 ? (1-left)/k : dt*(1-.5*k*dt), straight=whole, aside=0;
    float c=left*cos(w*dt), s=left*sin(w*dt);
    if(w*dt>1e-3) {
        straight=(k*(1-c)+w*s)/(k*k+w*w);
        aside=(w*(1-c)-k*s)/(k*k+w*w);
    }
    float3 vAlong=axis*dot(axis,v), vAcross=v-vAlong, aAlong=axis*dot(axis,a), aAcross=a-aAlong;
    float3 next=vAlong*left+aAlong*whole+vAcross*c+cross(vAcross,axis)*s+aAcross*straight+cross(aAcross,axis)*aside;
    return next-v;
}
#endif
