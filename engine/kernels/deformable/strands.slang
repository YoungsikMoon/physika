// SPDX-License-Identifier: MIT OR Apache-2.0
// Each guide owns disjoint points. One invocation walks its joints in
// material order. All guides share one dispatch.
float3 rodVector(uint a) {
    return asfloat(uint3(elements[a],elements[a+1],elements[a+2]));
}
float3 transverse(float3 n,float3 t) {
    float3 d=n-t*dot(t,n);
    if(dot(d,d)<1e-12) d=cross(t,abs(t.x)<.8?float3(1,0,0):float3(0,1,0));
    return normalize(d);
}
// Rotation vector of a bend in the plane normal to the incoming edge.
// Both samples use this same tangent space, including through straight.
float3 bendRotation(float3 incoming,float3 outgoing) {
    float3 axis=cross(incoming,outgoing);
    float sine=length(axis);
    return axis*(atan2(sine,dot(incoming,outgoing))/max(sine,1e-30));
}
bool compactRods() {
    return elements[1]!=0 && elements[elements[1]+1]!=0;
}
// The axial XPBD system J M^-1 J^T + compliance/dt² is tridiagonal.
// An isolated edge sweep leaves the extension of a hanging rod in
// alternating cells. Reuse the twist scratch after the bend solve.
// The first segment has no incoming joint, so its bend slot holds 1/EA.
void stretchRod(uint first,uint count,float dt) {
    float inverseEA=asfloat(elements[first+9]);
    float3 previous=0;
    float inv=0,rhs=0;
    for(uint j=0;j<count;j++) {
        uint a=first+14*j,i=elements[a],u=elements[a+1];
        float3 d=pointAt(u)-pointAt(i);
        float l=length(d),target=asfloat(elements[a+2]);
        float3 t=d/max(l,1e-12);
        float left=weight[i]*dot(previous,t);
        float diagonal=weight[i]+weight[u]+target*inverseEA/(dt*dt)-left*left*inv;
        inv=diagonal>0 ? 1./diagonal : 0.;
        rhs=(target-l+left*rhs)*inv;
        elements[a+12]=asuint(inv);
        elements[a+13]=asuint(rhs);
        previous=t;
    }
    // Delay the shared endpoint until both incident impulses are
    // known. Every tangent must be evaluated on the unmodified chain.
    float3 next=0;
    for(uint k=count;k>0;k--) {
        uint a=first+14*(k-1),i=elements[a],u=elements[a+1];
        float3 d=pointAt(u)-pointAt(i);
        float3 t=d/max(length(d),1e-12);
        float lambda=asfloat(elements[a+13])+weight[u]*dot(t,next)*asfloat(elements[a+12]);
        float3 impulse=t*lambda;
        shift(u,pointAt(u),weight[u]*(impulse-next));
        next=impulse;
    }
    uint root=elements[first];
    shift(root,pointAt(root),-weight[root]*next);
}

void projectRod(uint guide,float dt,float begin,float frac,uint oldBase) {
    uint header=elements[1]+2+11*guide;
    uint first=elements[header],count=elements[header+1];
    float3 from=rodVector(header+2),to=rodVector(header+5);
    float3 normal=lerp(from,to,frac);
    float3 oldNormal=lerp(from,to,begin);
    // Spin is relative to the moving Bishop frame, omega is inertial.
    // Subtract the reference roll before prediction and add it back
    // when differencing corrected angles. Prescribed root spin stays zero.
    float3 edge=pointAt(elements[first+1])-pointAt(elements[first]);
    if(length(edge)<1e-12) return;
    float3 axis0=normalize(edge);
    float roll=0;
    uint tip=elements[first+1];
    if(weight[tip]>0 && rest[tip].goal==0) {
        // A mobile root has no prescribed roll. Carry its frame from
        // the previous projection, including through vertical tangents.
        // Segment zero has no incoming bend, so its direction slot is free.
        float3 prev=rodVector(first+6);
        if(dot(prev,prev)==0) prev=normalize(previousAt(oldBase+tip)-previousAt(oldBase+elements[first]));
        oldNormal=transverse(from,prev);
        normal=transverse(oldNormal-(prev+axis0)*(dot(oldNormal,axis0)
            /max(1+dot(prev,axis0),1e-6)),axis0);
        for(uint k=0;k<3;k++) {
            elements[header+2+k]=asuint(normal[k]);
            elements[first+6+k]=asuint(axis0[k]);
        }
    } else {
        float3 n0=transverse(oldNormal,axis0),n1=transverse(normal,axis0);
        roll=atan2(dot(axis0,cross(n0,n1)),dot(n0,n1));
    }
    // Each segment stores point IDs, length, inertia, spin, omega, rest
    // tangent, bend/twist compliance, rest twist and two elimination words.
    // Solve the implicit torsional chain with the root director prescribed.
    // The axial sweep borrowed both root words on the preceding step.
    elements[first+12]=0;
    elements[first+13]=0;
    // The diagonal includes rotational inertia and both joint stiffnesses.
    for(uint j=1;j<count;j++) {
        uint a=first+14*j;
        float mass=asfloat(elements[a+3])/(dt*dt);
        float left=1/asfloat(elements[a+10]);
        float right=j+1<count?1/asfloat(elements[a+24]):0;
        float diag=mass+left+right-left*asfloat(elements[a-2]);
        float rhs=mass*(asfloat(elements[a+4])-roll+dt*asfloat(elements[a+5]))
                 +left*(asfloat(elements[a-1])+asfloat(elements[a+11]));
        if(j+1<count) rhs-=right*asfloat(elements[a+25]);
        elements[a+12]=asuint(right/diag);
        elements[a+13]=asuint(rhs/diag);
    }
    float angle=0;
    for(uint k=count;k>1;k--) {
        uint a=first+14*(k-1);
        angle=asfloat(elements[a+13])+asfloat(elements[a+12])*angle;
        elements[a+5]=asuint((angle+roll-asfloat(elements[a+4]))/dt);
        elements[a+4]=asuint(angle);
    }
    for(uint j=0;j<count;j++) {
        uint a=first+14*j;
        uint b=elements[a],c=elements[a+1];
        float3 x=pointAt(b),y=pointAt(c);
        float l=length(y-x);
        if(l<1e-12) return;
        float3 t=(y-x)/l;
        if(j==0) normal=transverse(normal,t);
        else {
            uint u=elements[a-14];
            float3 z=pointAt(u);
            float h=max(length(x-z),1e-12);
            float3 incoming=(x-z)/h;
            // Relax the relative tangent rotation by exp(-rate*dt).
            // The angle gradients sum to zero and are perpendicular to
            // their edges. Rigid motion includes the prescribed root director.
            float rate=materials[owner[b]].angularDamping;
            if(rate>0) {
                float3 before=previousAt(oldBase+b)-previousAt(oldBase+u);
                float3 after=previousAt(oldBase+c)-previousAt(oldBase+b);
                // Carry the previous outgoing tangent into the new
                // incoming frame before comparing. This removes rigid
                // roll and preserves direction through a straight pose.
                float3 prev=before/max(length(before),1e-12);
                float3 next=after/max(length(after),1e-12);
                oldNormal=transverse(oldNormal,prev);
                float3 current=transverse(normal,incoming);
                float3 carried=incoming*dot(next,prev)+current*dot(next,oldNormal)
                    +cross(incoming,current)*dot(next,cross(prev,oldNormal));
                oldNormal=transverse(oldNormal-(prev+next)*(dot(oldNormal,next)
                    /max(1+dot(prev,next),1e-6)),next);
                float3 rotation=bendRotation(incoming,t)-bendRotation(incoming,carried);
                float change=length(rotation);
                float3 axis=rotation/max(change,1e-30);
                // Differentiate the rotation vector in polar coordinates.
                // Polar motion changes its length. Azimuthal motion turns
                // its axis, with scale theta/sin(theta) on the unit sphere.
                float3 plane=cross(incoming,t);
                float radius=length(plane);
                float3 gradient=cross(axis,incoming);
                if(radius>0) {
                    float3 n=plane/radius;
                    float theta=atan2(radius,dot(incoming,t));
                    gradient=dot(axis,n)*cross(n,t)
                        +dot(axis,cross(incoming,n))*(theta/radius)*n;
                }
                float3 ga=cross(cross(t,gradient),incoming)/h,gc=gradient/l,gb=-ga-gc;
                float inv=weight[u]*dot(ga,ga)+weight[b]*dot(gb,gb)+weight[c]*dot(gc,gc);
                if(inv>0) {
                    float impulse=(exp(-rate*dt)-1)*change/inv;
                    shift(u,z,weight[u]*impulse*ga);
                    shift(b,x,weight[b]*impulse*gb);
                    shift(c,y,weight[c]*impulse*gc);
                    z=pointAt(u); x=pointAt(b); y=pointAt(c);
                    h=max(length(x-z),1e-12); l=max(length(y-x),1e-12);
                    incoming=(x-z)/h; t=(y-x)/l;
                }
            }
            normal=transverse(normal,incoming);
            float spin=.5*(asfloat(elements[a-10])+asfloat(elements[a+4]));
            float3 d=cos(spin)*normal+sin(spin)*cross(incoming,normal);
            float3 r=rodVector(a+6);
            float3 target=d*r.x+cross(incoming,d)*r.y+incoming*r.z;
            // The gradient of the outgoing tangent is its transverse
            // projector divided by length. Transport the target with the
            // incoming edge via its infinitesimal rotation.
            float3 error=t-target;
            float magnitude=length(error);
            if(magnitude>1e-8) {
                float3 axis=error/magnitude;
                float3 ga=(axis*dot(incoming,target)-target*dot(incoming,axis))/h;
                float3 gc=(axis-t*dot(t,axis))/l;
                float3 gb=-ga-gc;
                float inv=weight[u]*dot(ga,ga)+weight[b]*dot(gb,gb)+weight[c]*dot(gc,gc);
                float impulse=-magnitude/(inv+asfloat(elements[a+9])/(dt*dt));
                shift(u,z,weight[u]*impulse*ga);
                shift(b,x,weight[b]*impulse*gb);
                shift(c,y,weight[c]*impulse*gc);
                // The bending energy also exerts an axial torque on curls.
                float coupling=dot(axis,cross(incoming,target));
                // Implicit angular response. The polar inertia of a fine
                // fibre is too small for an explicit bending torque.
                float mobility=1/asfloat(elements[a+3]);
                float rotation=-impulse*coupling*mobility;
                rotation/=1+coupling*coupling*mobility/(inv+asfloat(elements[a+9])/(dt*dt));
                elements[a+5]=asuint(asfloat(elements[a+5])+rotation/dt);
            }
            normal=transverse(normal-(incoming+t)*(dot(normal,t)/max(1+dot(incoming,t),1e-6)),t);
        }
    }
    stretchRod(first,count,dt);
}


// The point hierarchy bounds the compact density kernel, independent of
// the physical radius used by swept capsule contact.
uint guideOf(uint i) {
    if(elements[1]==0) return 0;
    return elements[elements[elements[1]]+i];
}
float neighborhoodRadius(uint i) {
    return guideOf(i)==0?rest[i].radius:.5*sqrt(rest[i].h2);
}
