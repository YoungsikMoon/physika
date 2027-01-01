// SPDX-License-Identifier: MIT OR Apache-2.0
// Transforming a lattice site into a body's local frame can round an
// endpoint off its wall. Include that endpoint in both the solid and
// the incident pressure link. Bound the tolerance on distant grids.
float endpointPadding(float3 site) {
    float extent=1.+max(abs(site.x),max(abs(site.y),abs(site.z)));
    return min(.0001,8.*1.1920929e-7*extent);
}
// Euclidean projection onto both contact half-spaces. Check the
// single active sets first. If both are required, invert the Gram
// matrix of the unit normals. Closing parallel walls have no feasible
// normal speed, so follow their mid-plane until the edge is clear.
float3 projectPair(float3 v,float3 n,float3 u,float3 m,float3 w,out float2 impulse) {
    float a=dot(n,u-v), b=dot(m,w-v);
    float t=clamp(dot(n,m),-1.,1.);
    impulse=float2(max(0.,a),0);
    if(t*impulse.x>=b) return v+n*impulse.x;
    impulse=float2(0,max(0.,b));
    if(t*impulse.y>=a) return v+m*impulse.y;
    float det=1.-t*t;
    if(det<=1.e-6) {
        float dv=t<0 ? .5*(a-b) : max(a,b);
        impulse=float2(max(0.,dv),max(0.,-dv));
        // Nearly opposed is not exactly opposed. Use the normal of
        // the wall that receives the load for both sides of the pair.
        return v+n*impulse.x+m*impulse.y;
    }
    impulse=float2(a-t*b,b-t*a)/det;
    return v+((a-t*b)*n+(b-t*a)*m)/det;
}
float3 projectPair(float3 v,float3 n,float3 u,float3 m,float3 w) {
    float2 ignored;
    return projectPair(v,n,u,m,w,ignored);
}
// The Euclidean projection lies on one of the three pair solutions
// unless all three planes bind. In that case solve their intersection.
// Keep the active normal coefficients to return each wall its impulse.
float3 constrainedVelocity(float3 v,float3 n,float3 u,float3 m,float3 w,float3 l,float speed,
                           out float3 impulse) {
    float2 pair;
    float3 q=projectPair(v,n,u,m,w,pair);
    impulse=float3(pair,0);
    if(dot(q,l)>=speed) return q;
    float3 z=speed*l;
    float3 a=projectPair(v,n,u,l,z,pair);
    if(dot(a-w,m)>=0) {
        impulse=float3(pair.x,0,pair.y);
        return a;
    }
    float3 b=projectPair(v,m,w,l,z,pair);
    if(dot(b-u,n)>=0) {
        impulse=float3(0,pair);
        return b;
    }
    float3 axis=cross(n,m);
    float det=dot(axis,l);
    if(abs(det)<1.e-6) return q;
    float3 result=(dot(n,u)*cross(m,l)+dot(m,w)*cross(l,n)+speed*axis)/det;
    float3 dv=result-v;
    impulse=float3(dot(dv,cross(m,l)),dot(dv,cross(l,n)),dot(dv,axis))/det;
    return result;
}
float3 constrainedVelocity(float3 v,float3 n,float3 u,float3 m,float3 w,float3 l,float speed) {
    float3 ignored;
    return constrainedVelocity(v,n,u,m,w,l,speed,ignored);
}
