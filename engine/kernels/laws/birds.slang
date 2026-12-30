// SPDX-License-Identifier: MIT OR Apache-2.0
// Laws 10 and 11: how a boid flies.
// Reynolds, Steering Behaviors for Autonomous Characters (GDC 1999) and Flocks, Herds, and Schools (SIGGRAPH 1987): each rule wants a
// velocity, and the bird steers by the difference from its own, as hard as it can. Numbers are measured by flight.py and
// birds.py, on Blender 5.2.1 and 4.5.18.

static const uint ruleSeparate=0, ruleFlock=1, ruleGoal=2, ruleAvoid=3, ruleAvoidCollision=4, ruleAverageSpeed=5,
                  ruleFollowLeader=6, ruleNone=7;
static const uint evaluateFuzzy=0, evaluateRandom=1, evaluateAverage=2;

struct Rule {
    uint kind;
    uint field;        // Goal, Avoid: 1 + the record of a Boid field that the target carries, 0: it carries none
    float3 target;     // Goal, Avoid, Follow Leader: where it is, m
    float3 velocity;   // the same: m/s, 0 without Predict
    float amount;      // Avoid: Fear Factor. Avoid Collision: Look Ahead, s. Follow Leader: Distance
    bool walls, birds; // Avoid Collision: Deflectors, Boids
    float speed, level, wander; // Average Speed
};
Rule ruleAt(uint r) {
    uint j=8*r;
    float3 a=asfloat(uint3(rules[j+1],rules[j+2],rules[j+3]));
    Rule rule;
    rule.kind=rules[j]&7;
    rule.field=rules[j]>>3;
    rule.target=a;
    rule.amount=asfloat(rules[j+4]);
    rule.velocity=asfloat(uint3(rules[j+5],rules[j+6],rules[j+7]));
    rule.walls=a.x>0; rule.birds=a.y>0;
    rule.speed=a.x; rule.level=a.y; rule.wander=a.z;
    return rule;
}
struct FlockSettings {
    float maxSpeed;       // m/s
    float maxGain;        // Max Air Acceleration times maxSpeed
    float personalSpace;  // in radii
    float maxTurn;        // Max Air Angular Velocity times pi
    float banking, pitch, landing, fuzziness;
    uint evaluation, rules;
    float3 gravity;       // m/s2
    uint seed;            // another one each frame
};
FlockSettings flock() {
    FlockSettings s={f(14),f(15),f(16),f(22),f(23),f(24),f(25),f(21),cfg[20],cfg[29],float3(f(17),f(18),f(19)),cfg[27]};
    return s;
}
// What a bird keeps from step to step: rotation (w x y z), heading, and six numbers that are 0 at birth, for whatever the laws need.
uint birdAt(uint i) { return 13*i; }
float3 headingOf(uint i) { return memory3(birdAt(i)+4); }

static const float still=.1;    // of the greatest speed: a slower bird hovers and may go any way
static const float settling=.1; // s in which it takes up an attitude
// A front-biased neighbourhood (Reynolds 1987). Measured by neighbours.py.
static const uint attended=10;

// The share of the way to a goal that a decay with a time constant of 1 covers in t.
float covered(float t) { return t<1e-3 ? t*(1-.5*t) : 1-exp(-t); }
float3 anyway(uint i,uint what) {
    float z=2*uniform(cfg[27],i,what,0)-1, turn=6.2831853*uniform(cfg[27],i,what,1), r=sqrt(max(0.,1-z*z));
    return float3(r*cos(turn),r*sin(turn),z);
}
// The way from a to b, both of length 1, along the arc.
float3 swing(float3 a,float3 b,float share,float least) {
    float along=dot(a,b);
    float3 aside=b-a*along;
    float angle=atan2(length(aside),along);
    aside=unit(aside);
    if(all(aside==0)) {
        if(along>0) return a;
        aside=unit(cross(abs(a.z)<.9 ? float3(0,0,1) : float3(0,1,0),a));
    }
    angle=min(angle*share,least);
    return unit(a*cos(angle)+aside*sin(angle));
}

struct Others {
    uint count,who[attended],nearest;
    float score[attended],gap;
};
Others othersOf(uint i,float3 p,float3 ahead,float from) {
    Others o;
    o.count=0; o.nearest=i;
    float cutoff=3.402823466e38;
    o.gap=cutoff;
    Search search;
    search.start();
    for(uint k=search.candidate(p,cutoff);k<cfg[1];k=search.candidate(p,cutoff)) {
        if(k==i || !alive(k,from)) continue;
        float3 way=pointAt(k)-p;
        float gap=dot(way,way);
        if(gap<o.gap || (gap==o.gap && k<o.nearest)) { o.gap=gap; o.nearest=k; }
        // Score bounds physical distance squared from above, so the same tree walk also finds the closest bird.
        float d=dot(way,ahead)<0 ? 10*gap : gap;
        uint j=min(o.count,attended-1);
        if(o.count==attended && (d>o.score[j] || (d==o.score[j] && k>o.who[j]))) continue;
        o.count=j+1;
        for(;j>0 && (d<o.score[j-1] || (d==o.score[j-1] && k<o.who[j-1]));--j) {
            o.score[j]=o.score[j-1]; o.who[j]=o.who[j-1];
        }
        o.score[j]=d; o.who[j]=k;
        if(o.count==attended) cutoff=o.score[attended-1];
    }
    return o;
}

struct Bird { uint i; float3 p,v,ahead; float from,begin,dt; Others others; };
// A direction vote (including its weight) and a preferred speed, measured independently in Average.
struct Wish { bool given; float3 vote; float speed; };

// What will be hit first within `horizon` seconds: time, what is left of the way at the closest place, and which way is clear.
Wish avoidCollision(Rule rule,Bird b,FlockSettings s) {
    Wish wish={false,float3(0),0};
    float soonest=rule.amount, speed=length(b.v), hard=0;
    float3 change=0;
    if(rule.walls && rule.amount>0) {
        Motion flight={b.v,float3(0)};
        Hit h=traceSheet(b.p,flight,b.begin,rule.amount,b.begin+rule.amount,sizes[b.i],glance,float3(0));
        float3 way=b.v-h.wall;
        float into=-dot(way,h.n);
        if(h.face>=0 && into>0) {
            soonest=h.t;
            // Braking evenly it would stop at the wall after 2 t. In that time it turns along the wall, with a tenth to spare.
            float3 along=way+h.n*into;
            if(length(along)<.01*into) along=cross(h.n,abs(h.n.z)<.9 ? float3(0,0,1) : float3(0,1,0));
            change=unit(along)*length(way)-way;
            hard=1/(1.8*max(h.t,b.dt));
            wish.given=true;
        }
    }
    for(uint j=0;rule.birds && j<b.others.count;++j) {
        uint k=b.others.who[j];
        float3 to=pointAt(k)-b.p, way=speedAt(k)-b.v;
        float t=dot(way,way)>0 ? -dot(to,way)/dot(way,way) : -1, room=(sizes[b.i]+sizes[k])*s.personalSpace;
        float3 pass=to+way*t;
        if(!(t>0 && t<soonest) || length(pass)>=room) continue;
        // To the side on which it passes already, by what is missing, in the time that is left.
        soonest=t;
        // Choose the same transverse reference for opposite headings so their dodges are opposite.
        float3 axis=abs(b.ahead.z)<.9 ? float3(0,0,1) : float3(1,0,0);
        change=-(any(pass!=0) ? unit(pass) : unit(cross(b.ahead,axis)))*(room-length(pass));
        hard=2/(max(t,b.dt)*max(t,b.dt));
        wish.given=true;
    }
    wish.vote=b.v+change*hard;
    wish.speed=length(wish.vote);
    return wish;
}
// The strength of a Boid field at p, 1 for an object that has none.
float call(Rule rule,float3 p) {
    if(rule.field==0) return 1;
    FieldSettings f=fieldAt(rule.field-1);
    return f.strength*fieldShare(f,placeOf(rule.field-1,p));
}
Wish wishOf(Rule rule,Bird b,FlockSettings s,float3 previous) {
    Wish wish={false,float3(0),0};
    // Predict: where it will be when a bird at full speed could be there (Reynolds, Pursuit). Without it `velocity` is 0.
    float3 way=rule.target-b.p;
    way+=rule.velocity*(length(way)/s.maxSpeed);
    if(rule.kind==ruleSeparate && b.others.count>0) {
        uint k=b.others.nearest;
        float room=(sizes[b.i]+sizes[k])*s.personalSpace, d=sqrt(b.others.gap);
        if(d<room) {
            wish.vote=(d>0 ? (b.p-pointAt(k))/d : anyway(b.i,drawSide))*(room-d);
            wish.speed=s.maxSpeed;
            wish.given=true;
        }
    } else if(rule.kind==ruleFlock && b.others.count>0) {
        // Relative centroid one second ahead. In Fuzzy the flock corrects the course left by the preceding rule.
        float3 offset=0;
        for(uint j=0;j<b.others.count;++j) {
            uint k=b.others.who[j];
            offset+=(pointAt(k)-b.p)+(speedAt(k)-b.v);
        }
        wish.vote=previous+offset/b.others.count;
        wish.speed=length(wish.vote);
        wish.given=true;
    } else if(rule.kind==ruleGoal) {
        // A field that attracts is negative, and one of a third calls with a third of the speed. Arrival: slower in proportion to the way that
        // is left. 4 s is critical for a bird that takes up a speed in 1 s, and what Landing Smoothness tends to; 3 gives 2 s, 10 3.1 s.
        float pull=rule.field==0 ? 1 : saturate(-call(rule,b.p)), slow=4*s.landing/(s.landing+3);
        wish.vote=way;
        wish.speed=min(s.maxSpeed*pull,slow>0 ? length(way)/slow : s.maxSpeed);
        wish.given=pull>0;
    } else if(rule.kind==ruleAvoid) {
        float danger=call(rule,b.p);
        wish.vote=-way;
        wish.speed=s.maxSpeed*saturate(danger);
        wish.given=danger>0 && danger>rule.amount;
    } else if(rule.kind==ruleAvoidCollision) {
        wish=avoidCollision(rule,b,s);
    } else if(rule.kind==ruleAverageSpeed) {
        // Reynolds' wander sphere, in the frame of the flying bird. The measured half-angle at takeoff is 65 degrees
        // at every positive Wander. Wander controls persistence, not the aperture.
        float3 course=b.ahead;
        if(rule.wander>0) {
            uint id=birdAt(b.i)+7;
            float3 jitter=anyway(b.i,drawWander);
            float3 drift=memory3(id);
            drift=any(drift!=0) ? unit(drift+jitter*rule.wander) : jitter;
            // The takeoff heading is imposed by the emitter. Begin the persistent walk in flight.
            if(any(b.v!=0)) remember(id,drift);
            // Follow the bank of the bird, not a fixed vertical plane.
            uint base=birdAt(b.i);
            float w=flight[base];
            float3 q=memory3(base+1);
            float3 up=float3(2*(q.x*q.z+w*q.y),2*(q.y*q.z-w*q.x),1-2*(q.x*q.x+q.y*q.y));
            float3 side=unit(cross(up,b.ahead));
            if(all(side==0)) side=unit(cross(abs(b.ahead.z)<.9 ? float3(0,0,1) : float3(1,0,0),b.ahead));
            course=b.ahead*(1.1+drift.x)+side*drift.y+cross(b.ahead,side)*drift.z;
        }
        course.z*=1-saturate(rule.level);
        wish.vote=course;
        wish.speed=rule.speed*s.maxSpeed;
        wish.given=true;
    } else if(rule.kind==ruleFollowLeader) {
        // To where the leader was Distance seconds ago, as fast as the leader. 2 s is what a bird closes in without swinging past.
        wish.vote=rule.velocity+(rule.target-rule.velocity*rule.amount-b.p)/2;
        wish.speed=length(wish.vote);
        wish.given=true;
    }
    return wish;
}

// Law 10. The acceleration that bird i wants at p with velocity v, m/s2. It may write its heading and its own six numbers.
// from: the time in this frame at which the step starts, 0 to 1. begin: the same in seconds. dt: seconds.
float3 steer(uint i,float3 p,float3 v,float from,float begin,float dt) {
    FlockSettings s=flock();
    float speed=length(v);
    Bird b;
    b.i=i; b.p=p; b.v=v; b.from=from; b.begin=begin; b.dt=dt;
    b.ahead=speed>0 ? v/speed : headingOf(i);
    b.others.count=0;
    bool social=false;
    for(uint r=0;r<s.rules;++r) {
        Rule rule=ruleAt(r);
        social=social || rule.kind==ruleSeparate || rule.kind==ruleFlock || (rule.kind==ruleAvoidCollision && rule.birds);
    }
    if(social) b.others=othersOf(i,p,b.ahead,from);

    // Random draws once a frame, whatever its steps: cfg[27] is another seed in each.
    uint only=min(uint(uniform(cfg[27]-0x9e3779b9u*cfg[34],i,drawRule,0)*s.rules),s.rules-1);
    float3 course=0;
    float pace=0, wishes=0;
    for(uint r=0;r<s.rules;++r) {
        if(s.evaluation==evaluateRandom && r!=only) continue;
        bool fuzzy=s.evaluation==evaluateFuzzy;
        Wish wish=wishOf(ruleAt(r),b,s,fuzzy ? course : float3(0));
        if(!wish.given) continue;
        if(fuzzy) {
            course=wish.vote;
            pace=wish.speed;
            // Compare a one-second course with the distance this bird would already cover.
            if(length(course-v)>s.fuzziness*speed) break;
        } else {
            course+=wish.vote;
            pace+=wish.speed;
            wishes+=1;
        }
    }
    if(wishes>0) pace/=wishes;

    // Constrain the requested heading and the gain in speed independently, then steer on a one-second response time.
    float3 aim=unit(course);
    if(all(aim==0)) pace=0;
    else aim=swing(b.ahead,aim,1,s.maxTurn);
    float3 a=cap(aim*min(pace,s.maxSpeed)-v,s.maxGain);
    float3 end=v+a*dt;
    float top=max(speed,s.maxSpeed);
    return length(end)>top ? (cap(end,top)-v)/dt : a;
}
// Law 11. Writes heading and rotation at the end of a step. v: velocity then, m/s. acceleration: during the step, m/s2.
// A turn is coordinated if gravity and the push of the turn press the bird onto its feet, as in an aeroplane: tan(bank) = a/g. Banking scales
// a, Pitch the climb of the nose (measured: a climb of 45 degrees shows as 0, 45 and 63.4 for Pitch 0, 1 and 2).
void orient(uint i,float3 v,float3 acceleration,float dt) {
    FlockSettings s=flock();
    uint id=birdAt(i);
    float speed=length(v), share=covered(dt/settling), most=2*s.maxTurn*dt;
    float w=flight[id];
    float3 q=memory3(id+1), up=float3(2*(q.x*q.z+w*q.y),2*(q.y*q.z-w*q.x),1-2*(q.x*q.x+q.y*q.y));
    float3 heading=headingOf(i);
    if(speed>0) heading=swing(heading,v/speed,share*saturate(speed/(still*s.maxSpeed)),most);
    remember(id+4,heading);

    float3 nose=float3(heading.xy,heading.z*s.pitch);
    nose=length(nose)>1e-3 ? unit(nose) : heading;
    float3 gravity=any(s.gravity!=0) ? s.gravity : float3(0,0,-9.81), side=unit(cross(gravity,nose));
    float3 load=side*(s.banking*dot(acceleration,side))-gravity;
    face(id,nose,swing(up,unit(load),share,6.3));
}
