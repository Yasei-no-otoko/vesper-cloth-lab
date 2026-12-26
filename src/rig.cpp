// This WebAssembly module owns the same 180 Hz grippers as native/vesper.
// No libc, imported trig functions or per-step allocation.
#include <wasm_simd128.h>
#define EXPORT(name) extern "C" __attribute__((export_name(#name)))
using u32 = unsigned;
constexpr float h = 1.f/180.f;
constexpr u32 maxSteps = 8;
static float min(float a,float b){ return a<b?a:b; }
static float max(float a,float b){ return a>b?a:b; }
static float clamp(float x,float a,float b){ return min(b,max(a,x)); }
static float cap(float x){ return clamp(x,0,1); }
static float abs(float x){ return __builtin_fabsf(x); }
static float smooth(float a,float b,float x){
    float u=cap((x-a)/(b-a));
    return u*u*(3.f-2.f*u);
}

template<class T> struct Point {
    T x,y,z;
    Point operator-(Point v) const { return {x-v.x,y-v.y,z-v.z}; }
    Point operator+(Point v) const { return {x+v.x,y+v.y,z+v.z}; }
    Point operator*(T w) const { return {x*w,y*w,z*w}; }
    T dot(Point v) const { return (x*v.x+y*v.y)+z*v.z; }
    Point cross(Point v) const { return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x}; }
};
using V3 = Point<float>;
static float length(V3 v){ return __builtin_sqrtf(v.dot(v)); }
static V3 limit(V3 v,float d){ return v*min(1.f,d/max(1.e-6f,length(v))); }
struct V2 { float x,y; };
struct V4 {
    float x,y,z,w;
    V3 xyz() const { return {x,y,z}; }
};
struct Matrix {
    V4 col[4];
    V3 inverseRotate(V3 v) const {
        return {col[0].xyz().dot(v),col[1].xyz().dot(v),col[2].xyz().dot(v)};
    }
};
constexpr Matrix identity{{{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}}};

// WebGPU and Vulkan consume the identical column-major uniform layout.
struct Step {
    Matrix body,oldBody;
    V4 clock,grab,destination,carrier,lastCarrier;
    Matrix frameAcceleration;
    V4 pose,shirt,upper,lastUpper;
};
static_assert(sizeof(Step)==336 && __builtin_offsetof(Step,shirt)==72*sizeof(float));

// Range-reduce to [-pi/4, pi/4] before evaluating in double and rounding
// once to float. Small angular errors would be magnified by 1 / h^2.
struct Wave { float sin,cos; };
static Wave wave(float radians){
    constexpr double quadrant=1.57079632679489661923;
    double n=__builtin_nearbyint(double(radians)/quadrant);
    double x=double(radians)-n*quadrant, t=x*x;
    float s=float(x*(1+t*(-1./6+t*(1./120+t*(-1./5040+t*(1./362880+
                     t*(-1./39916800+t/6227020800.)))))));
    float c=float(1+t*(-1./2+t*(1./24+t*(-1./720+t*(1./40320+
                     t*(-1./3628800+t*(1./479001600-t/87178291200.)))))));
    switch(int(n)&3){
        case 1: return {c,-s};
        case 2: return {-s,-c};
        case 3: return {-c,s};
        default: return {s,c};
    }
}

// T(center+offset) Ry(yaw) Rz(roll) T(-center), as in motion_simd.hpp.
static Matrix kinematics(float w,float t){
    if(!w)return identity;
    float a=wave(3.4f*t).sin;
    V3 offset=V3{.049f*a,.022f*wave(6.8f*t).sin,.018f*wave(4.4f*t).cos}*w;
    auto [sy,cy]=wave(w*.21f*wave(3.2f*t).sin);
    auto [sz,cz]=wave(w*.053f*a);
    float xy=-cy*sz,zy=sy*sz;
    return {{{cy*cz,sz,-sy*cz,0},{xy,cz,zy,0},{sy,0,cy,0},
             {offset.x-.9f*xy,(.9f+offset.y)-.9f*cz,offset.z-.9f*zy,1}}};
}

static V4 trajectory(float travel){
    auto ramp=[](float x){
        constexpr float r=.02f;
        return x<=-r?0.f:x>=r?x:(x+r)*(x+r)/(4.f*r);
    };
    auto section=[&](float a,float b){return (ramp(travel-a)-ramp(travel-b))/(b-a);};
    float y=1.165f*(section(.63f,.948f)-section(.052f,.37f));
    float x=.718f*section(.39f,.61f);
    float z=.028f*smooth(.49f,.70f,-y)*(1-smooth(1.05f,1.16f,-y))*(1-smooth(.1f,.55f,x));
    return {x,y,z,smooth(.001f,.044f,travel)*(1-smooth(.952f,1.f,travel))};
}
static V4 shirtTrajectory(float travel){
    auto ramp=[](float x){
        constexpr float r=.016f;
        return x< -r?0.f:x>r?x:(x+r)*(x+r)/(4.f*r);
    };
    auto move=[&](float a,float b){return (ramp(travel-a)-ramp(travel-b))/(b-a);};
    float drop=move(.083f,.414f),slide=move(.432f,.606f),rise=move(.625f,.954f);
    float open=smooth(.003f,.066f,travel)*(1-smooth(.60f,.857f,travel));
    float lift=.018f*smooth(0,.026f,travel)*(1-smooth(.064f,.131f,travel));
    return {-.920f*slide,1.674f*(rise-drop)+lift,0.f,open};
}

struct Controls {
    double time=0;
    float travel=0,target=0,rate=0,shirtTravel=0,shirtTarget=0,upperRate=0;
    float cycleWait=-1,amplitude=0,breeze=0;
    bool shirt=false,wind=false,motion=false,dragging=false,grabbedShirt=false;
    bool shirtWaiting=false,boxersWaiting=false;
    V4 grab{};
    V3 anchor{},goal{},handle{};
    Matrix body=identity,prior=identity;
    V2 pose{};

    static constexpr float rail=.62f;
    static bool passage(float f){ return f>0 && f<rail; }
    static float park(float f){ return f<rail*.5f?0.f:1.f; }
    static bool needsPassage(float a,float b){ return a!=b && min(a,b)<rail; }
    void release(){ grab={}; dragging=false; }
    void select(bool upper){ if(shirt!=upper)release(); shirt=upper; }
    void setTravel(bool upper,float f){
        f=f<.0005f?0.f:f>=.9995f?1.f:f;
        if(abs(f-(upper?shirtTarget:target))>.001f)release();
        // Two intermediate stops cannot both occupy the foot passage.
        // Keep the more recent one and send the other to its nearest end.
        if(upper){
            if(passage(f) && passage(target))target=park(travel);
            cycleWait=-1;
            shirtTarget=f;
        }else{
            if(passage(f) && passage(shirtTarget)){
                shirtTarget=park(shirtTravel);
                cycleWait=-1;
            }
            target=f;
        }
    }
    void cycle(){
        release();
        shirt=true;
        if(shirtTravel>.999f)setTravel(true,0);
        else{ setTravel(true,1); cycleWait=.68f; }
    }
    void pull(V3 where){
        if(!dragging)return;
        V3 delta=where-anchor;
        bool binding=grab.y>(grabbedShirt?1.385f:1.003f);
        float f=grabbedShirt?shirtTravel:travel;
        if(binding && ((delta.y<-.075f && f<.01f) || (delta.y>.075f && f>.99f))){
            release();
            shirt=grabbedShirt;
            setTravel(shirt,delta.y<0?1.f:0.f);
        }else goal=anchor+limit(delta,.113f);
    }
    bool advance(float& p,float& v,float desired,float maxSpeed,bool occupied,bool yielding){
        if(dragging){v=0;return false;}
        if(yielding)desired=park(p);
        float end=occupied?(p>=rail?max(rail,desired):0.f):desired;
        float delta=end-p;
        constexpr float accel=2.15f;
        float speed=min(maxSpeed,__builtin_sqrtf(2.f*accel*abs(delta)))*((delta>0)-(delta<0));
        v+=clamp(speed-v,-accel*h,accel*h);
        if(delta==0 || (abs(delta)<=abs(v*h) && delta*v>=0)){p=end;v=0;}
        else p=cap(p+h*v);
        if(occupied && passage(p)){p=rail;v=0;}
        return yielding || (p==end && end!=desired);
    }
    Step tick(u32 boxers){
        time+=h;
        float t=float(time),u=shirtTravel;
        V4 lastCarrier=trajectory(travel);
        bool lowerYields=passage(target) && (cycleWait>=0 || needsPassage(u,shirtTarget));
        bool upperYields=passage(shirtTarget) && needsPassage(travel,target);
        boxersWaiting=advance(travel,rate,target,.247f,passage(u),lowerYields);
        // Slow the cuffs over fingers and wrists before moving to the rail.
        float speed=.106f-.050f*smooth(.073f,.105f,u)+.158f*smooth(.164f,.201f,u)
                    -.055f*smooth(.91f,.985f,u);
        shirtWaiting=advance(shirtTravel,upperRate,shirtTarget,speed,passage(travel),upperYields);
        if(shirtTravel==1 && cycleWait>=0 && !dragging){
            cycleWait-=h;
            if(cycleWait<=0)setTravel(true,0);
        }
        amplitude+=clamp(float(motion)-amplitude,-h*1.35f,h*1.35f);
        breeze+=clamp(float(wind)-breeze,-h*2,h*2);
        float w=smooth(0,1,amplitude);
        Matrix previous=body,acceleration;
        body=kinematics(w,t);
        for(unsigned i=0;i<4;i++){
            auto p=wasm_v128_load(&previous.col[i]), q=wasm_v128_load(&prior.col[i]);
            auto m=wasm_v128_load(&body.col[i]);
            auto second=wasm_f32x4_sub(wasm_f32x4_sub(m,p),wasm_f32x4_sub(p,q));
            wasm_v128_store(&acceleration.col[i],wasm_f32x4_div(second,wasm_f32x4_splat(h*h)));
        }
        prior=previous;
        V2 last=pose;
        float still=smooth(.002f,.055f,shirtTravel)*(1-smooth(.49f,.65f,shirtTravel));
        float amount=w*(1.f-still)*(1.f-smooth(.002f,.083f,travel));
        Wave swing=wave(4.9f*t);
        pose={amount*(.091f*swing.sin),amount*(.048f*swing.cos)};
        handle=handle+limit(goal-handle,1.1f*h);
        return {body,previous,{h,t,travel,breeze},grab,{handle.x,handle.y,handle.z,0},
                trajectory(travel),lastCarrier,acceleration,{pose.x,pose.y,last.x,last.y},
                {shirtTravel,float(boxers),float(grabbedShirt),u},
                shirtTrajectory(shirtTravel),shirtTrajectory(u)};
    }
};

// Four two-sided Möller–Trumbore tests in parallel. Reject by the signed
// barycentric numerator before dividing, then refine surviving lanes using
// the scalar operations and tie order of native/vesper/pick_simd.hpp.
using F4 = float __attribute__((ext_vector_type(4)));
static Point<F4> gather(const V4* p,const u32* ix){
    F4 a=(F4)wasm_v128_load(p+ix[0]),b=(F4)wasm_v128_load(p+ix[3]);
    F4 c=(F4)wasm_v128_load(p+ix[6]),d=(F4)wasm_v128_load(p+ix[9]);
    F4 ab=__builtin_shufflevector(a,b,0,4,1,5),cd=__builtin_shufflevector(c,d,0,4,1,5);
    F4 abZ=__builtin_shufflevector(a,b,2,6,3,7),cdZ=__builtin_shufflevector(c,d,2,6,3,7);
    return {__builtin_shufflevector(ab,cd,0,1,4,5),__builtin_shufflevector(ab,cd,2,3,6,7),
            __builtin_shufflevector(abZ,cdZ,0,1,4,5)};
}
struct Hit { float distance,u,v; const u32* face; };
struct Ray {
    V3 origin,dir;
    void consider(Hit& best,const V4* p,const u32* ix)const{
        auto a=p[ix[0]].xyz(),b=p[ix[1]].xyz()-a,c=p[ix[2]].xyz()-a;
        auto normal=dir.cross(c),offset=origin-a;
        float det=b.dot(normal);
        if(abs(det)<1.e-11f)return;
        float u=offset.dot(normal)/det;
        if(!(u>=0 && u<=1))return;
        V3 q=offset.cross(b);
        float v=dir.dot(q)/det;
        if(!(v>=0 && u+v<=1))return;
        float t=c.dot(q)/det;
        if(t>0 && t<best.distance)best={t,u,v,ix};
    }
    Hit trace(const V4* p,const u32* ix,u32 count,float far,bool anyHit=false)const{
        Hit best{far,0,0,nullptr};
        Point<F4> o{F4(origin.x),F4(origin.y),F4(origin.z)};
        Point<F4> d{F4(dir.x),F4(dir.y),F4(dir.z)};
        while(count>=12){
            auto a=gather(p,ix),b=gather(p,ix+1)-a,c=gather(p,ix+2)-a,n=d.cross(c);
            F4 u=(o-a).dot(n),det=b.dot(n);
            auto pass=((u>=0.f)&(u<=det)) | ((u<=0.f)&(u>=det));
            u32 mask=wasm_i32x4_bitmask((v128_t)pass);
            while(mask){
                consider(best,p,ix+3*__builtin_ctz(mask));
                if(anyHit && best.face)return best;
                mask&=mask-1;
            }
            ix+=12;
            count-=12;
        }
        for(;count;count-=3,ix+=3)consider(best,p,ix);
        return best;
    }
};

// Same sagittal shear as geometry-pose.wgsl. A rigid inverse on the ray
// lets the form's mesh stay in mannequin space, even when the body turns.
static float displacement(V3 p,V2 pose){
    float side=2.f*smooth(-.012f,.012f,p.x)-1.f;
    float arm=smooth(.203f,.263f,abs(p.x));
    float thigh=1.f-smooth(.108f,.898f,p.y);
    float knee=smooth(.107f,.515f,p.y)*(1.f-smooth(.515f,.865f,p.y));
    float hand=1.f-smooth(.695f,1.428f,p.y);
    float leg=thigh*(side*pose.x)+knee*max(0.f,side*pose.y);
    float sleeve=hand*(-.84f*side*pose.x);
    return leg+arm*(sleeve-leg);
}

struct Geometry {
    const V4* rest;
    const u32* clothIx;
    const V4* form;
    const u32* formIx;
    V4* posed;
    u32 split,clothIndexCount,formCount,formIndexCount;
};
static Geometry mesh;
static Controls ctrl;
static Step steps[maxSteps];

// The JS bridge allocates the arrays once above __heap_base. Validate the
// index domain once so the SIMD gather never needs a per-lane bounds test.
EXPORT(init) bool init(const V4* rest,u32 count,u32 split,const u32* ix,u32 n,
                      const V4* form,u32 vertices,const u32* indices,u32 m,V4* posed){
    if(!count || split>count || n%3 || m%3)return false;
    for(u32 i=0;i<n;i++)if(ix[i]>=count || (ix[i]>=split)!=(ix[i-i%3]>=split))return false;
    for(u32 i=0;i<m;i++)if(indices[i]>=vertices)return false;
    mesh={rest,ix,form,indices,posed,split,n,vertices,m};
    return true;
}
EXPORT(reset) void reset(){ctrl=Controls{};}
EXPORT(tick) const Step* tick(u32 n){
    if(!n || n>maxSteps)return nullptr;
    for(u32 i=0;i<n;i++)steps[i]=ctrl.tick(mesh.split);
    return steps;
}
EXPORT(state) const float* state(){
    struct Status {
        float time,travel,target,shirtTravel,shirtTarget;
        float shirt,shirtWaiting,boxersWaiting,wind,motion,dragging,cycling;
    };
    static Status status;
    status={float(ctrl.time),ctrl.travel,ctrl.target,ctrl.shirtTravel,ctrl.shirtTarget,
            float(ctrl.shirt),float(ctrl.shirtWaiting),float(ctrl.boxersWaiting),
            float(ctrl.wind),float(ctrl.motion),float(ctrl.dragging),float(ctrl.cycleWait>=0)};
    return &status.time;
}
EXPORT(command) void command(u32 action,float v){
    switch(action){
        case 0: ctrl.select(v!=0); break;
        case 1: ctrl.setTravel(ctrl.shirt,cap(v)); break;
        case 2: ctrl.cycle(); break;
        case 3: ctrl.wind=v!=0; break;
        case 4: ctrl.motion=v!=0; break;
        case 5: ctrl.setTravel(ctrl.shirt,(ctrl.shirt?ctrl.shirtTarget:ctrl.target)>.5f?0.f:1.f); break;
    }
}
EXPORT(grasp) void grasp(float x,float y,float z,float X,float Y,float Z,bool shirt){
    ctrl.grabbedShirt=shirt;
    ctrl.grab={x,y,z,.034f};
    ctrl.dragging=true;
    ctrl.goal=ctrl.anchor=ctrl.handle={X,Y,Z};
}
EXPORT(pull) void pull(float x,float y,float z){ctrl.pull({x,y,z});}
EXPORT(release) void release(){ctrl.release();}

struct Selection { V3 rest,world; float shirt,index,distance; };
EXPORT(pick) const Selection* pick(const V4* p,float x,float y,float z,float dx,float dy,float dz,
                                   const Step* snapshot){
    V3 dir{dx,dy,dz};
    float norm=length(dir);
    if(!(norm>1.e-5f && norm<1.e5f))return nullptr;
    Ray ray{{x,y,z},dir*(1.f/norm)};
    auto hit=ray.trace(p,mesh.clothIx,mesh.clothIndexCount,100.f);
    if(!hit.face)return nullptr;
    // A GPU readback may finish after the next simulation step. Use the
    // original mannequin pose when the caller retained the matching Step.
    const auto& body=snapshot?snapshot->body:ctrl.body;
    V2 pose=snapshot?V2{snapshot->pose.x,snapshot->pose.y}:ctrl.pose;
    Ray local{body.inverseRotate(ray.origin-body.col[3].xyz()),body.inverseRotate(ray.dir)};
    const V4* form=mesh.form;
    if(pose.x!=0 || pose.y!=0){
        for(u32 i=0;i<mesh.formCount;i++){
            V4 v=form[i];
            v.z+=displacement(v.xyz(),pose);
            mesh.posed[i]=v;
        }
        form=mesh.posed;
    }
    if(local.trace(form,mesh.formIx,mesh.formIndexCount,hit.distance-.0015f,true).face)return nullptr;
    const u32* f=hit.face;
    float w=1.f-hit.u-hit.v;
    V3 rest=mesh.rest[f[0]].xyz()*w+mesh.rest[f[1]].xyz()*hit.u+mesh.rest[f[2]].xyz()*hit.v;
    V3 world=ray.origin+ray.dir*hit.distance;
    u32 index=f[0];
    float closest=length(p[index].xyz()-world);
    for(u32 i=1;i<3;i++){
        float d=length(p[f[i]].xyz()-world);
        if(d<closest){index=f[i];closest=d;}
    }
    static Selection selection;
    selection={rest,world,float(index>=mesh.split),float(index),hit.distance};
    return &selection;
}
