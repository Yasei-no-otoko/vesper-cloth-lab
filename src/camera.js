// VESPER fitting camera. Distances are metres. The rendering and input
// paths share the actual off-axis frustum even when a panel is open.
export const clamp = (x,a,b) => Math.max(a, Math.min(b,x));
const mix = (a,b,t) => a + (b-a)*t;
const smooth = (a,b,x) => {
  const t = clamp((x-a)/(b-a),0,1);
  return t*t*(3-2*t);
};
export const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
export const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
export const addScaled = (a,b,t) => [a[0]+b[0]*t,a[1]+b[1]*t,a[2]+b[2]*t];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export const unit = a => a.map(v => v/Math.max(1e-8, Math.hypot(...a)));
const key = unit([-.69,.83,.68]);
const sunX = unit(cross([0,1,0],key));
const sunY = cross(key,sunX);
const focal = 1.98;
const blend3 = (a,b,t) => a.map((x,i)=>mix(x,b[i],t));

export class Camera {
  constructor() { this.reset(); }
  reset() {
    this.yaw = .225;
    this.pitch = .064;
    this.zoom = 1;
    this.wide = this.top = 0;
    this.intro = 1;
    this.overview = true;
    this.held = false;
  }
  turn(dx,dy) {
    this.yaw -= dx*3.6;
    this.pitch = clamp(this.pitch+dy*3.6,-1.35,1.35);
  }
  dolly(delta) {
    this.zoom = clamp(this.zoom*delta,.38,3.5);
  }
  // The output layout matches Scene in studio.wgsl.
  project(s,step,dt,width,height,layout) {
    if (!this.held) {
      this.wide = mix(this.wide,+s.full,1-Math.exp(-10*dt));
      this.top = mix(this.top,+s.shirt,1-Math.exp(-9*dt));
      this.intro = clamp(this.intro + (this.overview ? 1 : -1)*1.65*dt,0,1);
    }
    const [lx,ly,lz,lift] = step.subarray(44,48);
    const [ux,uy,uz,open] = step.subarray(76,80);
    const lower = [lx,.885+ly,lz];
    const upper = [ux,1.291+uy,uz];
    const f = s.travel, u = s.shirtTravel;
    const below = Math.min(0,.65+ly,.99+uy);
    const separation = Math.hypot(...sub(lower,upper));
    const intro = smooth(0,1,this.intro);
    const pulling = smooth(.02,.20,f)*(1-smooth(.72,.99,f));
    let focus = blend3(lower,upper,this.top);
    let span = mix(.735+.30*pulling,1.16+.035*open-.313*smooth(.68,.95,u),this.top);
    span += 4*this.top*(1-this.top)*Math.max(0,separation-.52);
    focus = blend3(focus,[0,1.198,0],intro);
    span = mix(span,1.346,intro);
    focus = blend3(focus,[(lx+ux)*.5,.91+.5*below,0],this.wide);
    span = mix(span,mix(2.035,2.135,this.top)-below,this.wide);

    // Keep the pass under the feet, both hangers and the entire body within
    // the usable width on portrait displays. Hidden controls free that space.
    const aspect = width/height;
    const {cx,cy,usableWidth,usableHeight} = layout;
    const fits = mix(mix(.61,.90,this.top),.92,intro);
    const worldWidth = mix(fits,.96+Math.abs(lx-ux),this.wide);
    span = Math.max(span/usableHeight,worldWidth/(aspect*usableWidth));
    const radius = this.zoom*span*focal;
    const sy = Math.sin(this.yaw), cyaw = Math.cos(this.yaw);
    const sp = Math.sin(this.pitch), cp = Math.cos(this.pitch);
    this.back = [sy*cp,sp,cyaw*cp];
    this.right = [cyaw,0,-sy];
    this.up = cross(this.back,this.right);
    this.eye = addScaled(focus,this.back,radius);
    this.focus = focus;
    this.lens = [2*focal/aspect,2*focal,2*cx-1,1-2*cy];
    const result = this.scene ??= new Float32Array(80);
    result.set(step.subarray(0,16),0);
    result.set([...this.eye,1],16);
    result.set([...this.right,0],20);
    result.set([...this.up,0],24);
    result.set([...this.back,0],28);
    result.set(this.lens,32);
    const side = 3.12;
    const origin = [0,.88,0];
    for (const [offset,axis,scale,bias] of [
      [36,sunX,2/side,0],[40,sunY,2/side,0],[44,key,-1/4,.5]
    ]) result.set([...axis.map(x=>x*scale),bias-dot(origin,axis)*scale],offset);
    result.set([s.style,s.shirtStyle,+s.stress,+s.hidden],48);
    result.set(step.subarray(36,40),52);
    if (step[74]>.5) result[55]*=-1;
    const half = .16*(1+.15*lift);
    const y = 1.045+1.15*(1-smooth(.806,.97,f));
    result.set([.718,y,0,0,.718-half,y,0,0,.718+half,y,0,0,
                -.92,1.72*(1-smooth(.82,.974,u)),0,0],56);
    result.set([width,height,cx,cy],72);
    result.set([s.travel,s.shirtTravel,Math.max(.1,span),1],76);
    return result;
  }
  ray(u,v) {
    const [sx,sy,cx,cy] = this.lens;
    const forward = this.back.map(k=>-k);
    return unit(addScaled(addScaled(forward,this.right,(2*u-1-cx)/sx),this.up,(1-2*v-cy)/sy));
  }
  onPlane(u,v,anchor) {
    const dir = this.ray(u,v);
    const distance = dot(sub(anchor,this.eye),this.back) / Math.min(-.25,dot(dir,this.back));
    return addScaled(this.eye,dir,distance);
  }
}
