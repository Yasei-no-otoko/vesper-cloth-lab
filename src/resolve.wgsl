// Fitting-room sweep, crease shading and subpixel filter. Depth and colour
// come exclusively from the raster pass; all distances here are in metres.
@group(0) @binding(0) var<uniform> uniforms: array<vec4f,20>;
@group(0) @binding(1) var image: texture_2d<f32>;
@group(0) @binding(2) var depthMap: texture_depth_2d;
@group(0) @binding(3) var interp: sampler;
@vertex fn triangle(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
fn sq(x:f32)->f32 { return x*x; }
fn noise(p:vec2f)->f32 { return fract(52.982*fract(dot(p,vec2f(.06711056,.00583715)))); }
fn studio(uv:vec2f,frame:vec4f) -> vec3f {
  let p=(uv-frame.zw+vec2f(0.,.026))*vec2f(frame.x/frame.y,1.);
  let key=exp(-2.75*dot(p,p));
  var col=mix(vec3f(.018,.043,.058),vec3f(.147,.268,.286),key);
  col+=vec3f(.038,.027,.013)*exp(-3.5*sq(p.x+.17)-5.*sq(p.y+.37));
  let r=length(p);
  let angle=atan2(p.y,p.x)*57.2957795;
  let tick=1.-smoothstep(.025,.11,abs(fract(angle/3.+.5)-.5));
  var rings=.105*exp(-sq((r-.407)*frame.y))+.044*exp(-sq((r-.427)*frame.y));
  rings+=.062*tick*(1.-smoothstep(.001,.003,abs(r-.415)));
  col+=vec3f(.82,.72,.48)*rings;
  return col;
}
fn tap(p:vec2f)->vec4f { return textureSampleLevel(image,interp,p,0.); }
fn linearZ(ij:vec2i)->f32 {
  let dim=vec2i(textureDimensions(depthMap));
  let d=textureLoad(depthMap,clamp(ij,vec2i(0),dim-1),0);
  return .025/(1.-d*(31.975/32.));
}
fn crease(uv:vec2f,random:f32)->f32 {
  let resolution=vec2f(textureDimensions(depthMap));
  let p=vec2i(uv*resolution);
  let center=linearZ(p);
  if (center>26.) {return 1.;}
  let footprint=center/(1.98*resolution.y);
  var total=0.;
  // Symmetric differences keep the occlusion neutral on a flat, tilted panel.
  let phi = random*.52;
  var dir=vec2f(cos(phi),sin(phi));
  for(var i=0;i<6;i++) {
    let lengthPx=clamp((.003+.006*f32(i))/footprint,1.5,52.);
    let delta=vec2i(round(dir*lengthPx));
    let a=center-linearZ(p+delta);
    let b=center-linearZ(p-delta);
    let radius=lengthPx*footprint;
    let slopes=vec2f(a,b)/sqrt(vec2f(a*a,b*b)+radius*radius);
    let weight=1.-smoothstep(vec2f(.025),vec2f(.080),abs(vec2f(a,b)));
    total+=saturate(dot(slopes,weight)-.092);
    dir=vec2f(dir.x*.36236-dir.y*.93204,dir.x*.93204+dir.y*.36236);
  }
  return 1.-total*.081;
}
@fragment fn finish(@builtin(position) p:vec4f) -> @location(0) vec4f {
  let frame=uniforms[18];
  let uv=p.xy/frame.xy;
  let d=1./frame.xy;
  let a=d*vec2f(.29,.115);
  let b=d*vec2f(-.115,.29);
  let pixel=.25*(tap(uv+a)+tap(uv-a)+tap(uv+b)+tap(uv-b));
  let grain=noise(p.xy)-.5;
  var color=studio(uv,frame);
  if(pixel.a>.0001) {
    let ao=crease(uv,grain);
    color=pow(max(pixel.rgb*ao+pow(color,vec3f(2.2))*(1.-pixel.a),vec3f(0.)),vec3f(1./2.2));
  }
  color*=1.-.26*dot(uv-.5,uv-.5);
  return vec4f(color+grain*.006,1.);
}
