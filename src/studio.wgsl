// Camera and orthographic shadow projections. WebGPU's coordinate system
// puts +Y above the screen centre, with near and far depth in [0,1].
struct Scene {
  body: mat4x4f, eye: vec4f, right: vec4f, up: vec4f, back: vec4f,
  lens: vec4f, lightX: vec4f, lightY: vec4f, lightZ: vec4f,
  style: vec4f, grip: vec4f, bar: array<vec4f,4>, frame: vec4f, movement: vec4f
}
@group(0) @binding(0) var<uniform> scene: Scene;
struct Attributes { rest: vec4f, seams: vec4f, span: vec4u }
@group(1) @binding(0) var<storage,read> points: array<vec4f>;
@group(1) @binding(1) var<storage,read> normals: array<vec4f>;
@group(1) @binding(2) var<storage,read> attributes: array<Attributes>;
@group(2) @binding(0) var lightMap: texture_depth_2d;
@group(2) @binding(1) var compareLight: sampler_comparison;

fn worldPoint(p: vec3f, objectId: u32) -> vec3f {
  if (objectId == 0u) { return (scene.body * vec4f(p,1.)).xyz; }
  if (objectId > 1u) { return p + scene.bar[objectId-2u].xyz; }
  return p;
}
fn fromLight(p: vec3f) -> vec3f {
  let q = vec4f(p,1.);
  return vec3f(dot(scene.lightX,q), dot(scene.lightY,q), dot(scene.lightZ,q));
}
@vertex fn shadowVertex(@builtin(vertex_index) i:u32, @builtin(instance_index) id:u32) -> @builtin(position) vec4f {
  return vec4f(fromLight(worldPoint(points[i].xyz,id)),1.);
}
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) p: vec3f,
  @location(1) n: vec4f,
  @location(2) raw: vec3f,
  @location(3) seams: vec4f
}
@vertex fn projectVertex(@builtin(vertex_index) i:u32, @builtin(instance_index) id:u32) -> Vertex {
  var o: Vertex;
  let x = points[i];
  o.p = worldPoint(x.xyz,id);
  o.n = normals[i];
  o.raw = x.xyz;
  if (id == 0u) {
    o.raw = x.xyw;
    o.n = scene.body * vec4f(o.n.xyz,0.);
  } else if (id == 1u) {
    o.raw = attributes[i].rest.xyz;
    o.seams = attributes[i].seams;
  } else {
    o.n.w = x.w;
  }
  let d = o.p - scene.eye.xyz;
  let w = -dot(d,scene.back.xyz);
  let xy = vec2f(dot(d,scene.right.xyz),dot(d,scene.up.xyz));
  o.clip = vec4f(xy * scene.lens.xy + w * scene.lens.zw, (w-.025)*(32./31.975),w);
  return o;
}

// Soft studio light. Nine bilinear PCF taps give continuous shadow edges.
// Light-space slope bias is supplied by the depth-only raster pass.
fn shadeLight(p:vec3f,n:vec3f) -> f32 {
  let texel = 1. / vec2f(textureDimensions(lightMap));
  let q = fromLight(p+n*.00062);
  let uv = q.xy*vec2f(.5,-.5)+.5;
  if (any(abs(uv-.5) > vec2f(.496))) { return 1.; }
  var lit = 0.;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let offset = vec2f(f32(i),f32(j))*texel*1.28;
      lit += textureSampleCompareLevel(lightMap,compareLight,uv+offset,q.z-.000081);
    }
  }
  return .14+.86*lit/9.;
}
fn film(c: vec3f) -> vec3f {
  let b = max(vec3f(0.),c);
  return clamp((b*(2.51*b+.03))/(b*(2.43*b+.59)+.14),vec3f(0.),vec3f(1.));
}
fn stretch(t:f32) -> vec3f {
  var a = mix(vec3f(24,81,142),vec3f(54,213,190),saturate(t*10.));
  a = mix(a,vec3f(255,192,91),saturate(t*10.-1.));
  return mix(a,vec3f(244,49,84),saturate(t*10.-2.))/255.;
}
fn shadeMaterial(inV: Vertex, kind:i32) -> vec4f {
  let v = normalize(scene.eye.xyz-inV.p);
  let outside = dot(v,inV.n.xyz)>=0.;
  let n = normalize(inV.n.xyz)*select(-1.,1.,outside);
  let lit = shadeLight(inV.p,n);
  var c: vec3f;
  if (kind == 0) {
    c = shadeFormWorld(inV.raw,inV.p,n,v,lit,1.);
  } else if (kind == 2) {
    let brass = abs(inV.n.w-1.) < .1;
    let finish = select(select(vec3f(.038,.049,.061),vec3f(.007,.028,.033),inV.n.w>1.5),
                        vec3f(.67,.38,.135),brass);
    c = txStudio(n,v,finish,select(.53,.83,brass),select(.36,.27,brass),0.,lit,1.);
  } else {
    if (kind == -1) {
      c = shadeShirt(inV.p,n,v,inV.raw,inV.seams,lit,1.,i32(scene.style.y),outside);
    } else {
      c = shadeTextile(inV.p,n,v,inV.raw,inV.seams,lit,1.,i32(scene.style.x),outside);
    }
    if (scene.style.z > .5) { c = pow(stretch(inV.n.w),vec3f(2.2)); }
    let distanceToGrip = length(inV.raw-scene.grip.xyz);
    if (scene.grip.w*f32(kind)>0.) {
      c += vec3f(.35,.21,.06)*exp(-txSquare((distanceToGrip-abs(scene.grip.w))*540.));
    }
    if (scene.style.z > .5) { return vec4f(c,1.); }
  }
  return vec4f(film(c),1.);
}
// Separate entry points keep all material derivatives in uniform control flow.
@fragment fn shadeBody(v: Vertex) -> @location(0) vec4f { return shadeMaterial(v,0); }
@fragment fn shadeLower(v: Vertex) -> @location(0) vec4f { return shadeMaterial(v,1); }
@fragment fn shadeUpper(v: Vertex) -> @location(0) vec4f { return shadeMaterial(v,-1); }
@fragment fn shadeRods(v: Vertex) -> @location(0) vec4f { return shadeMaterial(v,2); }
