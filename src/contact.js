// GPU self-contact and contact between garments. Port of native/vesper/contact.hpp
// and shaders/contact_*. Planar DAT (Chen et al., SIGGRAPH 2026), adapted for
// compressible layers and a separate moving frame for each garment.
// The caller owns the compute pass and reconstructs velocities between record()
// and friction(). There is no host synchronization in either stepping method.

function words(bytes, Type) {
  if (!ArrayBuffer.isView(bytes) || bytes.byteLength % 4) {
    throw new TypeError('Contact data must contain whole 32-bit words');
  }
  // Sections of the same packed asset need not start at byte zero.
  if (bytes.byteOffset % 4) {
    return new Type(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength).slice().buffer);
  }
  return new Type(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function buildTopology(data, maxBytes) {
  const rest = words(data.seed, Float32Array);
  const tri = words(data.indices, Uint32Array);
  const nv = rest.length / 4;
  const nt = tri.length / 3;
  if (!Number.isInteger(nv) || !Number.isInteger(nt) || !nv || !nt) {
    throw new RangeError('Expected vec4 rest vertices and indexed triangles');
  }
  if (nv * 27 * 32 > maxBytes || (nt + 1) * 16 > maxBytes) {
    throw new RangeError('Contact mesh exceeds the storage buffer limit');
  }

  const shell = new Float32Array(nv).fill(0.00145);
  const edges = new Set();
  // The storage limit above also ensures every edge key is an exact integer.
  const edge = (i, j) => edges.add(Math.min(i, j) * nv + Math.max(i, j));
  for (let t = 0; t < tri.length; t += 3) {
    const a = tri[t], b = tri[t + 1], c = tri[t + 2];
    if (Math.max(a, b, c) >= nv) throw new RangeError('Invalid contact vertex index');
    const ux = rest[4*b] - rest[4*a], vx = rest[4*c] - rest[4*a];
    const uy = rest[4*b+1] - rest[4*a+1], vy = rest[4*c+1] - rest[4*a+1];
    const uz = rest[4*b+2] - rest[4*a+2], vz = rest[4*c+2] - rest[4*a+2];
    const longest = Math.max(Math.hypot(ux,uy,uz), Math.hypot(vx,vy,vz),
                             Math.hypot(ux-vx,uy-vy,uz-vz), 1e-9);
    const altitude = Math.hypot(uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx) / longest;
    if (!(altitude > 1e-7)) throw new RangeError('Degenerate contact triangle');
    const gap = 0.4 * altitude;
    shell[a] = Math.min(shell[a], gap);
    shell[b] = Math.min(shell[b], gap);
    shell[c] = Math.min(shell[c], gap);
    edge(a,b); edge(b,c); edge(c,a);
  }
  const ne = edges.size;
  const nodeBytes = 27 * (nv + ne) * 32;
  const bytes = 16 * (1 + Math.max(nv, ne + nt));
  if (Math.max(nodeBytes, bytes) > maxBytes) {
    throw new RangeError('Contact hash or topology exceeds the storage buffer limit');
  }
  let bins = 1024;
  while (bins < ne * 3) bins *= 2;
  const items = new Uint32Array(bytes / 4);
  items.set([nv, ne, nt, bins]);
  // The first three words encode sorted edges, then triangles. The spare
  // fourth word stores a per-vertex rest clearance independently of the IDs.
  let offset = 4;
  for (const key of Float64Array.from(edges).sort()) {
    items[offset] = Math.floor(key / nv);
    items[offset + 1] = key % nv;
    offset += 4;
  }
  for (let t = 0; t < tri.length; t += 3) {
    items[offset] = tri[t];
    items[offset + 1] = tri[t + 1];
    items[offset + 2] = tri[t + 2];
    offset += 4;
  }
  const floats = new Float32Array(items.buffer);
  for (let i = 0; i < nv; ++i) floats[4*i+7] = shell[i];
  return { nv, ne, nt, bins, items, nodeBytes };
}

export async function createContact(device, data, buffers) {
  const { x, old, v, velocityOffset } = buffers;
  const limits = device.limits;
  const maxBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize, 0xffffffff);
  const { nv, ne, nt, bins, items, nodeBytes } = buildTopology(data, maxBytes);
  const particles = [x, old, v, velocityOffset];
  if (new Set(particles).size !== 4 || particles.some(b => !b || b.size < nv*16 || b.size > maxBytes)) {
    throw new RangeError('Contact requires four distinct vec4 particle buffers');
  }
  if (limits.maxStorageBuffersPerShaderStage < 8 || limits.maxComputeWorkgroupSizeX < 128 ||
      limits.maxComputeInvocationsPerWorkgroup < 128 || limits.maxComputeWorkgroupStorageSize < 10240) {
    throw new RangeError('Insufficient WebGPU compute limits for cloth contact');
  }

  const storage = (label, size, upload, readable = false) => {
    if (size > maxBytes) throw new RangeError(label + ' exceeds the storage buffer limit');
    const usage = GPUBufferUsage.STORAGE | (upload ? GPUBufferUsage.COPY_DST : 0) |
                  (readable ? GPUBufferUsage.COPY_SRC : 0);
    const buffer = device.createBuffer({ label, size, usage });
    if (upload) device.queue.writeBuffer(buffer, 0, upload);
    return buffer;
  };
  const topology = storage('Contact topology', items.byteLength, items);
  const state = storage('Contact bounds', 112 + 8*nv);
  const heads = storage('Contact hash heads', 8*(bins+1));
  const nodes = storage('Contact swept boxes', nodeBytes);
  const capacity = 8*nv;
  // The native impact header is 32 bytes. Offset 16 contains four u32
  // counters: substeps, loaded pairs, peak pairs and overflow substeps.
  const header = new Float32Array([0, 180, 0.40, 0.28, 0, 0, 0, 0]);
  const impacts = storage('Contact impacts', 32 + 48*capacity, header, true);
  const impulses = storage('Contact impulses', 16*nv);

  const module = device.createShaderModule({ label: 'Vesper cloth contact', code: contactWGSL });
  if (module.getCompilationInfo) {
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(m => m.type === 'error');
    if (errors.length) {
      throw new Error(errors.map(m => 'contact.wgsl ' + m.lineNum + ':' + m.linePos + ' ' + m.message).join('\n'));
    }
  }

  // One layout per phase. No dispatch binds more than eight storage buffers.
  // Consecutive dispatches in the same WebGPU compute pass order the writes.
  const resources = [null, x, old, topology, state, heads, nodes, impacts, impulses, v, velocityOffset];
  function phase(label, slots) {
    const entries = slots.map(binding => ({
      binding, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: [2, 3, 10].includes(binding) ? 'read-only-storage' : 'storage' }
    }));
    const groupLayout = device.createBindGroupLayout({ label, entries });
    const layout = device.createPipelineLayout({ label, bindGroupLayouts: [groupLayout] });
    const group = device.createBindGroup({
      label, layout: groupLayout,
      entries: slots.map(binding => ({ binding, resource: { buffer: resources[binding] } }))
    });
    return { layout, group };
  }
  const setup = phase('Contact preparation', [1, 2, 3, 4, 5, 7, 8, 10]);
  const pairs = phase('Contact geometry', [1, 2, 3, 4, 5, 6, 7, 8]);
  const friction = phase('Contact friction', [1, 7, 8, 9, 10]);

  async function stage(phase, entryPoint, count, constants = {}, label = entryPoint) {
    const groups = Math.ceil(count / 128);
    if (groups > limits.maxComputeWorkgroupsPerDimension) {
      throw new RangeError('Contact dispatch too large for this device');
    }
    const pipeline = await device.createComputePipelineAsync({
      label, layout: phase.layout, compute: { module, entryPoint, constants }
    });
    return pass => {
      pass.setPipeline(pipeline);
      pass.dispatchWorkgroups(groups);
    };
  }
  const query = (triangles, translationOnly, label) =>
    stage(pairs, 'query', triangles ? nt : ne, { triangles, translationOnly }, label);
  const [prepare, grid, shiftVT, shiftEE, vt, ee, apply, solveFriction, applyFriction] = await Promise.all([
    stage(setup, 'prepare', Math.max(nv, 2*(bins+1))),
    stage(pairs, 'grid', nv+ne),
    query(1, 1, 'Inter-garment translation VT'), query(0, 1, 'Inter-garment translation EE'),
    query(1, 0, 'Contact VT'), query(0, 0, 'Contact EE'),
    stage(pairs, 'applyContact', nv),
    stage(friction, 'solveFriction', capacity), stage(friction, 'applyFriction', nv)
  ]);
  return {
    impacts,
    record(pass) {
      pass.setBindGroup(0, setup.group);
      prepare(pass);
      pass.setBindGroup(0, pairs.group);
      grid(pass);
      shiftVT(pass);
      shiftEE(pass);
      vt(pass);
      ee(pass);
      apply(pass);
    },
    friction(pass) {
      pass.setBindGroup(0, friction.group);
      solveFriction(pass);
      applyFriction(pass);
    }
  };
}

const contactWGSL = /* wgsl */ `
// Storage layouts match the Vulkan contact stages. Atomics are used only
// for fields shared by invocations within a dispatch.
struct Item { ids: vec3u, gap: f32 }
struct Topology {
  nv: u32, ne: u32, nt: u32, bins: u32,
  elements: array<Item>,
}
struct Particle { fraction: atomic<u32>, garment: u32 }
struct ContactState {
  mean: array<vec4f, 2>,
  lower: array<vec4f, 2>,
  upper: array<vec4f, 2>,
  scaleBits: atomic<u32>,
  prefix: array<atomic<u32>, 2>,
  coupled: atomic<u32>,
  particles: array<Particle>,
}
struct GridNode { lo: vec3f, link: u32, hi: vec3f, id: u32 }
struct Impact { id: vec4u, weight: vec4f, normalLoad: vec4f }
struct LoadedContacts {
  count: atomic<u32>, inverseStep: f32, muStick: f32, muSlide: f32,
  totals: vec4u,
  records: array<Impact>,
}
struct Impulse { x: atomic<i32>, y: atomic<i32>, z: atomic<i32>, degree: atomic<u32> }

@group(0) @binding(1) var<storage, read_write> proposed: array<vec4f>;
@group(0) @binding(2) var<storage, read> old: array<vec4f>;
@group(0) @binding(3) var<storage, read> mesh: Topology;
@group(0) @binding(4) var<storage, read_write> state: ContactState;
@group(0) @binding(5) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> nodes: array<GridNode>;
@group(0) @binding(7) var<storage, read_write> impacts: LoadedContacts;
@group(0) @binding(8) var<storage, read_write> impulses: array<Impulse>;
@group(0) @binding(9) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(10) var<storage, read> velocityOffset: array<vec4f>;

const padding = 0.00074;
const slots = 27u;
const emptyLink = 0xffffffffu;
const momentumScale = 1048576.0;
override triangles: bool = false;
override translationOnly: bool = false;

// Reduce the two garment means and the bounds of both endpoints. Only the
// first two groups participate in reduction. Other groups just reset buffers.
var<workgroup> sums: array<vec4f, 128>;
var<workgroup> startLo: array<vec3f, 128>;
var<workgroup> startHi: array<vec3f, 128>;
var<workgroup> endLo: array<vec3f, 128>;
var<workgroup> endHi: array<vec3f, 128>;

@compute @workgroup_size(128)
fn prepare(@builtin(global_invocation_id) tid: vec3u,
           @builtin(workgroup_id) groupId: vec3u,
           @builtin(local_invocation_index) lane: u32) {
  let i = tid.x;
  let one = bitcast<u32>(1.0f);
  if (i == 0u) {
    atomicStore(&impacts.count, 0u);
    atomicStore(&state.scaleBits, one);
    atomicStore(&state.prefix[0], one);
    atomicStore(&state.prefix[1], one);
    atomicStore(&state.coupled, 0u);
  }
  if (i < mesh.nv) {
    atomicStore(&impulses[i].x, 0);
    atomicStore(&impulses[i].y, 0);
    atomicStore(&impulses[i].z, 0);
    atomicStore(&impulses[i].degree, 0u);
    atomicStore(&state.particles[i].fraction, one);
    state.particles[i].garment = select(0u, 1u, velocityOffset[i].w > 0.5);
  }
  if (i < 2u * (mesh.bins+1u)) { atomicStore(&heads[i], emptyLink); }
  let g = groupId.x;
  if (g >= 2u) { return; }
  var sum = vec4f(0);
  var aLo = vec3f(1e30);
  var aHi = -aLo;
  var bLo = aLo;
  var bHi = aHi;
  for (var j = lane; j < mesh.nv; j += 128u) {
    // Other groups may still be writing state.particles.
    if (select(0u, 1u, velocityOffset[j].w > 0.5) != g) { continue; }
    let a = old[j].xyz;
    let b = proposed[j].xyz;
    sum += vec4f(b-a, 1.0);
    aLo = min(aLo,a);
    aHi = max(aHi,a);
    bLo = min(bLo,b);
    bHi = max(bHi,b);
  }
  sums[lane] = sum;
  startLo[lane] = aLo;
  startHi[lane] = aHi;
  endLo[lane] = bLo;
  endHi[lane] = bHi;
  for (var k = 64u; k > 0u; k >>= 1u) {
    workgroupBarrier();
    if (lane < k) {
      sums[lane] += sums[lane+k];
      startLo[lane] = min(startLo[lane], startLo[lane+k]);
      startHi[lane] = max(startHi[lane], startHi[lane+k]);
      endLo[lane] = min(endLo[lane], endLo[lane+k]);
      endHi[lane] = max(endHi[lane], endHi[lane+k]);
    }
  }
  if (lane == 0u) {
    let d = sums[0].xyz / max(1.0, sums[0].w);
    state.mean[g] = vec4f(d, 0);
    state.lower[g] = vec4f(min(startLo[0]+min(vec3f(0),d), endLo[0])-vec3f(padding), 0);
    state.upper[g] = vec4f(max(startHi[0]+max(vec3f(0),d), endHi[0])+vec3f(padding), 0);
  }
}

struct Box { lo: vec3f, hi: vec3f }

// mix(a + q*C, b, t) for any two fractions q,t stays in the box of
// a, a+C and b. One world-space hash can serve both truncation passes.
fn sweep(i: u32) -> Box {
  let a = old[i].xyz;
  let b = proposed[i].xyz;
  let c = a + state.mean[state.particles[i].garment].xyz;
  return Box(min(min(a,b),c)-vec3f(padding), max(max(a,b),c)+vec3f(padding));
}
fn merged(a: Box, b: Box) -> Box {
  return Box(min(a.lo,b.lo), max(a.hi,b.hi));
}
fn sweepEdge(ids: vec2u) -> Box {
  return merged(sweep(ids.x), sweep(ids.y));
}
fn voxel(p: vec3f) -> vec3i {
  return vec3i(floor(p*72.0));
}
fn bucket(cell: vec3i) -> u32 {
  let u = bitcast<vec3u>(cell) * vec3u(73856093u, 19349663u, 83492791u);
  return (u.x ^ u.y ^ u.z) & (mesh.bins-1u);
}

@compute @workgroup_size(128)
fn grid(@builtin(global_invocation_id) tid: vec3u) {
  let i = tid.x;
  if (i >= mesh.nv+mesh.ne) { return; }
  let point = i < mesh.nv;
  let id = select(i-mesh.nv, i, point);
  var b: Box;
  if (point) { b = sweep(id); }
  else { b = sweepEdge(mesh.elements[id].ids.xy); }
  let base = select(mesh.bins+1u, 0u, point);
  let lo = voxel(b.lo);
  let span = voxel(b.hi)-lo+vec3i(1);
  var entry = slots*i;
  if (any(span > vec3i(3))) {
    // Oversized sweeps use a list that every query will visit.
    let link = atomicExchange(&heads[base+mesh.bins], entry);
    nodes[entry] = GridNode(b.lo, link, b.hi, id);
    return;
  }
  for (var z = 0; z < span.z; z++) {
    for (var y = 0; y < span.y; y++) {
      for (var x = 0; x < span.x; x++) {
        let key = base + bucket(lo+vec3i(x,y,z));
        let link = atomicExchange(&heads[key], entry);
        nodes[entry] = GridNode(b.lo, link, b.hi, id);
        entry++;
      }
    }
  }
}

fn sq(v: vec3f) -> f32 { return dot(v,v); }
fn closestOnEdge(p: vec3f, a: vec3f, b: vec3f) -> vec3f {
  let e = b-a;
  return a + e*clamp(dot(p-a,e)/max(sq(e),1e-20), 0.0, 1.0);
}
fn closestOnTriangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let n = cross(b-a,c-a);
  if (sq(n) > 1e-24 && dot(cross(b-a,p-a),n) >= 0.0 &&
      dot(cross(c-b,p-b),n) >= 0.0 && dot(cross(a-c,p-c),n) >= 0.0) {
    return p - n*(dot(p-a,n)/sq(n));
  }
  // The edge fallback also handles a collapsed triangle.
  var x = closestOnEdge(p,a,b);
  let y = closestOnEdge(p,b,c);
  let z = closestOnEdge(p,c,a);
  if (sq(p-y) < sq(p-x)) { x=y; }
  return select(x,z,sq(p-z) < sq(p-x));
}

struct Closest { x: vec3f, y: vec3f }
fn closestEdges(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> Closest {
  let e = b-a;
  let f = d-c;
  let n = cross(e,f);
  let det = sq(n);
  let st = vec2f(dot(cross(c-a,f),n), dot(cross(c-a,e),n));
  if (det > 1e-24 && min(st.x,st.y) >= 0.0 && max(st.x,st.y) <= det) {
    return Closest(a+e*(st.x/det), c+f*(st.y/det));
  }
  var x = a;
  var y = closestOnEdge(a,c,d);
  var q = closestOnEdge(b,c,d);
  if (sq(q-b) < sq(y-x)) { x=b; y=q; }
  q = closestOnEdge(c,a,b);
  if (sq(q-c) < sq(y-x)) { x=q; y=c; }
  q = closestOnEdge(d,a,b);
  if (sq(q-d) < sq(y-x)) { x=q; y=d; }
  return Closest(x,y);
}

fn shift(g: u32) -> vec3f {
  return state.mean[g].xyz * bitcast<f32>(atomicLoad(&state.scaleBits));
}

// Reserve slack in proportion to approaching motion. A safe common prefix
// uses signed closing speed. When a receding vertex grants extra travel, it
// too advances by at least that prefix, so max(local,prefix) remains safe.
// Nonnegative float bit patterns can be reduced with unsigned atomicMin.
fn limitPair(i: u32, j: u32, u: f32, v: f32, available: f32) {
  let approach = max(0.0,u) + max(0.0,v);
  if (approach <= available || approach < 1e-8) { return; }
  let bound = bitcast<u32>(available/approach);
  if (u > 0.0) { atomicMin(&state.particles[i].fraction, bound); }
  if (v > 0.0) { atomicMin(&state.particles[j].fraction, bound); }
  if (u+v > available && u+v >= 1e-8) {
    let g = state.particles[i].garment;
    atomicMin(&state.prefix[g], bitcast<u32>(available/(u+v)));
  }
}

// Estimate load from the normal speed denied at the actual closest points.
// Truncating a remote corner does not imply a loaded contact.
fn storeImpact(id: vec4u, weight: vec4f, n: vec3f, denied: f32) {
  if (denied <= 1e-7) { return; }
  let index = atomicAdd(&impacts.count, 1u);
  if (index >= arrayLength(&impacts.records)) { return; }
  impacts.records[index] = Impact(id, weight, vec4f(n, denied*impacts.inverseStep));
  for (var k = 0u; k < 4u; k++) {
    atomicAdd(&impulses[id[k]].degree, 1u);
  }
}

// Reserve a compressible shell between the two closest points. Thin rest
// elements may need less than the nominal compressed spacing of 0.52 mm.
fn freeGap(id: vec4u, dist: f32) -> f32 {
  let shell = min(min(mesh.elements[id.x].gap, mesh.elements[id.y].gap),
                  min(mesh.elements[id.z].gap, mesh.elements[id.w].gap));
  return 0.94 * max(0.0, dist - min(shell, max(0.00052,0.52*dist)));
}

fn solvePair(id: vec4u) {
  let a = old[id.x].xyz;
  let b = old[id.y].xyz;
  let c = old[id.z].xyz;
  let d = old[id.w].xyz;
  var points: Closest;
  if (triangles) { points = Closest(closestOnTriangle(d,a,b,c), d); }
  else { points = closestEdges(a,b,c,d); }
  let x = points.x;
  let y = points.y;
  let dist = length(y-x);
  // DAT requires initially separated elements.
  if (dist < 1e-8) { return; }
  let n = (y-x)/dist;
  let ga = state.particles[id.x].garment;
  let gb = state.particles[id.w].garment;
  if (translationOnly) {
    // A single scale on both garment translations bounds their relative
    // travel without dragging stationary cloth along with the other layer.
    let closing = dot(state.mean[ga].xyz - state.mean[gb].xyz, n);
    if (closing <= 0.0 || closing <= 0.94*(dist-0.00145)) { return; }
    let gap = freeGap(id,dist);
    if (closing > gap) { atomicMin(&state.scaleBits, bitcast<u32>(gap/closing)); }
    return;
  }

  let stepA = shift(ga);
  let stepB = shift(gb);
  let closing = dot(stepA-stepB,n);
  let u = dot(proposed[id.x].xyz-a-stepA,n);
  let v = dot(proposed[id.y].xyz-b-stepA,n);
  let w = -dot(proposed[id.w].xyz-d-stepB,n);
  var s: f32;
  var p: f32;
  var q: f32;
  if (triangles) {
    s = dot(proposed[id.z].xyz-c-stepA,n);
    p = max(0.0,max(u,max(v,s)));
    q = max(0.0,w);
  } else {
    s = -dot(proposed[id.z].xyz-c-stepB,n);
    p = max(0.0,max(u,v));
    q = max(0.0,max(s,w));
  }
  if (p+q < 1e-8 || p+q+closing <= 0.94*(dist-0.00145)) { return; }
  let available = max(0.0, freeGap(id,dist)-closing);
  if (p+q <= available) { return; }
  if (ga != gb) { atomicOr(&state.coupled,1u); }
  let da = max(0.0,dot(x-a,n));
  let db = max(0.0,dot(x-b,n));
  let dd = max(0.0,dot(d-y,n));
  limitPair(id.x,id.w,u,w,available+0.94*(da+dd));
  limitPair(id.y,id.w,v,w,available+0.94*(db+dd));
  if (triangles) {
    limitPair(id.z,id.w,s,w,available+0.94*max(0.0,dot(x-c,n)));
    let area = cross(b-a,c-a);
    let det = sq(area);
    if (det <= 1e-24) { return; }
    let uv = vec2f(dot(cross(x-a,c-a),area),dot(cross(b-a,x-a),area))/det;
    var bary = max(vec3f(0),vec3f(1.0-uv.x-uv.y,uv));
    bary /= bary.x+bary.y+bary.z;
    storeImpact(id,vec4f(bary,-1),n,dot(bary,vec3f(u,v,s))+w-available);
  } else {
    let dc = max(0.0,dot(c-y,n));
    limitPair(id.x,id.z,u,s,available+0.94*(da+dc));
    limitPair(id.y,id.z,v,s,available+0.94*(db+dc));
    let ta = clamp(dot(x-a,b-a)/max(sq(b-a),1e-20),0.0,1.0);
    let tb = clamp(dot(y-c,d-c)/max(sq(d-c),1e-20),0.0,1.0);
    let weight = vec4f(1.0-ta,ta,tb-1.0,-tb);
    storeImpact(id,weight,n,dot(weight,vec4f(u,v,-s,-w))-available);
  }
}

// Four specialized pipelines share this traversal. VT queries the point
// table, EE queries earlier edges only. The translation phases need only
// cross-garment pairs and skip areas outside the other garment's bounds.
@compute @workgroup_size(128)
fn query(@builtin(global_invocation_id) tid: vec3u) {
  let i = tid.x;
  if (i >= select(mesh.ne,mesh.nt,triangles)) { return; }
  if (translationOnly) {
    if (any(state.lower[0].xyz > state.upper[1].xyz) ||
        any(state.lower[1].xyz > state.upper[0].xyz)) { return; }
  }
  let ids = mesh.elements[select(i,mesh.ne+i,triangles)].ids;
  var box = sweepEdge(ids.xy);
  if (triangles) { box = merged(box, sweep(ids.z)); }
  let base = select(mesh.bins+1u,0u,triangles);
  let count = select(i,mesh.nv,triangles);
  let first = select(mesh.nv,0u,triangles);
  let opposite = 1u - state.particles[ids.x].garment;
  if (translationOnly) {
    if (any(box.lo > state.upper[opposite].xyz) ||
        any(state.lower[opposite].xyz > box.hi)) { return; }
  }
  let lo = voxel(box.lo);
  let span = voxel(box.hi)-lo+vec3i(1);
  // Huge sweeps use the first record of each potential partner, avoiding
  // an unbounded voxel walk. Every object has a first record.
  let scanAll = any(span > vec3i(4));
  let cells = select(span.x*span.y*span.z, 0, scanAll);
  for (var k = 0; k <= cells; k++) {
    let cell = lo + vec3i(k%span.x, (k/span.x)%span.y, k/(span.x*span.y));
    var slot = 0u;
    if (!scanAll) {
      let key = select(bucket(cell),mesh.bins,k == cells);
      slot = atomicLoad(&heads[base+key]);
    }
    while (select(slot != emptyLink, slot < count, scanAll)) {
      let link = select(slot,(first+slot)*slots,scanAll);
      let other = nodes[link];
      slot = select(other.link,slot+1u,scanAll);
      if (other.id >= count || any(box.lo > other.hi) || any(other.lo > box.hi)) { continue; }
      // The first shared cell owns the pair. Check the exact node within
      // the object's block as two different cells can hash to the same bin.
      if (k != cells) {
        if (any(cell != voxel(max(box.lo,other.lo)))) { continue; }
        let origin = voxel(other.lo);
        let size = voxel(other.hi)-origin+vec3i(1);
        let delta = cell-origin;
        if (link%slots != u32(delta.x+size.x*(delta.y+size.y*delta.z))) { continue; }
      }
      if (triangles) {
        if (translationOnly && state.particles[other.id].garment != opposite) { continue; }
        if (any(ids == vec3u(other.id))) { continue; }
        solvePair(vec4u(ids,other.id));
      } else {
        let j = mesh.elements[other.id].ids.xy;
        if (translationOnly && state.particles[j.x].garment != opposite) { continue; }
        if (any(ids.xy == j) || any(ids.xy == j.yx)) { continue; }
        solvePair(vec4u(ids.xy,j));
      }
    }
  }
}

@compute @workgroup_size(128)
fn applyContact(@builtin(global_invocation_id) tid: vec3u) {
  let i = tid.x;
  if (i >= mesh.nv) { return; }
  let g = state.particles[i].garment;
  var safe = atomicLoad(&state.prefix[g]);
  if (atomicLoad(&state.coupled) != 0u) {
    safe = min(safe,atomicLoad(&state.prefix[1u-g]));
  }
  let t = bitcast<f32>(max(safe,atomicLoad(&state.particles[i].fraction)));
  if (t < 1.0) {
    let d = shift(g);
    let p = proposed[i];
    proposed[i] = vec4f(old[i].xyz+d+(p.xyz-old[i].xyz-d)*t, p.w);
  }
}

fn scatter(i: u32, amount: vec3i) {
  atomicAdd(&impulses[i].x,amount.x);
  atomicAdd(&impulses[i].y,amount.y);
  atomicAdd(&impulses[i].z,amount.z);
}

// Velocities are reconstructed by the caller before this dispatch. Read
// them frozen, accumulate Jacobi impulses, then apply in a separate dispatch.
@compute @workgroup_size(128)
fn solveFriction(@builtin(global_invocation_id) tid: vec3u) {
  let i = tid.x;
  let count = atomicLoad(&impacts.count);
  let overflow = count > arrayLength(&impacts.records);
  if (i == 0u) {
    let totals = impacts.totals;
    impacts.totals = vec4u(totals.x+1u,totals.y+count,max(totals.z,count),
                           totals.w+select(0u,1u,overflow));
  }
  // DAT still applies to every pair on overflow. Skip all friction for
  // the substep to avoid accepting a scheduling-dependent subset.
  if (i >= count || overflow) { return; }
  let c = impacts.records[i];
  let w = c.weight;
  let n = c.normalLoad.xyz;
  var vel: array<vec3f,4>;
  var invMass: vec4f;
  var degree = 1u;
  for (var k = 0u; k < 4u; k++) {
    let id = c.id[k];
    vel[k] = velocity[id].xyz;
    invMass[k] = proposed[id].w;
    degree = max(degree,atomicLoad(&impulses[id].degree));
  }
  // Relative to the last vertex, a common translation cancels exactly.
  var rel = (vel[0]-vel[3])*w.x+(vel[1]-vel[3])*w.y+(vel[2]-vel[3])*w.z;
  let first = velocityOffset[c.id.x];
  let last = velocityOffset[c.id.w];
  if (first.w != last.w) {
    rel += (first.xyz-last.xyz)*w.x+(velocityOffset[c.id.y].xyz-last.xyz)*w.y
                                     +(velocityOffset[c.id.z].xyz-last.xyz)*w.z;
  }
  let tangent = rel-dot(rel,n)*n;
  let slip = length(tangent);
  let inverseMass = dot(invMass,w*w);
  if (slip < 1e-6 || inverseMass < 1e-8) { return; }
  let dir = -tangent/slip;
  let load = c.normalLoad.w;
  var magnitude = min(8.0,select(impacts.muSlide*load,slip,slip <= impacts.muStick*load)/inverseMass);
  // Preserve the speed guard in the stored frame. Limit the whole pair
  // together so the two sides still exchange equal and opposite impulses.
  for (var k = 0u; k < 4u; k++) {
    let gain = w[k]*invMass[k];
    let end = vel[k] + dir*(gain*magnitude);
    if (sq(end) > 1.2*1.2 && abs(gain) > 1e-8) {
      let d = sign(gain)*dot(vel[k],dir);
      let room = max(0.0,1.2*1.2-sq(vel[k]));
      magnitude = min(magnitude,(sqrt(d*d+room)-d)/abs(gain));
    }
  }
  // Symmetric degree relaxation and fixed-point cumulative rounding give
  // an exactly zero integer sum without floating-point atomics.
  let j = dir*(magnitude*momentumScale/f32(degree));
  let a = vec3i(round(j*w.x));
  let ab = vec3i(round(j*(w.x+w.y)));
  let abc = vec3i(round(j*(-w.w)));
  scatter(c.id.x,a);
  scatter(c.id.y,ab-a);
  scatter(c.id.z,abc-ab);
  scatter(c.id.w,-abc);
}

@compute @workgroup_size(128)
fn applyFriction(@builtin(global_invocation_id) tid: vec3u) {
  let i = tid.x;
  if (i >= arrayLength(&impulses) || atomicLoad(&impulses[i].degree) == 0u) { return; }
  let j = vec3f(vec3i(atomicLoad(&impulses[i].x), atomicLoad(&impulses[i].y),
                      atomicLoad(&impulses[i].z))) / momentumScale;
  let v = velocity[i];
  velocity[i] = vec4f(v.xyz + proposed[i].w*j, v.w);
}
`;
