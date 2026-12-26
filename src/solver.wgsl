// Native layout from solver.hpp and fabric.hpp, including column-major matrices.
// All distances are in metres. The step and face strides are 336 and 48 bytes.
struct Step {
    body: mat4x4f,
    oldBody: mat4x4f,
    clock: vec4f,           // dt, time, travel, wind
    grab: vec4f,            // patch centre in rest space and its radius
    destination: vec4f,
    carrier: vec4f,
    lastCarrier: vec4f,
    frameAcceleration: mat4x4f,
    pose: vec4f,
    shirt: vec4f,           // travel, first shirt index, upper grip, previous travel
    upper: vec4f,
    lastUpper: vec4f,
}
struct Node { rest: vec4f, seams: vec4f, span: vec4u }
struct Face { j: u32, k: u32, warp: f32, weft: f32, uv: vec4f, shear: vec4f }
struct Hinge { ids: vec4u, w: vec4f }
struct Dispatch { start: u32, count: u32, stepID: u32, padding: u32 }

@group(0) @binding(0) var<uniform> steps: array<Step, 8>;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> old: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> inertia: array<vec4f>;
@group(0) @binding(5) var<storage, read> nodes: array<Node>;
@group(0) @binding(6) var<storage, read> faces: array<Face>;
@group(0) @binding(7) var<storage, read> hinges: array<Hinge>;
@group(0) @binding(8) var<storage, read> order: array<u32>;
@group(0) @binding(9) var<storage, read_write> normals: array<vec4f>;
@group(0) @binding(10) var field: texture_3d<f32>;
@group(0) @binding(11) var linearClamp: sampler;
@group(0) @binding(12) var<storage, read> threading: array<vec4f>;
@group(0) @binding(13) var<storage, read_write> velocityOffset: array<vec4f>;
@group(1) @binding(0) var<uniform> work: Dispatch;

fn capped(p: vec3f, cap: f32) -> vec3f {
    return p * min(1.0, cap * inverseSqrt(max(dot(p, p), 1e-18)));
}
fn unit(p: vec3f) -> vec3f {
    return p * inverseSqrt(max(1e-18, dot(p, p)));
}
fn rotation(body: mat4x4f) -> mat3x3f {
    return mat3x3f(body[0].xyz, body[1].xyz, body[2].xyz);
}
fn localPos(body: mat4x4f, p: vec3f) -> vec3f {
    return transpose(rotation(body)) * (p - body[3].xyz);
}
fn isShirt(s: Step, id: u32) -> bool {
    return id >= u32(s.shirt.y);
}
fn forGarment(id: u32) -> Step {
    let s = steps[work.stepID];
    let upper = isShirt(s, id);
    var clock = s.clock;
    var grab = s.grab;
    if (upper) { clock.z = s.shirt.x; }
    if (upper != (s.shirt.z > 0.5)) { grab.w = 0.0; }
    return Step(s.body, s.oldBody, clock, grab, s.destination,
                select(s.carrier, s.upper, upper), select(s.lastCarrier, s.lastUpper, upper),
                s.frameAcceleration, s.pose, s.shirt, s.upper, s.lastUpper);
}
fn rack(s: Step) -> f32 {
    return smoothstep(0.41, 0.65, s.clock.z);
}
fn transport(s: Step) -> vec3f {
    let d = s.carrier.xyz - s.lastCarrier.xyz;
    return mix(rotation(s.body) * d, d, rack(s));
}
fn poseShift(s: Step, local: vec3f) -> vec3f {
    let dz = sagittal(local, s.pose.xy).x - sagittal(local, s.pose.zw).x;
    return dz * s.body[2].xyz;
}

fn probe(uv: vec3f) -> f32 {
    return textureSampleLevel(field, linearClamp, uv, 0.0).r;
}
fn projectBody(s: Step, p: vec3f, previous: vec3f) -> vec3f {
    const cells = vec3f(224.0, 480.0, 120.0);
    const base = vec3f(-0.448, -0.072, -0.240);
    const cell = 0.004;
    const skin = 0.0031;
    let q = localPos(s.body, p);
    let deform = sagittal(q, s.pose.xy);
    let uv = (q - vec3f(0.0, 0.0, deform.x) - base) / (cell * cells);
    if (any(uv < vec3f(0.0)) || any(uv > vec3f(1.0))) { return p; }
    let distanceToBody = probe(uv);
    if (distanceToBody >= skin * 1.5) { return p; }

    // Central differences in rest space, followed by the inverse shear's
    // transpose. Contact on the articulated form uses this world metric.
    let e = vec3f(1.0) / cells;
    let dx = vec3f(e.x, 0.0, 0.0);
    let dy = vec3f(0.0, e.y, 0.0);
    let dz = vec3f(0.0, 0.0, e.z);
    let raw = vec3f(probe(uv + dx) - probe(uv - dx),
                    probe(uv + dy) - probe(uv - dy),
                    probe(uv + dz) - probe(uv - dz)) / (2.0 * cell);
    let g = vec3f(raw.xy - deform.yz * raw.z, raw.z);
    let n = unit(g);
    let depth = skin - distanceToBody / clamp(length(g), 0.6, 1.5);
    if (depth <= 0.0) { return p; }
    let delta = q - localPos(s.body, previous);
    let tangent = delta - n * dot(delta, n);
    let mu = mix(0.63, 0.12, s.carrier.w);
    let friction = select(capped(tangent, 0.72 * mu * depth), tangent,
                          length(tangent) <= mu * depth);
    return (s.body * vec4f(q - friction + depth * n, 1.0)).xyz;
}

@compute @workgroup_size(128)
fn predict(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= work.count) { return; }
    let s = forGarment(i);
    let h = s.clock.x;
    let t = s.clock.y;
    let v = velocity[i].xyz;
    let n = normals[i].xyz;
    let p = x[i].xyz;
    let inverseMass = x[i].w;
    // Carry both ends of the collision interval with the moving body.
    let local = vec4f(localPos(s.oldBody, p), 1.0);
    let startPos = mix((s.body * local).xyz, p, rack(s));
    let previous = startPos + poseShift(s, local.xyz);
    old[i] = vec4f(previous, inverseMass);
    let air = vec3f(3.25 + 0.96 * sin(5.0 * t + 14.0 * p.y),
                    0.56 * sin(9.0 * p.z + 4.0 * t),
                   -2.3 + 1.5 * sin(3.0 * t + 12.0 * p.x)) * s.clock.w;
    let drift = transport(s);
    let offset = (startPos - p + drift) / h;
    velocityOffset[i] = vec4f(offset, select(0.0, 1.0, isShirt(s, i)));
    let relative = air - v - offset;
    let speed = dot(relative, n);
    let a = vec3f(0.0, -9.81, 0.0) + 3.2 * abs(speed) * speed * n
          + 0.22 * length(relative) * relative
          - (s.frameAcceleration * local).xyz * (1.0 - rack(s));
    let y = startPos + drift + capped(h * (exp(-1.5 * h) * v + h * a), 0.016);
    inertia[i] = vec4f(y, 0.00001 / (inverseMass * h * h));

    var mean = vec3f(0.0);
    let span = nodes[i].span;
    for (var f = 0u; f < span.y; f++) {
        mean += velocity[faces[span.x + f].j].xyz;
    }
    let warm = mix(0.018, 0.17, velocity[i].w) * (1.0 - s.carrier.w);
    let guess = startPos + drift + h * mix(v, mean / f32(span.y), 0.4) * 0.954 + h * h * a * warm;
    x[i] = vec4f(projectBody(s, guess, previous), inverseMass);
}

// A Gauss-Newton block for the three degrees of freedom of one particle.
fn accumulate(g: ptr<function, vec3f>, H: ptr<function, mat3x3f>, d: vec3f, strain: f32, k: f32) {
    *g += k * strain * d;
    let kd = k * d;
    *H += mat3x3f(d * kd.x, d * kd.y, d * kd.z);
}
fn membrane(g: ptr<function, vec3f>, H: ptr<function, mat3x3f>, p: vec3f, f: Face) {
    let a = x[f.j].xyz - p;
    let b = x[f.k].xyz - p;
    let u = f.uv.x * a + f.uv.y * b;
    let v = f.uv.z * a + f.uv.w * b;
    let lu = max(1e-4, length(u));
    let lv = max(1e-4, length(v));
    let U = u / lu;
    let V = v / lv;
    let du = -f.uv.x - f.uv.y;
    let dv = -f.uv.z - f.uv.w;
    let shear = dot(U, V);
    let su = max(0.0, lu - 1.14);
    let sv = max(0.0, lv - 1.23);
    accumulate(g, H, du * U, lu - 1.0, f.warp);
    accumulate(g, H, dv * V, lv - 1.0, f.weft);
    // Progressive stiffening of the knit beyond the toe region.
    accumulate(g, H, du * U, su / 3.0, f.warp * 48.0 * su * su);
    accumulate(g, H, dv * V, sv / 3.0, f.weft * 48.0 * sv * sv);
    let ds = (V - shear * U) * (du / lu) + (U - shear * V) * (dv / lv);
    accumulate(g, H, ds, shear, f.shear.x);
    let area = cross(u, v);
    let n = unit(area);
    let J = dot(area, n);
    if (J < 0.82) {
        accumulate(g, H, cross(v, n) * du + cross(n, u) * dv, J - 0.82, f.warp * 1.5);
    }
}

fn lowerTools(g: ptr<function, vec3f>, diag: ptr<function, f32>, s: Step, a: Node, p: vec3f) {
    let r = a.rest.xyz;
    let travel = s.clock.z;
    let band = 1.0 - smoothstep(0.012, 0.031, a.seams.x);
    let cuff = 1.0 - smoothstep(0.007, 0.020, a.seams.y);
    let clips = (1.0 - smoothstep(0.010, 0.034, abs(a.seams.z))) * band;
    let held = smoothstep(0.92, 1.0, travel);
    let seam = 1.0 - smoothstep(0.007, 0.024, min(abs(a.seams.z), abs(a.seams.w)));
    let k = (30.0 * band + 17.0 * cuff + 7.0 * seam) * s.carrier.w
          + (58.0 * clips + 0.85 * cuff + 0.18 * seam) * held;

    // The toe guides only push outwards while the cuffs pass the instep.
    let toes = smoothstep(0.134, 0.205, travel) * (1.0 - smoothstep(0.362, 0.406, travel));
    if (toes > 0.0 && abs(r.z) > 0.046) {
        let side = sign(r.z);
        let dx = abs(r.x) - 0.097;
        let radius = 0.102 - 0.62 * min(0.15, abs(dx)) * (abs(dx) / 0.085);
        let limit = min(abs(r.z) + 0.010, radius);
        let axis = s.body[2].xyz * side;
        let clearance = dot(p - s.body[3].xyz, axis) - side * s.carrier.z;
        if (clearance < limit) {
            *g += axis * (16.0 * toes * max(-0.014, clearance - limit));
            *diag += 16.0 * toes;
        }
    }
    if (k > 0.0) {
        var guide = r;
        let belt = smoothstep(0.91, 1.02, r.y);
        guide.x *= 1.0 + 0.15 * belt * s.carrier.w;
        guide.z *= 1.0 + (0.13 * belt + 0.04) * s.carrier.w;
        guide.z -= 0.01 * belt * s.carrier.w;
        guide.z += 0.003 * (1.0 - smoothstep(0.025, 0.245, abs(r.y + s.carrier.y - 0.012)))
                         * (1.0 - smoothstep(0.38, 0.48, travel));
        guide += s.carrier.xyz;
        guide = mix((s.body * vec4f(guide, 1.0)).xyz, guide, rack(s));
        *g += k * capped(p - guide, 0.017);
        *diag += k;
    }
}

fn upperTools(g: ptr<function, vec3f>, diag: ptr<function, f32>, s: Step, a: Node, p: vec3f, i: u32) {
    let r = a.rest.xyz;
    let opened = threading[i];
    let progress = s.clock.z;
    let unzip = s.carrier.w;
    let rackWeight = rack(s);
    let travelling = smoothstep(0.0, 0.011, progress) * (1.0 - smoothstep(0.895, 0.993, progress));
    // Support the full yoke while closing the shoulder strips.
    let shoulder = mix(opened.w, 1.0 - smoothstep(0.0, 0.063, a.seams.x), travelling);
    let cuffs = 1.0 - smoothstep(0.008, 0.028, a.seams.y);
    let seam = 1.0 - smoothstep(0.005, 0.024, abs(a.seams.z));
    let sleeve = smoothstep(0.148, 0.358, abs(opened.x));
    var guide = mix(r, opened.xyz, unzip);
    let y = guide.y + s.carrier.y;
    let forearm = smoothstep(0.90, 1.135, y);
    let upper = smoothstep(1.08, 1.32, y);
    let through = sleeve * unzip * (1.0 - rackWeight);
    guide.z -= through * (0.056 * forearm - 0.011 * upper);
    guide.x -= through * sign(guide.x) * (0.019 * forearm + 0.042 * upper);
    guide += s.carrier.xyz;
    guide = mix((s.body * vec4f(guide, 1.0)).xyz, guide, rackWeight);
    let grip = smoothstep(0.125, 0.153, abs(r.x)) * (1.0 - smoothstep(0.18, 0.212, abs(r.x)));
    var k = shoulder * (69.0 + 69.0 * grip * rackWeight);
    k += travelling * (15.0 + 31.0 * cuffs + 12.0 * seam + 14.0 * sleeve);
    k += smoothstep(0.88, 0.985, progress) * (2.2 * cuffs + 0.48 * seam + 0.16);
    if (k > 0.0) {
        *g += k * capped(p - guide, 0.023);
        *diag += k;
    }
}

fn tools(g: ptr<function, vec3f>, diag: ptr<function, f32>, s: Step, a: Node, p: vec3f, i: u32) {
    if (isShirt(s, i)) {
        upperTools(g, diag, s, a, p, i);
    } else {
        lowerTools(g, diag, s, a, p);
    }
    if (s.grab.w > 0.0) {
        let rel = a.rest.xyz - s.grab.xyz;
        let w = 1.0 - smoothstep(0.004, s.grab.w, length(rel));
        let grip = 16.0 * w;
        let goal = s.destination.xyz + rotation(s.body) * rel;
        *g += grip * capped(p - goal, 0.009);
        *diag += grip;
    }
}

fn descent(g: vec3f, hessian: mat3x3f, diagonal: f32) -> vec3f {
    // The inertia and positive diagonal shift keep the local block invertible.
    let d = diagonal + 12.0;
    let H = hessian + mat3x3f(vec3f(d, 0.0, 0.0),
                                   vec3f(0.0, d, 0.0),
                                   vec3f(0.0, 0.0, d));
    let co0 = cross(H[1], H[2]);
    let co1 = cross(H[2], H[0]);
    let co2 = cross(H[0], H[1]);
    let inv = transpose(mat3x3f(co0, co1, co2)) * (1.0 / dot(H[0], co0));
    return -(inv * g);
}

@compute @workgroup_size(64)
fn minimize(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= work.count) { return; }
    let i = order[work.start + gid.x];
    let s = forGarment(i);
    let a = nodes[i];
    let p = x[i].xyz;
    let inertial = inertia[i];
    var diagonal = inertial.w;
    var g = inertial.w * (p - inertial.xyz);
    var H: mat3x3f;
    tools(&g, &diagonal, s, a, p, i);
    for (var j = 0u; j < a.span.y; j++) {
        membrane(&g, &H, p, faces[a.span.x + j]);
    }
    for (var j = 0u; j < a.span.w; j++) {
        let h = hinges[a.span.z + j];
        let lap = h.w.x * p + h.w.y * x[h.ids.y].xyz
                + h.w.z * x[h.ids.z].xyz + h.w.w * x[h.ids.w].xyz;
        g += h.w.x * lap;
        diagonal += h.w.x * h.w.x;
    }
    let candidate = p + capped(0.92 * descent(g, H, diagonal), 0.00175);
    x[i] = vec4f(projectBody(s, candidate, old[i].xyz), x[i].w);
}

@compute @workgroup_size(128)
fn velocityStep(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= work.count) { return; }
    let s = forGarment(i);
    // The contact pass has already truncated position updates. Undo only the
    // frame change so the moving form contributes no spurious momentum.
    let previous = old[i].xyz;
    let origin = previous + transport(s) - poseShift(s, localPos(s.body, previous));
    let h = s.clock.x;
    let next = capped((x[i].xyz - origin) / h, 1.2);
    let v = velocity[i];
    let forcing = (inertia[i].xyz - origin) / h - exp(-1.5 * h) * v.xyz;
    let along = dot(next - v.xyz, forcing) / max(dot(forcing, forcing), 1e-7);
    velocity[i] = vec4f(next, mix(v.w, clamp(along, 0.0, 1.0), 0.35));
}

@compute @workgroup_size(128)
fn fabricNormals(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= arrayLength(&x)) { return; }
    let p = x[i].xyz;
    var n = vec3f(0.0);
    var strain = 0.0;
    let span = nodes[i].span;
    for (var j = 0u; j < span.y; j++) {
        let f = faces[span.x + j];
        let a = x[f.j].xyz - p;
        let b = x[f.k].xyz - p;
        n += cross(a, b);
        strain += max(length(a * f.uv.x + b * f.uv.y), length(a * f.uv.z + b * f.uv.w)) - 1.0;
    }
    normals[i] = vec4f(unit(n), strain / f32(span.y));
}
