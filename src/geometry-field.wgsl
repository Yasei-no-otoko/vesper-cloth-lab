// Body-local distance field. Section coordinates and polynomial slopes are
// identical to v4/native/vesper/shaders/form.glsl. All units are metres.
fn formJoin(a: f32, b: f32, k: f32) -> f32 {
    let d = max(k - abs(a - b), 0.0);
    return min(a, b) - 0.25 * d * d / k;
}

fn formShearedOval(p: vec3f, c: vec3f, r: vec3f, slope: vec2f) -> f32 {
    let q = (p - c) / r;
    let rho = length(q);
    var gradient = q / r;
    gradient.y -= slope.x * gradient.x + slope.y * gradient.z;
    return (rho - 1.0) / max(length(gradient) / max(rho, 0.001),
                              1.0 / max(max(r.x, r.y), r.z));
}

fn formOval(p: vec3f, c: vec3f, r: vec3f) -> f32 {
    return formShearedOval(p, c, r, vec2f(0.0));
}

// Hermite loft between elliptical sections. Section = (centre X, centre Z,
// X radius, Z radius). Divide by the full 3-D gradient, including the motion
// of the ellipse along Y, so sloping surfaces respond to normal contact.
fn formLoft(p: vec3f, y0: f32, y1: f32, a: vec4f, b: vec4f, da: vec4f, db: vec4f) -> f32 {
    let h = y1 - y0;
    let t = clamp((p.y - y0) / h, 0.0, 1.0);
    let slope = (b - a) / h;
    let c = 3.0 * slope - 2.0 * da - db;
    let d = da + db - 2.0 * slope;
    let s = a + h * t * (da + t * (c + t * d));
    let ds = da + t * (2.0 * c + 3.0 * t * d);
    let r = vec2f(s.z, s.w);
    let q = (vec2f(p.x, p.z) - vec2f(s.x, s.y)) / r;
    let rho = length(q);
    let u = q / max(rho, 0.001);
    let g = u / r;
    let gy = dot(g, vec2f(ds.x, ds.y) + u * vec2f(ds.z, ds.w));
    return (rho - 1.0) / max(sqrt(dot(g, g) + gy * gy), 1.0 / max(r.x, r.y));
}

fn formLeg(p: vec3f) -> f32 {
    // A pointed, booted foot slides through the cuff along the leg axis.
    const toe    = vec4f(0.095,  0.074, 0.040, 0.028);
    const ball   = vec4f(0.098,  0.061, 0.046, 0.035);
    const arch   = vec4f(0.098,  0.021, 0.035, 0.041);
    const heel   = vec4f(0.098, -0.014, 0.035, 0.049);
    const ankle  = vec4f(0.098, -0.020, 0.034, 0.038);
    const shin   = vec4f(0.098, -0.007, 0.039, 0.043);
    const calf   = vec4f(0.100, -0.009, 0.058, 0.066);
    const joint  = vec4f(0.098,  0.014, 0.052, 0.054);
    const knee   = vec4f(0.098,  0.019, 0.054, 0.057);
    const quad   = vec4f(0.097,  0.012, 0.066, 0.069);
    const thigh  = vec4f(0.098,  0.000, 0.083, 0.090);
    const upper  = vec4f(0.098, -0.005, 0.085, 0.098);
    const zero   = vec4f(0.0);
    const dBall  = vec4f(0.0, -0.76, 0.0, 0.12);
    const dArch  = vec4f(0.0, -0.88, -0.08, 0.17);
    const dHeel  = vec4f(0.0, -0.30, 0.0, 0.0);
    const dShin  = vec4f(0.0, 0.08, 0.13, 0.13);
    const dCalf  = vec4f(0.0, 0.06, 0.0, 0.0);
    const dJoint = vec4f(0.0, 0.17, 0.0, 0.0);
    const dKnee  = vec4f(0.0, 0.0, 0.07, 0.07);
    const dQuad  = vec4f(0.0, -0.09, 0.15, 0.18);
    const dThigh = vec4f(0.0, -0.09, 0.06, 0.14);
    if (p.y < 0.025) { return formOval(p, vec3f(toe.x, 0.025, toe.y), vec3f(toe.z, 0.025, toe.w)); }
    if (p.y < 0.055) { return formLoft(p, 0.025, 0.055, toe, ball, zero, dBall); }
    if (p.y < 0.102) { return formLoft(p, 0.055, 0.102, ball, arch, dBall, dArch); }
    if (p.y < 0.152) { return formLoft(p, 0.102, 0.152, arch, heel, dArch, dHeel); }
    if (p.y < 0.194) { return formLoft(p, 0.152, 0.194, heel, ankle, dHeel, zero); }
    if (p.y < 0.272) { return formLoft(p, 0.194, 0.272, ankle, shin, zero, dShin); }
    if (p.y < 0.407) { return formLoft(p, 0.272, 0.407, shin, calf, dShin, dCalf); }
    if (p.y < 0.491) { return formLoft(p, 0.407, 0.491, calf, joint, dCalf, dJoint); }
    if (p.y < 0.535) { return formLoft(p, 0.491, 0.535, joint, knee, dJoint, dKnee); }
    if (p.y < 0.620) { return formLoft(p, 0.535, 0.620, knee, quad, dKnee, dQuad); }
    if (p.y < 0.740) { return formLoft(p, 0.620, 0.740, quad, thigh, dQuad, dThigh); }
    if (p.y < 0.820) { return formLoft(p, 0.740, 0.820, thigh, upper, dThigh, zero); }
    return formOval(p, vec3f(upper.x, 0.820, upper.y), vec3f(upper.z, 0.090, upper.w));
}

fn formTorso(p: vec3f) -> f32 {
    const hips  = vec4f(0.0, -0.010, 0.183, 0.128);
    const waist = vec4f(0.0,  0.000, 0.153, 0.108);
    const ribs  = vec4f(0.0, -0.004, 0.159, 0.111);
    const chest = vec4f(0.0, -0.007, 0.194, 0.124);
    const zero = vec4f(0.0);
    const dWaist = vec4f(0.0, 0.04, -0.10, -0.05);
    const dRibs  = vec4f(0.0, -0.04, 0.14, 0.08);
    if (p.y < 0.910) { return formOval(p, vec3f(0.0, 0.910, hips.y), vec3f(hips.z, 0.094, hips.w)); }
    if (p.y < 1.045) { return formLoft(p, 0.910, 1.045, hips, waist, zero, dWaist); }
    if (p.y < 1.165) { return formLoft(p, 1.045, 1.165, waist, ribs, dWaist, dRibs); }
    var ribcage: f32;
    if (p.y < 1.341) {
        ribcage = formLoft(p, 1.165, 1.341, ribs, chest, dRibs, zero);
    } else {
        ribcage = formOval(p, vec3f(0.0, 1.341, chest.y), vec3f(chest.z, 0.158, chest.w));
    }
    let trapezius = formOval(p, vec3f(0.0, 1.413, -0.009), vec3f(0.236, 0.081, 0.086));
    return formJoin(ribcage, trapezius, 0.051);
}

fn formArm(p: vec3f) -> f32 {
    const palm     = vec4f(0.378,  0.031, 0.022, 0.043);
    const wrist    = vec4f(0.372,  0.024, 0.027, 0.034);
    const forearm  = vec4f(0.352, -0.009, 0.044, 0.048);
    const elbow    = vec4f(0.332, -0.025, 0.044, 0.046);
    const upper    = vec4f(0.313, -0.021, 0.051, 0.058);
    const shoulder = vec4f(0.228, -0.008, 0.063, 0.074);
    const zero = vec4f(0.0);
    const dWrist = vec4f(-0.11, -0.17, 0.08, 0.0);
    const dFore  = vec4f(-0.18, -0.22, 0.03, 0.0);
    const dElbow = vec4f(-0.27, 0.0, 0.01, 0.06);
    const dUpper = vec4f(-0.39, 0.08, 0.10, 0.14);
    const dShoulder = vec4f(-0.49, 0.0, 0.0, 0.0);
    if (p.y < 0.875) { return formOval(p, vec3f(palm.x, 0.875, palm.y), vec3f(palm.z, 0.054, palm.w)); }
    if (p.y < 0.935) { return formLoft(p, 0.875, 0.935, palm, wrist, zero, dWrist); }
    if (p.y < 1.070) { return formLoft(p, 0.935, 1.070, wrist, forearm, dWrist, dFore); }
    if (p.y < 1.160) { return formLoft(p, 1.070, 1.160, forearm, elbow, dFore, dElbow); }
    if (p.y < 1.220) { return formLoft(p, 1.160, 1.220, elbow, upper, dElbow, dUpper); }
    if (p.y < 1.392) { return formLoft(p, 1.220, 1.392, upper, shoulder, dUpper, dShoulder); }
    let cap = vec3f(p.x - (p.y - 1.392) * dShoulder.x, p.yz);
    return formShearedOval(cap, vec3f(shoulder.x, 1.392, shoulder.y),
                           vec3f(shoulder.z, 0.077, shoulder.w), vec2f(dShoulder.x, 0.0));
}

fn formDigit(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
    let v = b - a;
    let t = clamp(dot(p - a, v) / dot(v, v), 0.0, 1.0);
    return length(p - a - t * v) - r * (1.0 - 0.27 * t);
}

fn formHand(p: vec3f, arm: f32) -> f32 {
    // The glove is joined between the fingers. Round fingertips remain distinct.
    var d = formJoin(arm, formDigit(p, vec3f(0.379, 0.855, 0.003),
                                          vec3f(0.372, 0.793, 0.005), 0.012), 0.011);
    d = formJoin(d, formDigit(p, vec3f(0.379, 0.855, 0.022),
                                  vec3f(0.369, 0.776, 0.023), 0.013), 0.009);
    d = formJoin(d, formDigit(p, vec3f(0.379, 0.855, 0.041),
                                  vec3f(0.368, 0.769, 0.040), 0.014), 0.009);
    d = formJoin(d, formDigit(p, vec3f(0.379, 0.855, 0.060),
                                  vec3f(0.370, 0.779, 0.058), 0.013), 0.009);
    return formJoin(d, formDigit(p, vec3f(0.368, 0.892, 0.053),
                                     vec3f(0.349, 0.824, 0.082), 0.017), 0.012);
}

fn formHead(p: vec3f) -> f32 {
    // The tapered, forward-swept jaw leaves clearance above the collar.
    let jaw = max(1.697 - p.y, 0.0);
    let q = vec3f(p.xy, p.z - 2.6 * jaw * jaw);
    let h = select(0.103, 0.139, p.y < 1.697);
    return formShearedOval(q, vec3f(0.0, 1.697, 0.012),
                           vec3f(0.082, h, 0.106), vec2f(0.0, -5.2 * jaw));
}

fn bodyDistance(point: vec3f) -> f32 {
    let p = vec3f(abs(point.x), point.yz);
    if (p.y < 0.680) { return formLeg(p); }
    var d = formTorso(p);
    if (p.y < 1.0) {
        // Preserve the narrow inner channel required by two independent cuffs.
        let blend = mix(0.022, 0.046, smoothstep(0.01, 0.10, p.x));
        d = formJoin(d, formLeg(p), blend);
    }
    if (p.y < 1.540) {
        var arm = formArm(p);
        if (p.y < 0.955) { arm = formHand(p, arm); }
        d = formJoin(d, arm, 0.044);
    }
    if (p.y > 1.335) {
        let neck = formOval(p, vec3f(0.0, 1.515, -0.016), vec3f(0.057, 0.120, 0.063));
        d = formJoin(d, neck, 0.041);
        d = formJoin(d, formHead(p), 0.029);
    }
    return d;
}

// One workgroup handles a complete X row. The fitting form is symmetric in
// X, so only the first 112 samples need evaluation. Pair the half-floats
// without requiring shader-f16 or a writable r16float texture. 224 * 2
// bytes of texels occupy a 512 byte row for copyBufferToTexture.
@group(0) @binding(0) var<storage, read_write> packedField: array<u32>;
var<workgroup> halfRow: array<f32, 112>;

@compute @workgroup_size(112)
fn bakeField(@builtin(global_invocation_id) id: vec3u) {
    let p = vec3f(-0.448, -0.072, -0.240) + 0.004 * (vec3f(id) + vec3f(0.5));
    halfRow[id.x] = bodyDistance(p);
    workgroupBarrier();

    if (id.x < 56u) {
        let pair = vec2f(halfRow[2u * id.x], halfRow[2u * id.x + 1u]);
        let row = 128u * (id.y + 480u * id.z);
        packedField[row + id.x] = pack2x16float(pair);
        packedField[row + 111u - id.x] = pack2x16float(pair.yx);
    }
}
