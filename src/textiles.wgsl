// VESPER Cloth Lab • linear-light fragment materials, no bind groups.
// The caller selects a material uniformly per draw. We evaluate derivatives
// before choosing the outside/lining or branching over the embroidered text.
// World positions, closed patterns and seam coordinates are all in metres.

// Unit vectors matching native/vesper/shaders/view.glsl and textiles.glsl.
const KEY = vec3f(-0.54088126, 0.65062528, 0.53304240);
const TX_RIM = vec3f(0.74563011, 0.43765246, -0.50248986);
const TX_SOFTBOX = vec3f(-0.59702231, 0.09950372, 0.79602975);
const TX_TAU = 6.28318531;
const TX_TEAL = vec3f(0.008, 0.107, 0.142);
const TX_BERRY = vec3f(0.195, 0.020, 0.048);
const TX_INDIGO = vec3f(0.034, 0.043, 0.158);

fn txSat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn txSquare(x: f32) -> f32 { return x*x; }
fn txPow5(x: f32) -> f32 { return txSquare(txSquare(x))*x; }

// VESPER GGX with Schlick Fresnel and Smith visibility. Keep the half vector
// finite when the light is exactly opposite the view.
fn txBRDF(n: vec3f, v: vec3f, l: vec3f, base: vec3f, metal: f32, rough: f32) -> vec3f {
    let h = (v+l)*inverseSqrt(max(dot(v+l, v+l), 1e-8));
    let nl = txSat(dot(n, l));
    let nv = txSat(dot(n, v)) + 0.001;
    let nh = txSat(dot(n, h));
    let vh = txSat(dot(v, h));
    let f0 = mix(vec3f(0.04), base, metal);
    let f = f0 + (vec3f(1.0)-f0)*txPow5(1.0-vh);
    let a2 = txSquare(txSquare(rough));
    let d = a2/max(1e-6, 3.14159265*txSquare(nh*nh*(a2-1.0)+1.0));
    let k = txSquare(rough+1.0)*0.125;
    let vis = 0.25/((nl*(1.0-k)+k)*(nv*(1.0-k)+k));
    return nl*((1.0-metal)*base/3.14159265 + min(12.0, d*vis)*f);
}

fn txStudio(n: vec3f, v: vec3f, base: vec3f, metal: f32, rough: f32, nap: f32,
            visibility: f32, ao: f32) -> vec3f {
    let sky = vec3f(0.32, 0.42, 0.51);
    let ground = vec3f(0.19, 0.16, 0.14);
    let ambient = mix(ground, sky, txSat(0.5+0.5*n.y));
    var col = base*ambient*(1.0-0.79*metal)*ao;
    col += vec3f(4.3, 3.96, 3.53)*visibility*txBRDF(n, v, KEY, base, metal, rough);
    col += vec3f(1.05, 1.27, 1.53)*ao*txBRDF(n, v, TX_RIM, base, metal, rough);
    let r = reflect(-v, n);
    let grazing = 1.0-txSat(dot(n, v));
    let f0 = mix(vec3f(0.04), base, metal);
    // Softbox reflection, then the grazing lobe of short fibres.
    let box = smoothstep(0.78, 1.0, dot(r, TX_SOFTBOX));
    let env = mix(ground, sky, smoothstep(-0.8, 0.9, r.y)) + vec3f(0.60, 0.56, 0.51)*box;
    col += (f0+(vec3f(1.0)-f0)*txPow5(grazing))*env*(0.64-0.43*rough)*ao;
    col += nap*txSquare(grazing)*sqrt(max(base, vec3f(0.0)))*ao*(0.25+txSat(dot(n, TX_RIM)));
    return col;
}

// Integrate both edges of a stroke. Subpixel stitches retain their weight.
fn txLine(x: f32, halfWidth: f32, aa: f32) -> f32 {
    return smoothstep(-aa, aa, x+halfWidth)-smoothstep(-aa, aa, x-halfWidth);
}

// Filter the yarn at its projected frequency to avoid moiré in motion.
fn txCourse(cycles: f32) -> f32 {
    let footprint2 = txSquare(dpdx(cycles))+txSquare(dpdy(cycles));
    return cos(TX_TAU*cycles)*exp2(-4.1*footprint2);
}

fn txHash(p: vec2f) -> f32 {
    let q = fract(p.xyx*vec3f(0.1031, 0.1030, 0.0973));
    let h = q + vec3f(dot(q, q.yzx+vec3f(33.33)));
    return fract((h.x+h.y)*h.z);
}

fn txFleck(at: vec2f) -> f32 {
    let cell = floor(at);
    let t = fract(at);
    let f = t*t*(vec2f(3.0)-2.0*t);
    let hue = mix(mix(txHash(cell), txHash(cell+vec2f(1.0, 0.0)), f.x),
                  mix(txHash(cell+vec2f(0.0, 1.0)), txHash(cell+vec2f(1.0)), f.x), f.y);
    let aa = fwidth(at);
    return (hue-0.5)*exp2(-0.92*dot(aa, aa));
}

fn txSegment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b-a;
    return length(p-a-ab*txSat(dot(p-a, ab)/dot(ab, ab)));
}

// VESPER's original vector wordmark from film.hlsli. The caller passes an
// antialiasing radius in lettering space, before testing which letter to draw.
fn txWordmark(point: vec2f, aa: f32) -> f32 {
    if abs(point.x)>3.0 || abs(point.y)>0.74 { return 0.0; }
    let i = i32(floor(point.x+3.0));
    let q = vec2f(fract(point.x)-0.5, point.y);
    let a = vec2f(-0.265, 0.46);
    let b = vec2f(0.265, 0.46);
    let c = vec2f(-0.265, -0.46);
    let e = vec2f(0.265, -0.46);
    let left = vec2f(-0.265, 0.0);
    let right = vec2f(0.21, 0.0);
    var d = 2.0;
    if i==0 {
        let tip = vec2f(0.0, -0.46);
        d = min(txSegment(q, a, tip), txSegment(q, tip, b));
    }
    if i==1 || i==4 {
        d = min(min(txSegment(q, a, c), txSegment(q, left, right)),
                min(txSegment(q, a, b), txSegment(q, c, e)));
    }
    if i==2 {
        var u = vec2f(0.234, 0.355);
        for (var j=1; j<=14; j++) {
            let t = f32(j)/14.0;
            let r = 1.0-t;
            let k = r*r*r*vec2f(0.234, 0.355) + 3.0*r*r*t*vec2f(-0.09, 0.70)
                  + 3.0*r*t*t*vec2f(-0.57, 0.206);
            d = min(d, min(txSegment(q, u, k), txSegment(-q, u, k)));
            u = k;
        }
    }
    if i==3 || i==5 {
        d = min(txSegment(q, a, c), min(txSegment(q, a, vec2f(0.024, 0.46)),
                                       txSegment(q, left, vec2f(0.024, 0.0))));
        if q.x>=0.024 { d = min(d, abs(length(q-vec2f(0.024, 0.23))-0.23)); }
        if i==5 { d = min(d, txSegment(q, vec2f(-0.025, 0.0), e)); }
    }
    return txLine(d, 0.040, aa);
}

// Surface gradient in millimetres. Clamp the perturbation at edge-on folds.
fn txRelief(n: vec3f, p: vec3f, height: f32) -> vec3f {
    let dx = 1000.0*dpdx(p);
    let dy = 1000.0*dpdy(p);
    let r1 = cross(dy, n);
    let r2 = cross(n, dx);
    let det = dot(dx, r1);
    let grad = (dpdx(height)*r1+dpdy(height)*r2)*sign(det)/max(abs(det), 1e-6);
    return normalize(n-grad*inverseSqrt(1.0+12.0*dot(grad, grad)));
}

fn shadeTextile(p: vec3f, normal: vec3f, v: vec3f, rest: vec3f, seams: vec4f,
                visibility: f32, ao: f32, style: i32, outside: bool) -> vec3f {
    // The signed panel distances go through zero at the interpolated join.
    let s = 1000.0*seams;
    let aa = max(vec4f(0.048), 0.70*fwidth(s));
    let waist = s.x;
    let hem = s.y;
    let side = abs(s.z);
    let panel = abs(s.w);
    let band = 1.0-smoothstep(38.0-aa.x, 38.0+aa.x, waist);
    let cuff = 1.0-smoothstep(16.0-aa.y, 16.0+aa.y, hem);
    let body = (1.0-band)*(1.0-cuff);
    let inset = 1.0-smoothstep(19.0-aa.z, 19.0+aa.z, side);
    let bib = 1.0-smoothstep(-aa.w, aa.w, s.w);
    let dye = select(select(TX_TEAL, TX_INDIGO, style==2), TX_BERRY, style==1);
    let elastic = mix(dye*0.15, vec3f(0.005, 0.011, 0.021), 0.35);
    let thread = vec3f(0.72, 0.492, 0.248);
    var base = dye*(1.0+0.085*bib-0.36*inset);
    base = mix(base, elastic, band);
    base = mix(base, dye*0.57, cuff);

    // Blend the courses instead of interpolating wrapped angles. The body
    // and two leg tubes have distinct circumferences and yarn counts.
    let xy = rest.xz+vec2f(0.0, 0.006);
    let leg = xy-vec2f(select(0.098, -0.098, rest.x<0.0), 0.0);
    let angle = atan2(xy.x, select(xy.y, 1e-7, abs(xy.y)<1e-7))/TX_TAU;
    let ankle = atan2(leg.x, select(leg.y, 1e-7, abs(leg.y)<1e-7))/TX_TAU;
    let upper = smoothstep(0.798, 0.848, rest.y);
    let warp = mix(txCourse(ankle*308.0), txCourse(angle*500.0), upper);
    let weft = txCourse(waist/0.86);
    let rib = txCourse(angle*316.0);
    let course = s.z+110.0*rest.x;
    let slub = txFleck(vec2f(course*0.43, waist*0.29));
    let yarn = txFleck(vec2f(course*0.91, waist*1.08));
    base *= 1.0+0.12*slub+0.45*yarn+0.062*weft+mix(0.113*warp, 0.16*rib, band)+0.065*warp*weft;

    // Rounded flatlock seams, folded waistband and cuffs.
    var relief = 0.43*exp2(-txSquare(panel/2.45))-0.22*exp2(-txSquare(panel/0.75));
    relief += 0.46*exp2(-txSquare(side/2.1))-0.18*exp2(-txSquare((side-19.0)/1.1));
    relief *= smoothstep(37.0, 40.0, waist)*smoothstep(15.0, 18.0, hem);
    relief += 0.45*exp2(-txSquare((waist-36.5)/1.65))+0.35*exp2(-txSquare((hem-14.5)/1.8));
    let n = txRelief(normal, p, relief);
    var seam = max(txLine(panel, 0.70, aa.w), txLine(side-19.0, 0.55, aa.z));
    seam = max(body*seam, max(txLine(waist-38.0, 0.65, aa.x), txLine(hem-16.0, 0.62, aa.y)));
    base *= 1.0-0.44*seam;

    let vertical = 0.62+0.38*txCourse(waist/3.45);
    let horizontal = 0.63+0.37*mix(txCourse(ankle*153.0), txCourse(angle*257.0), upper);
    var piping = 0.38*txLine(waist-2.8, 0.54, aa.x)+0.78*txLine(waist-34.4, 0.54, aa.x);
    piping += 0.38*txLine(hem-3.0, 0.41, aa.y)+0.25*txLine(hem-13.0, 0.34, aa.y)*horizontal;
    piping += body*(0.52*txLine(side, 0.75, aa.z)+0.24*txLine(side-16.0, 0.30, aa.z)*vertical);
    piping += body*0.24*txLine(panel-2.14, 0.32, aa.w)*vertical;
    let letters = vec2f(rest.x*1000.0, 19.0-waist)/vec2f(18.5, 16.8);
    let logoAA = max(0.005, 0.64*max(fwidth(letters.x), fwidth(letters.y)));
    let mark = select(0.0, txWordmark(letters, logoAA), outside && rest.z>0.0);
    var gold = txSat(piping+mark);
    base = mix(base, thread*(1.0+0.086*weft), gold);
    var rough = mix(0.63-0.17*band-0.07*cuff-0.16*yarn-0.056*slub, 0.36, gold);
    if !outside {
        let lining = mix(dye*0.69, vec3f(0.038, 0.044, 0.058), 0.30+0.32*bib);
        base = mix(lining, elastic*0.68, band);
        base *= 1.0+0.17*weft+0.05*warp-0.42*seam+0.15*band*rib+0.21*piping;
        rough = 0.76-0.16*band;
        gold = 0.0;
    }
    return txStudio(n, v, base, 0.38*gold, rough, 0.28-0.11*band, visibility, ao);
}

// Keep the ivory fitting shell and bonded panels in local coordinates.
// For an animated form, pass the actual world position to txRelief so the
// surface gradient rotates with the mesh, without a global model uniform.
fn shadeFormWorld(localPos: vec3f, worldPos: vec3f, normal: vec3f, v: vec3f,
                  visibility: f32, ao: f32) -> vec3f {
    let mm = 1000.0*localPos;
    let x = abs(mm.x);
    let wrist = mm.y-935.0-0.24*(x-372.0);
    let ankle = mm.y-179.0;
    let collar = mm.y-1515.0;
    let raglan = (x+0.72*collar-66.0)*0.812;
    let neckMask = 1.0-smoothstep(80.0, 112.0, x);
    let armMask = smoothstep(249.0, 300.0, x);
    let chest = smoothstep(1280.0, 1320.0, mm.y)*(1.0-smoothstep(1508.0, 1516.0, mm.y));
    let joint = min(abs(ankle), min(abs(wrist)+400.0*(1.0-armMask), abs(collar)+400.0*(1.0-neckMask)));
    let aa = max(0.06, 0.68*fwidth(mm.y));
    let aaR = max(0.06, 0.68*fwidth(raglan));
    let edge = txLine(joint, 1.05, aa);
    let trim = txLine(joint-3.7, 0.46, aa);
    let bond = txLine(raglan, 1.1, aaR)*chest;

    let knee = smoothstep(350.0, 555.0, mm.y)-smoothstep(555.0, 759.0, mm.y);
    let hip = smoothstep(571.0, 844.0, mm.y)-smoothstep(994.0, 1288.0, mm.y);
    let panelWidth = 9.0+7.0*knee+20.0*hip+7.0*smoothstep(740.0, 1240.0, mm.y);
    let centre = -13.0+29.0*knee+14.0*smoothstep(680.0, 1124.0, mm.y);
    let panelDist = abs(mm.z-centre)-panelWidth;
    let panelAA = max(0.06, 0.68*fwidth(mm.z-centre));
    var side = smoothstep(107.0, 126.0, x)*(1.0-smoothstep(202.0, 234.0, x));
    side *= smoothstep(-1.0, 1.0, ankle)*(1.0-smoothstep(1270.0, 1330.0, mm.y));
    let inset = side*(1.0-smoothstep(-panelAA, panelAA, panelDist));
    let tape = side*txLine(panelDist, 0.75, panelAA);
    var relief = -0.74*exp2(-txSquare(joint/1.68))-0.32*exp2(-txSquare(raglan/1.8))*chest;
    relief -= 0.28*side*exp2(-txSquare(panelDist/1.14));
    let n = txRelief(normal, worldPos, relief);
    let shell = max(smoothstep(1511.0, 1519.0, mm.y), max(armMask*(1.0-smoothstep(-3.0, 3.0, wrist)),
                                                               1.0-smoothstep(-3.0, 3.0, ankle)));
    var base = mix(vec3f(0.632, 0.621, 0.589), vec3f(0.735, 0.719, 0.678), shell);
    base = mix(base, vec3f(0.454, 0.479, 0.488), inset);
    base *= 1.0-0.64*edge-0.15*trim-0.23*bond-0.27*tape;
    return txStudio(n, v, base, 0.0, 0.55-0.18*shell, 0.038, visibility, ao);
}

fn shadeForm(p: vec3f, n: vec3f, v: vec3f, visibility: f32, ao: f32) -> vec3f {
    return shadeFormWorld(p, p, n, v, visibility, ao);
}

// Orbital embroidery above the wordmark on the wearer's left chest.
fn txShirtBadge(chest: vec2f) -> f32 {
    let letters = chest/vec2f(12.4, 11.6);
    let aa = max(0.005, 0.64*max(fwidth(letters.x), fwidth(letters.y)));
    let turn = mat2x2f(vec2f(0.93969, -0.34202), vec2f(0.34202, 0.93969));
    let p = turn*(chest-vec2f(0.0, 18.0));
    let disk = length(p)-7.4;
    let orbit = length(p*vec2f(1.0, 3.25))-12.5;
    let planet = txLine(disk, 0.74, max(0.05, 0.68*fwidth(disk)));
    var ring = txLine(orbit, 1.53, max(0.05, 0.68*fwidth(orbit)));
    ring *= max(smoothstep(-1.0, 1.0, disk), 1.0-smoothstep(-1.0, 1.0, p.y));
    return max(max(ring, planet), txWordmark(letters, aa));
}

fn shadeShirt(pos: vec3f, normal: vec3f, v: vec3f, raw: vec3f, seams: vec4f,
              lit: f32, ao: f32, style: i32, outside: bool) -> vec3f {
    let s = 1000.0*seams;
    let aa = max(vec4f(0.055), 0.69*fwidth(s));
    let mm = 1000.0*raw;
    let x = abs(mm.x);
    let y = mm.y;
    let front = smoothstep(-6.0, 6.0, mm.z+8.0+15.0*smoothstep(220.0, 340.0, x));

    // Neck and both snap tapes share the same cut. s.w is signed arclength
    // from the collar junction, positive towards the sleeve tip.
    let topWidth = 16.8;
    let hemWidth = mix(22.0, 17.0, smoothstep(204.0, 250.0, x));
    let top = 1.0-smoothstep(-aa.x, aa.x, s.x-topWidth);
    let hem = 1.0-smoothstep(-aa.y, aa.y, s.y-hemWidth);
    let edging = max(top, hem);
    let sleeve = 1.0-smoothstep(-aa.z, aa.z, s.z);
    let flank = x-125.0-17.0*smoothstep(1105.0, 1310.0, y)+6.0*(1.0-front);
    let flankAA = max(0.055, 0.69*fwidth(flank));
    let panel = (1.0-sleeve)*smoothstep(-flankAA, flankAA, flank);
    let yoke = y-1355.0-0.00144*x*x;
    let yokeAA = max(0.055, 0.69*fwidth(yoke));
    let back = (1.0-front)*(1.0-sleeve);
    let vent = back*smoothstep(-yokeAA, yokeAA, yoke);

    // Cylindrical sleeve coordinates ease into a plane at the shoulder cap.
    let arm = smoothstep(-0.5, 0.5, -s.z);
    let axis = mat2x2f(vec2f(0.913, -0.409), vec2f(0.409, 0.913));
    let local = axis*(vec2f(x, y)-vec2f(228.0, 1392.0));
    let depth = abs(mm.z+8.0+14.0*smoothstep(216.0, 342.0, x));
    let roundU = 73.0*atan2(local.x, max(0.02, depth));
    let armU = mix(local.x, roundU, 1.0-smoothstep(-12.0, 61.0, local.y));
    let uv = mix(vec2f(154.0*atan2(mm.x, max(0.02, abs(mm.z+8.0))), y), vec2f(armU, local.y), arm);
    let warp = txCourse(uv.x*0.57);
    let weft = txCourse(uv.y*1.14);
    let rib = mix(txCourse(uv.x*0.43), txCourse(s.w*0.44), top);
    let jacquard = txCourse(dot(uv, vec2f(0.32, 0.25)))+txCourse(dot(uv, vec2f(0.32, -0.25)));
    let yarn = txFleck(uv*vec2f(0.92, 0.98));
    let slub = txFleck(uv*vec2f(0.52, 0.24));
    let dye = select(select(TX_INDIGO, TX_BERRY, style==1), TX_TEAL, style==0);
    let tape = mix(0.16*dye, vec3f(0.005, 0.010, 0.023), 0.46);
    var base = dye*mix(1.025, 0.51, sleeve);
    base = mix(base, dye*0.37, panel);
    base = mix(base, dye*0.72, vent);
    base = mix(base, tape, edging);
    var knit = 0.095*warp+0.069*weft+0.056*warp*weft;
    knit = mix(knit, 0.095*jacquard+0.053*weft, max(panel, vent));
    base *= 1.0+0.39*yarn+0.137*slub+mix(knit, 0.155*rib, edging);

    // Height must not depend on screen-space derivatives. txRelief takes
    // the first derivative after the hems, joints and studs are combined.
    let fold = 1.0-smoothstep(0.0, 4.0, min(s.x-topWidth, s.y-hemWidth));
    let torso = smoothstep(-0.8, 1.5, s.z);
    var relief = 0.48*exp2(-txSquare(s.z/2.6))-0.24*exp2(-txSquare(s.z/0.80));
    relief += 0.28*torso*exp2(-txSquare(flank/1.8));
    relief += 0.39*torso*(1.0-front)*exp2(-txSquare(yoke/2.3));
    relief *= 1.0-fold;
    relief += 0.45*exp2(-txSquare((s.x-topWidth+1.6)/1.60));
    relief += 0.41*exp2(-txSquare((s.y-hemWidth+1.6)/1.82));

    // Eight pairs of press studs per shoulder. fract gives the same wrapped
    // distance as GLSL mod for negative arclengths near the neckline.
    let along = 56.0*fract((s.w+6.0)/56.0)-28.0;
    let snap = length(vec2f(along, s.x-0.5*topWidth));
    let snapAA = max(0.06, 0.69*length(fwidth(s.xw)));
    let row = smoothstep(3.0, 12.0, s.w)*smoothstep(4.0, 13.0, s.y);
    let stud = row*(1.0-smoothstep(4.38-snapAA, 4.38+snapAA, snap));
    let rim = row*txLine(snap-3.78, 0.57, snapAA);
    let socket = row*txLine(snap, 1.72, snapAA);
    relief += row*(0.94*exp2(-txSquare(snap/4.2))+0.26*exp2(-txSquare((snap-3.85)/0.65)));
    let n = txRelief(normal, pos, relief);
    var joint = txLine(s.z, 0.66, aa.z);
    joint = max(joint, (1.0-sleeve)*txLine(flank, 0.60, flankAA));
    joint = max(joint, back*txLine(yoke, 0.74, yokeAA))*(1.0-edging);
    joint = max(joint, max(txLine(s.x-topWidth, 0.78, aa.x), txLine(s.y-hemWidth, 0.68, aa.y)));
    base *= 1.0-0.44*joint-0.31*row*txLine(snap-4.65, 0.54, snapAA);

    let stitch = 0.61+0.39*txCourse(uv.y/3.42);
    let cover = 0.62+0.38*txCourse(uv.x/3.14);
    let raglan = 0.48*txLine(s.z+2.7, 0.62, aa.z)+0.19*txLine(s.z-2.55, 0.38, aa.z)*stitch;
    var piping = raglan+0.20*(1.0-sleeve)*txLine(flank-2.3, 0.40, flankAA)*stitch;
    piping += 0.22*back*txLine(yoke-2.7, 0.42, yokeAA)*cover;
    piping *= 1.0-edging;
    piping += 0.61*txLine(s.x-2.2, 0.54, aa.x)+0.29*txLine(s.x-topWidth+3.15, 0.40, aa.x);
    piping += 0.56*txLine(s.y-3.1, 0.58, aa.y)+0.24*txLine(s.y-hemWidth+3.6, 0.42, aa.y)*cover;
    let logo = txShirtBadge(mm.xy-vec2f(73.0, 1336.0))*front;
    var gold = txSat(piping+logo);
    var rough = mix(0.64-0.15*edging-0.14*yarn-0.065*slub, 0.39, gold);
    let thread = vec3f(0.74, 0.53, 0.278);
    base = mix(base, thread*(1.0+0.094*weft), gold);
    if !outside {
        base = mix(0.63*dye+vec3f(0.012, 0.012, 0.018), 0.79*tape, edging);
        base *= 1.0+0.12*weft+0.13*yarn-0.38*joint+0.15*piping+0.13*edging*rib;
        rough = 0.75-0.12*edging;
        gold = 0.0;
    }
    var cap = mix(vec3f(0.070, 0.079, 0.091), vec3f(0.155, 0.119, 0.081), front);
    cap = mix(cap, thread, rim);
    cap = mix(cap, vec3f(0.018, 0.019, 0.021), socket*select(0.92, 0.18, outside));
    base = mix(base, cap, stud);
    rough = mix(rough, 0.32, stud);
    return txStudio(n, v, base, mix(0.37*gold, 0.81, stud), rough, 0.28-0.13*edging, lit, ao);
}
