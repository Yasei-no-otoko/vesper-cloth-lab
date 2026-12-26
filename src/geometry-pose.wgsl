// Shared by the contact solver and the visible mannequin. See pose.glsl.
fn poseRamp(a: f32, b: f32, x: f32) -> vec2f {
    let u = clamp((x - a) / (b - a), 0.0, 1.0);
    return vec2f(u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / (b - a));
}

// Z displacement and its X and Y partial derivatives. The second pose
// coefficient brings the forward knee up during the middle of its swing.
fn sagittal(p: vec3f, pose: vec2f) -> vec3f {
    let one = vec2f(1.0, 0.0);
    let side = 2.0 * poseRamp(-0.012, 0.012, p.x) - one;
    var arm = poseRamp(0.203, 0.263, abs(p.x));
    if (p.x < 0.0) { arm.y = -arm.y; }
    let thigh = one - poseRamp(0.108, 0.898, p.y);
    let lower = poseRamp(0.107, 0.515, p.y);
    let upper = one - poseRamp(0.515, 0.865, p.y);
    let knee = vec2f(lower.x * upper.x, lower.y * upper.x + lower.x * upper.y);
    let hand = one - poseRamp(0.695, 1.428, p.y);
    let flex = max(0.0, side.x * pose.y);
    let leg = thigh * (side.x * pose.x) + knee * flex;
    let sleeve = hand * (-0.84 * side.x * pose.x);
    let blend = leg + arm.x * (sleeve - leg);
    let dx = side.y * (thigh.x * pose.x + select(0.0, knee.x * pose.y, flex > 0.0))
           + arm.y * (sleeve.x - leg.x);
    return vec3f(blend.x, dx, blend.y);
}

fn unpose(p: vec3f, pose: vec2f) -> vec3f {
    return vec3f(p.xy, p.z - sagittal(p, pose).x);
}
