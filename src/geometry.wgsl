// Step floats 68..75 from solver.hpp. Pose and garment split must describe
// the same substep as the particles and normals bound below.
struct GeometryStep {
    pose: vec4f,
    shirt: vec4f,
}
struct SurfaceNode {
    rest: vec4f,
    seams: vec4f,
    link: vec4u,
}
@group(0) @binding(0) var<uniform> motion: GeometryStep;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> normals: array<vec4f>;
@group(0) @binding(3) var<storage, read> stencil: array<SurfaceNode>;
@group(0) @binding(4) var<storage, read_write> surface: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> shading: array<vec4f>;

@compute @workgroup_size(128)
fn articulate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= arrayLength(&surface)) { return; }
    let p = positions[i].xyz;
    let n = normals[i].xyz;
    let deform = sagittal(p, motion.pose.xy);
    // Inverse-transpose of the sagittal shear. Keep bind Z in W for seams.
    let normal = vec3f(n.xy - n.z * deform.yz, n.z);
    surface[i] = vec4f(p.xy, p.z + deform.x, p.z);
    shading[i] = vec4f(normalize(normal), 0.0);
}

@compute @workgroup_size(128)
fn subdivide(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= arrayLength(&surface)) { return; }
    let id = stencil[i].link;
    let a = positions[id.x].xyz;
    let b = positions[id.y].xyz;
    let u = normals[id.x];
    let v = normals[id.y];
    var normal = normalize(u.xyz + select(vec3f(0.0), v.xyz, dot(u.xyz, v.xyz) > -0.85));
    // Hermite midpoint. Limit the displacement to 0.20 mm on either side
    // of the compressed contact shell to preserve sharp, folded layers.
    let offset = clamp(0.125 * dot(b - a, v.xyz - u.xyz), -0.00020, 0.00020);
    var p = 0.5 * (a + b) + offset * normal;
    if (id.w != 0u) {
        let tangent = positions[id.z].xyz - a;
        let outwards = normalize(cross(tangent, normal));
        let angle = 0.785398163 * f32(id.w);
        let rim = cos(angle) * normal + sin(angle) * outwards;
        // Lighter jersey binding above, thicker elastic below.
        let radius = select(0.00061, 0.00022, id.x >= u32(motion.shirt.y));
        p += radius * (rim - normal);
        normal = rim;
    }
    surface[i] = vec4f(p, 1.0);
    shading[i] = vec4f(normal, 0.5 * (u.w + v.w));
}
