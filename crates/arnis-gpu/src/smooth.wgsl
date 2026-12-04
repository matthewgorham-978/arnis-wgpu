// Finite values only. Missing/water samples use a validity flag: relying on NaN
// propagation is not portable across WGSL/Vulkan implementations.
struct Sample {
    height: f32,
    valid: f32,
    built: f32,
    reserved: f32,
};
struct Params {
    width: u32,
    rows: u32,
    radius: u32,
    output_start: u32,
    output_rows: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};
@group(0) @binding(0) var<storage, read> source: array<Sample>;
@group(0) @binding(1) var<storage, read_write> destination: array<Sample>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// Compensated accumulation limits drift for wide kernels and high elevations.
fn add(sum: ptr<function, vec4<f32>>, correction: ptr<function, vec4<f32>>, v: vec4<f32>) {
    let adjusted = v - *correction;
    let next = *sum + adjusted;
    *correction = (next - *sum) - adjusted;
    *sum = next;
}

fn convolve(x: u32, y: u32, vertical: bool) -> Sample {
    var sum = vec4<f32>(0.0);
    var correction = vec4<f32>(0.0);
    let center = select(x, y, vertical);
    let size = select(p.width, p.rows, vertical);
    for (var tap = 0u; tap <= 2u * p.radius; tap += 1u) {
        let coordinate = i32(center) + i32(tap) - i32(p.radius);
        if (coordinate < 0 || coordinate >= i32(size)) { continue; }
        let sx = select(u32(coordinate), x, vertical);
        let sy = select(y, u32(coordinate), vertical);
        let sample = source[sy * p.width + sx];
        let weight = weights[tap];
        add(&sum, &correction, vec4<f32>(
            sample.height * sample.valid * weight,
            sample.valid * weight,
            sample.built * weight,
            weight
        ));
    }
    var result = Sample(0.0, 0.0, 0.0, 0.0);
    if (sum.y > 0.0) {
        result.height = sum.x / sum.y;
        result.valid = 1.0;
    }
    if (sum.w > 0.0) { result.built = clamp(sum.z / sum.w, 0.0, 1.0); }
    return result;
}

// 64 lanes: portable to AMD wave32/wave64 hardware without subgroup features.
@compute @workgroup_size(8, 8, 1)
fn horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.width || id.y >= p.rows) { return; }
    destination[id.y * p.width + id.x] = convolve(id.x, id.y, false);
}

@compute @workgroup_size(8, 8, 1)
fn vertical(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.width || id.y >= p.output_rows) { return; }
    destination[id.y * p.width + id.x] = convolve(id.x, id.y + p.output_start, true);
}
