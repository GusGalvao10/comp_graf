struct Global {
  projection: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> global: Global;

struct Matrix {
  vertex: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

@vertex
fn vs_main(
  @builtin(instance_index) instance_index: u32,
  @location(0) coord: vec3<f32>,
) -> @builtin(position) vec4<f32> {
  let pos_mundo = matrix[instance_index].vertex * vec4<f32>(coord, 1.0);
  return global.projection * pos_mundo;
}
