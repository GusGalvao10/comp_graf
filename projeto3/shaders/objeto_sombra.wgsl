struct Global {
  projection: mat4x4<f32>,
  shadow_matrix: mat4x4<f32>,
  light_ambient: vec3<f32>,
  light_diffuse: vec3<f32>,
  light_specular: vec3<f32>,
  light_position: vec4<f32>,
  camera_position: vec4<f32>,
  pcf: i32,
}
@group(0) @binding(0) var<uniform> global: Global;

struct Matrix {
  vertex: mat4x4<f32>,
  normal: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Material {
  base_color: vec3<f32>,
  opacity: f32,
  specular_color: vec3<f32>,
  shininess: f32,
}
@group(2) @binding(0) var<uniform> material: Material;

@group(3) @binding(0) var shadow_texture: texture_depth_2d;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) pos_mundo: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) coord_sombra: vec4<f32>,
}

@vertex
fn vs_main(
  @builtin(instance_index) instance_index: u32,
  @location(0) coord: vec3<f32>,
  @location(1) normal: vec3<f32>,
) -> VertexOutput {
  let m = matrix[instance_index];
  let p = m.vertex * vec4<f32>(coord, 1.0);

  var out: VertexOutput;
  out.pos_mundo = p.xyz;
  out.normal = (m.normal * vec4<f32>(normal, 0.0)).xyz;
  out.coord_sombra = global.shadow_matrix * p;
  out.position = global.projection * p;
  return out;
}

fn teste_sombra(st: vec2<f32>, z: f32) -> f32 {
  return textureSampleCompareLevel(shadow_texture, shadow_sampler, st, z);
}

fn calcular_pcf(st: vec2<f32>, z: f32) -> f32 {
  let tam_mapa = vec2<f32>(textureDimensions(shadow_texture));
  let r = global.pcf;
  var soma = 0.0;
  for (var j = -r; j <= r; j++) {
    for (var i = -r; i <= r; i++) {
      let deslocamento = vec2<f32>(f32(i), f32(j)) / tam_mapa;
      soma += teste_sombra(st + deslocamento, z);
    }
  }
  let lado = f32(2 * r + 1);
  return soma / (lado * lado);
}

fn visibilidade_sombra(coord_sombra: vec4<f32>) -> f32 {
  let q = coord_sombra.xyz / coord_sombra.w;
  let st = q.xy;
  let z = q.z;
  let fora = st.x < 0.0 || st.x > 1.0 || st.y < 0.0 || st.y > 1.0 || z < 0.0 || z > 1.0;
  if (fora) {
    return 1.0;
  }
  return calcular_pcf(st, z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let n = normalize(in.normal);
  let l = normalize(global.light_position.xyz - in.pos_mundo);
  let v = normalize(global.camera_position.xyz - in.pos_mundo);

  var cor = material.base_color * global.light_ambient;

  let ndotl = dot(n, l);
  if (ndotl > 0.0) {
    let difusa = material.base_color * global.light_diffuse * ndotl;
    let r_luz = normalize(reflect(-l, n));
    let especular = material.specular_color * global.light_specular *
                    pow(max(0.0, dot(r_luz, v)), material.shininess);

    let vis = visibilidade_sombra(in.coord_sombra);
    cor += vis * (difusa + especular);
  }

  return vec4<f32>(cor, 1.0);
}
