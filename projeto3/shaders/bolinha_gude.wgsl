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

// cubemap e shadow map ficam no mesmo grupo porque o scene_graph so aceita 1 grupo de texturas
@group(3) @binding(0) var environment_texture: texture_cube<f32>;
@group(3) @binding(1) var environment_sampler: sampler;
@group(3) @binding(2) var shadow_texture: texture_depth_2d;
@group(3) @binding(3) var shadow_sampler: sampler_comparison;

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

fn calcular_pcf(st: vec2<f32>, z: f32) -> f32 {
  let tam_mapa = vec2<f32>(textureDimensions(shadow_texture));
  let r = global.pcf;
  var soma = 0.0;
  for (var j = -r; j <= r; j++) {
    for (var i = -r; i <= r; i++) {
      let deslocamento = vec2<f32>(f32(i), f32(j)) / tam_mapa;
      soma += textureSampleCompareLevel(shadow_texture, shadow_sampler, st + deslocamento, z);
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
  let v = normalize(global.camera_position.xyz - in.pos_mundo);
  let l = normalize(global.light_position.xyz - in.pos_mundo);
  let ndotv = max(dot(n, v), 0.0);

  // reflexao e refracao no cubemap com Z invertido para o sistema da WebGPU
  let dir_refl = reflect(-v, n) * vec3<f32>(1.0, 1.0, -1.0);
  let cor_reflexo = textureSample(environment_texture, environment_sampler, dir_refl).rgb;

  let dir_refr = refract(-v, n, 1.0 / 1.52) * vec3<f32>(1.0, 1.0, -1.0);
  let cor_refracao = textureSample(environment_texture, environment_sampler, dir_refr).rgb;

  let f0 = 0.06;
  let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 4.0);

  let vis = visibilidade_sombra(in.coord_sombra);
  let ndotl = max(dot(n, l), 0.0);
  let r_luz = normalize(reflect(-l, n));
  let especular = material.specular_color * global.light_specular *
                  pow(max(0.0, dot(r_luz, v)), material.shininess);

  let vidro_interno = material.base_color * (0.28 + 1.15 * cor_refracao) * (0.35 + 0.65 * vis)
                    + material.base_color * global.light_diffuse * ndotl * vis * 0.55;
  let cor_final = mix(vidro_interno, cor_reflexo, clamp(fresnel * 1.10, 0.0, 0.90))
                + vis * especular * 1.15;

  return vec4<f32>(cor_final, 1.0);
}
