struct Global {
  projection: mat4x4<f32>,
  light_ambient: vec3<f32>,
  light_diffuse: vec3<f32>,
  light_specular: vec3<f32>,
  light_position: vec4<f32>,
  camera_position: vec4<f32>,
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

@group(3) @binding(0) var environment_texture: texture_cube<f32>;
@group(3) @binding(1) var environment_sampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) pos_mundo: vec3<f32>,
  @location(1) normal: vec3<f32>,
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
  out.position = global.projection * p;
  return out;
}

@fragment
fn fs_main(
  in: VertexOutput,
  @builtin(front_facing) eh_frente: bool,
) -> @location(0) vec4<f32> {
  // inverte a normal quando estamos desenhando a parte de tras do cilindro
  let n_base = normalize(in.normal);
  let n = select(-n_base, n_base, eh_frente);

  let v = normalize(global.camera_position.xyz - in.pos_mundo);
  let l = normalize(global.light_position.xyz - in.pos_mundo);
  let ndotv = max(dot(n, v), 0.0);

  // reflexo do ambiente (inverte Z por causa do sistema do cubemap na WebGPU)
  let dir_refl = reflect(-v, n) * vec3<f32>(1.0, 1.0, -1.0);
  let cor_env = textureSample(environment_texture, environment_sampler, dir_refl).rgb;

  // fresnel deixa o centro transparente e destaca as bordas do vidro
  let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 4.0);

  let r_luz = normalize(reflect(-l, n));
  let especular = material.specular_color * global.light_specular *
                  pow(max(0.0, dot(r_luz, v)), material.shininess);

  let cor = mix(material.base_color, cor_env, clamp(fresnel * 1.05, 0.0, 0.96)) + especular * 1.10;

  // deixa a parede de tras mais sutil e aumenta o alpha onde tem brilho especular
  let boost_especular = max(especular.r, max(especular.g, especular.b)) * 0.75;
  let fator_lado = select(0.42, 1.0, eh_frente);
  let alpha = clamp((material.opacity + 0.62 * fresnel + boost_especular) * fator_lado, 0.02, 0.76);

  return vec4<f32>(cor, alpha);
}
