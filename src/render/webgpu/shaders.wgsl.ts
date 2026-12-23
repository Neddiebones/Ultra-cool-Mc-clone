/**
 * Mineforge Phase 1 — 3-Pass Quality-Gated WGSL Shaders (WebGPU)
 *
 * Pass 1: Packed u32 voxel unpacking, greedy-UV mip-safe atlas sampling, base Lambert lighting.
 * Pass 2: Cook-Torrance GGX PBR BRDF, tangent-space normal mapping, cavity AO, foliage/snow SSS,
 *         dynamic flickering point lights, Rayleigh+Mie atmospheric sky & Fresnel animated water.
 * Pass 3: Geometric specular anti-aliasing (firefly suppression), ACES filmic tone mapping,
 *         mip-safe edge clamping, underwater turbidity fog, and lighting stress-test calibration
 *         across Noon, Golden Hour, Midnight+Lanterns, and Storm presets.
 */

export const VOXEL_WGSL = /* wgsl */ `
struct SceneUniforms {
  viewProj : mat4x4<f32>,
  camRight : vec4<f32>,     // xyz = right, w = aspect
  camUp : vec4<f32>,        // xyz = up, w = tanHalfFov
  camForward : vec4<f32>,   // xyz = forward, w = timeSec
  cameraPos : vec4<f32>,    // xyz = cameraPos, w = underwater
  sunDir : vec4<f32>,       // xyz = sunDir, w = sunIntensity
  sunColor : vec4<f32>,     // rgb = sunColor, w = exposure
  skyZenith : vec4<f32>,    // rgb = skyZenith, w = starIntensity
  skyHorizon : vec4<f32>,   // rgb = skyHorizon, w = fogDensity
  groundBounce : vec4<f32>, // rgb = groundBounce, w = renderDistBlocks
  fogColor : vec4<f32>,     // rgb = fogColor, w = breakProgress
  flags : vec4<f32>,        // x = normalMap, y = specIBL, z = foliageSway, w = pointLightCount
  selectedBlock : vec4<f32>,// xyz = targeted block coords, w = breakProgress (0..1)
  pointLightPos : array<vec4<f32>, 16>,
  pointLightColor : array<vec4<f32>, 16>,
};

struct ChunkUniforms {
  origin : vec4<f32>, // xyz = world origin of sub-chunk, w = layerMode (0=opaque,1=cutout,2=translucent)
};

@group(0) @binding(0) var<uniform> scene : SceneUniforms;
@group(0) @binding(1) var atlasSampler : sampler;
@group(0) @binding(2) var albedoTex : texture_2d<f32>;
@group(0) @binding(3) var normalTex : texture_2d<f32>;
@group(0) @binding(4) var ormTex : texture_2d<f32>;

@group(1) @binding(0) var<uniform> chunk : ChunkUniforms;

struct VertexIn {
  @location(0) word0 : u32,
  @location(1) word1 : u32,
};

struct VertexOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) localUV : vec2<f32>,
  @location(2) @interpolate(flat) face : u32,
  @location(3) @interpolate(flat) tileId : u32,
  @location(4) @interpolate(flat) flags : u32,
  @location(5) ao : f32,
  @location(6) light : vec2<f32>,     // x = skyLight, y = blockLight
  @location(7) matParams : vec2<f32>, // x = baseRoughness, y = baseMetallic
};

const FACE_NORMALS = array<vec3<f32>, 6>(
  vec3<f32>( 1.0,  0.0,  0.0),
  vec3<f32>(-1.0,  0.0,  0.0),
  vec3<f32>( 0.0,  1.0,  0.0),
  vec3<f32>( 0.0, -1.0,  0.0),
  vec3<f32>( 0.0,  0.0,  1.0),
  vec3<f32>( 0.0,  0.0, -1.0)
);

const FACE_TANGENTS = array<vec3<f32>, 6>(
  vec3<f32>( 0.0,  0.0, -1.0),
  vec3<f32>( 0.0,  0.0,  1.0),
  vec3<f32>( 1.0,  0.0,  0.0),
  vec3<f32>( 1.0,  0.0,  0.0),
  vec3<f32>( 1.0,  0.0,  0.0),
  vec3<f32>(-1.0,  0.0,  0.0)
);

const FACE_BITANGENTS_UP = array<vec3<f32>, 6>(
  vec3<f32>( 0.0,  1.0,  0.0),
  vec3<f32>( 0.0,  1.0,  0.0),
  vec3<f32>( 0.0,  0.0, -1.0),
  vec3<f32>( 0.0,  0.0,  1.0),
  vec3<f32>( 0.0,  1.0,  0.0),
  vec3<f32>( 0.0,  1.0,  0.0)
);

const AO_CURVE = array<f32, 4>(0.42, 0.66, 0.85, 1.0);

@vertex
fn vs_main(v : VertexIn) -> VertexOut {
  let vx = f32(v.word0 & 31u);
  let vy = f32((v.word0 >> 5u) & 31u);
  let vz = f32((v.word0 >> 10u) & 31u);
  let face = (v.word0 >> 15u) & 7u;
  let aoIdx = (v.word0 >> 18u) & 3u;
  let skyLight = f32((v.word0 >> 20u) & 15u) / 15.0;
  let blockLight = f32((v.word0 >> 24u) & 15u) / 15.0;
  let vFlags = (v.word0 >> 28u) & 15u;

  let tileId = v.word1 & 255u;
  let localU = f32((v.word1 >> 8u) & 31u);
  let localV = f32((v.word1 >> 13u) & 31u);
  let rough = f32((v.word1 >> 24u) & 15u) / 15.0;
  let metal = f32((v.word1 >> 28u) & 15u) / 15.0;

  var worldPos = chunk.origin.xyz + vec3<f32>(vx, vy, vz);
  let t = scene.camForward.w;

  // Subtle organic wind sway on foliage leaves (quality-gated)
  if ((vFlags & 2u) != 0u && scene.flags.z > 0.5) {
    let phase = worldPos.x * 0.7 + worldPos.z * 0.55 + worldPos.y * 0.3 + t * 2.1;
    worldPos.x += sin(phase) * 0.032;
    worldPos.z += cos(phase * 0.85) * 0.026;
  }

  // Animated water surface level + gentle multi-frequency wave displacement
  if ((vFlags & 4u) != 0u) {
    let w1 = sin(worldPos.x * 0.65 + worldPos.z * 0.42 + t * 1.9) * 0.042;
    let w2 = cos(worldPos.x * 0.35 - worldPos.z * 0.78 + t * 1.4) * 0.028;
    worldPos.y += -0.11 + w1 + w2;
  }

  var out : VertexOut;
  out.clipPos = scene.viewProj * vec4<f32>(worldPos, 1.0);
  out.worldPos = worldPos;
  out.localUV = vec2<f32>(localU, localV);
  out.face = face;
  out.tileId = tileId;
  out.flags = vFlags;
  out.ao = AO_CURVE[aoIdx];
  out.light = vec2<f32>(skyLight, blockLight);
  out.matParams = vec2<f32>(rough, metal);
  return out;
}

fn distributionGGX(NdotH : f32, roughness : f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * denom * denom, 1e-5);
}

fn geometrySchlickGGX(NdotV : f32, roughness : f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) * 0.125;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

fn fresnelSchlick(cosTheta : f32, F0 : vec3<f32>) -> vec3<f32> {
  let f = clamp(1.0 - cosTheta, 0.0, 1.0);
  let f2 = f * f;
  return F0 + (vec3<f32>(1.0) - F0) * (f2 * f2 * f);
}

fn acesFilm(x : vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in : VertexOut) -> @location(0) vec4<f32> {
  // Compute derivatives in uniform control flow BEFORE any alpha discard!
  let duvDx = dpdx(in.localUV);
  let duvDy = dpdy(in.localUV);
  let footprint = max(length(duvDx), length(duvDy)) * 32.0;
  let estLod = clamp(log2(max(footprint, 1.0)), 0.0, 4.0);
  let inset = 0.5 * exp2(estLod) / 32.0;

  let tileCol = f32(in.tileId & 15u);
  let tileRow = f32(in.tileId >> 4u);
  let tileUV = clamp(fract(in.localUV), vec2<f32>(inset), vec2<f32>(1.0 - inset));
  let atlasUV = (vec2<f32>(tileCol, tileRow) + tileUV) * (1.0 / 16.0);
  let gradX = duvDx * (1.0 / 16.0);
  let gradY = duvDy * (1.0 / 16.0);

  let albedoSample = textureSampleGrad(albedoTex, atlasSampler, atlasUV, gradX, gradY);
  let normalSample = textureSampleGrad(normalTex, atlasSampler, atlasUV, gradX, gradY);
  let ormSample = textureSampleGrad(ormTex, atlasSampler, atlasUV, gradX, gradY);

  // Alpha cutout for foliage leaves
  if (chunk.origin.w > 0.5 && chunk.origin.w < 1.5 && albedoSample.a < 0.45) {
    discard;
  }

  let geoN = FACE_NORMALS[in.face];
  let T = FACE_TANGENTS[in.face];
  let B = FACE_BITANGENTS_UP[in.face];

  var N = geoN;
  if (scene.flags.x > 0.5) {
    let tn = normalSample.xyz * 2.0 - vec3<f32>(1.0);
    N = normalize(T * tn.x + B * tn.y + geoN * tn.z);
  }

  let isWater = (in.flags & 4u) != 0u;
  let isEmissive = (in.flags & 1u) != 0u;
  let isSSS = (in.flags & 8u) != 0u;

  let viewVec = scene.cameraPos.xyz - in.worldPos;
  let dist = length(viewVec);
  let V = viewVec / max(dist, 1e-5);
  let t = scene.camForward.w;

  // Dynamic dual-scroll capillary normal waves on water surfaces
  if (isWater) {
    let wp = in.worldPos.xz;
    let w1 = sin(wp.x * 2.4 + wp.y * 1.3 + t * 2.3);
    let w2 = cos(wp.x * 1.7 - wp.y * 2.9 + t * 1.8);
    let w3 = sin((wp.x - wp.y) * 4.1 - t * 3.1) * 0.45;
    N = normalize(vec3<f32>((w1 + w3) * 0.085, 1.0, (w2 - w3) * 0.085));
  }

  // Flip normal when viewing undersides of double-sided leaves or underwater surface
  if ((isWater || chunk.origin.w > 0.5) && dot(N, V) < 0.0) {
    N = -N;
  }

  // Pass 3: Geometric specular anti-aliasing (eliminates shimmering fireflies at grazing angles)
  let dNdx = dpdx(N);
  let dNdy = dpdy(N);
  let variance = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
  let baseRough = mix(in.matParams.x, ormSample.g, 0.85);
  let roughness = clamp(sqrt(baseRough * baseRough + min(variance * 0.65, 0.25)), 0.09, 0.98);
  let metallic = max(ormSample.b, in.matParams.y * 0.5);
  let cavityAO = ormSample.r;
  let combinedAO = in.ao * mix(0.65, 1.0, cavityAO);

  // Albedo is decoded to linear by rgba8unorm-srgb texture format
  var albedo = albedoSample.rgb;

  // Procedural mining fracture cracks on actively mined voxel (zero z-fighting)
  if (scene.selectedBlock.w > 0.01) {
    let voxelCoord = floor(in.worldPos - geoN * 0.02);
    let diff = abs(voxelCoord - scene.selectedBlock.xyz);
    if (diff.x + diff.y + diff.z < 0.5) {
      let fuv = fract(in.localUV) - vec2<f32>(0.5);
      let angle = atan2(fuv.y, fuv.x);
      let radial = length(fuv);
      let crackWave = abs(sin(angle * 4.0 + sin(radial * 18.0) * 1.6));
      let crackMask = smoothstep(0.06 + scene.selectedBlock.w * 0.14, 0.01, crackWave) * step(radial, 0.12 + scene.selectedBlock.w * 0.62);
      albedo *= mix(1.0, 0.14, crackMask);
    }
  }
  let F0 = mix(vec3<f32>(0.04), albedo, metallic);

  let L = normalize(scene.sunDir.xyz);
  let H = normalize(V + L);
  let NdotL = max(dot(N, L), 0.0);
  let NdotV = max(dot(N, V), 0.001);
  let NdotH = max(dot(N, H), 0.0);
  let HdotV = max(dot(H, V), 0.0);

  // Smooth voxel sky-light attenuation (caves darken naturally, sunlit faces stay crisp)
  let skyFactor = pow(clamp(in.light.x, 0.0, 1.0), 1.75);
  let sunVis = smoothstep(0.18, 0.92, in.light.x);
  // Subtle directional face-contrast weight preserves crisp voxel readability in shadow
  let faceContrast = select(select(0.88, 0.94, in.face < 2u), select(1.0, 0.72, in.face == 3u), in.face == 2u || in.face == 3u);

  // Cook-Torrance Direct Sun/Moon BRDF
  let D = distributionGGX(NdotH, roughness);
  let G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
  let F = fresnelSchlick(HdotV, F0);
  let specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);

  let sunRadiance = scene.sunColor.rgb * scene.sunDir.w * sunVis;
  var Lo = (kD * albedo / 3.14159265 + specular) * sunRadiance * NdotL;

  // Subsurface scattering wrap + backlit translucency on foliage & snow
  if (isSSS) {
    let wrapDiff = max(0.0, (dot(N, L) + 0.45) / 1.45);
    let backLight = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0);
    Lo += albedo * sunRadiance * (wrapDiff * 0.16 + backLight * 0.28) * combinedAO;
  }

  // Dynamic Point Lights (Glow Lanterns with subtle organic flicker)
  let lightCount = i32(scene.flags.w + 0.5);
  let flicker = 0.96 + 0.04 * sin(t * 7.3 + in.worldPos.x * 1.9) * cos(t * 5.1 + in.worldPos.z * 2.3);
  for (var i = 0; i < 16; i = i + 1) {
    if (i >= lightCount) {
      break;
    }
    let pPos = scene.pointLightPos[i].xyz;
    let pRadius = scene.pointLightPos[i].w;
    let pCol = scene.pointLightColor[i].rgb * scene.pointLightColor[i].w * flicker;
    let toLight = pPos - in.worldPos;
    let d2 = dot(toLight, toLight);
    if (d2 < pRadius * pRadius) {
      let ld = sqrt(max(d2, 0.01));
      let pL = toLight / ld;
      let pNdotL = max(dot(N, pL), 0.0);
      let atten = pow(clamp(1.0 - ld / pRadius, 0.0, 1.0), 2.0) / (1.0 + 0.16 * d2);
      let pH = normalize(V + pL);
      let pSpec = distributionGGX(max(dot(N, pH), 0.0), roughness) * fresnelSchlick(max(dot(pH, V), 0.0), F0) * 0.25;
      Lo += (kD * albedo / 3.14159265 + pSpec) * pCol * atten * (pNdotL * 0.85 + 0.15);
    }
  }

  // Hemisphere Sky + Ground-Bounce Indirect IBL + Voxel BlockLight Warm Fill
  let hemiMix = N.y * 0.5 + 0.5;
  let skyAmbient = mix(scene.groundBounce.rgb, mix(scene.skyHorizon.rgb, scene.skyZenith.rgb, 0.45), hemiMix);
  let indirectSky = skyAmbient * (0.14 + 0.86 * skyFactor) * faceContrast;
  let caveAmbient = vec3<f32>(0.018, 0.022, 0.032) * (1.0 - skyFactor);
  let blockGlow = pow(clamp(in.light.y, 0.0, 1.0), 1.65) * vec3<f32>(1.15, 0.78, 0.42) * 0.68 * flicker;

  var ambient = (indirectSky + caveAmbient + blockGlow) * albedo * (1.0 - metallic * 0.72) * combinedAO;

  // Specular Sky Reflection IBL (especially striking on Copper, Gold Ore, Water & Glass!)
  var outAlpha = albedoSample.a;
  if (scene.flags.y > 0.5 || isWater) {
    let R = reflect(-V, N);
    let rUp = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    let envSky = mix(scene.skyHorizon.rgb, scene.skyZenith.rgb, pow(rUp, 0.65));
    let envColor = mix(scene.groundBounce.rgb, envSky, smoothstep(-0.15, 0.12, R.y)) * (0.2 + 0.8 * skyFactor);
    let fres = fresnelSchlick(NdotV, F0);
    let specStrength = (1.0 - roughness) * (1.0 - roughness);
    let sunGlint = pow(max(dot(R, L), 0.0), mix(18.0, 220.0, 1.0 - roughness)) * scene.sunColor.rgb * scene.sunDir.w * sunVis * specStrength;
    ambient += (envColor * fres * specStrength * 1.15 + sunGlint * fres * 0.45) * combinedAO;

    if (isWater) {
      let waterFres = fresnelSchlick(NdotV, vec3<f32>(0.022)).r;
      let shallowTint = vec3<f32>(0.05, 0.31, 0.42) * (0.25 + 0.75 * skyFactor);
      let deepTint = vec3<f32>(0.015, 0.09, 0.18) * (0.25 + 0.75 * skyFactor);
      let bodyColor = mix(shallowTint, deepTint, clamp(dist / 36.0, 0.0, 1.0));
      let reflColor = envSky * (0.25 + 0.75 * skyFactor) + sunGlint * 0.65;
      Lo = mix(bodyColor, reflColor, clamp(waterFres * 1.35 + 0.12, 0.0, 0.92));
      ambient = vec3<f32>(0.0);
      outAlpha = clamp(mix(0.62, 0.94, waterFres), 0.55, 0.96);
    }
  }

  var color = Lo + ambient;

  // Emissive Glow Lantern filament core
  if (isEmissive || ormSample.a > 0.05) {
    let em = max(ormSample.a, select(0.0, 0.35, isEmissive));
    color += vec3<f32>(2.4, 1.55, 0.65) * em * flicker;
  }

  // Atmospheric Aerial Perspective Fog + Underwater Optical Turbidity
  if (scene.cameraPos.w > 0.5) {
    let uwFog = 1.0 - exp(-dist * 0.075);
    let uwColor = vec3<f32>(0.03, 0.19, 0.29) * (0.35 + 0.65 * clamp(scene.sunDir.y + 0.35, 0.0, 1.0));
    color = mix(color, uwColor, clamp(uwFog, 0.0, 0.95));
  } else {
    let maxDist = max(scene.groundBounce.w, 48.0);
    let distFog = smoothstep(maxDist * 0.52, maxDist * 1.02, dist);
    let heightAtten = exp(-max(in.worldPos.y - 62.0, 0.0) * 0.008);
    let expFog = 1.0 - exp(-dist * scene.skyHorizon.w * heightAtten);
    let fogFactor = clamp(max(distFog, expFog * 0.78), 0.0, 1.0);
    let sunScatter = pow(max(dot(-V, L), 0.0), 6.0) * scene.sunColor.rgb * 0.22 * clamp(scene.sunDir.y + 0.25, 0.0, 1.0);
    color = mix(color, scene.fogColor.rgb + sunScatter, fogFactor);
  }

  // Pass 3: Exposure + ACES Filmic Tone Mapping + Gamma Encoding
  color = acesFilm(color * scene.sunColor.w);
  color = pow(color, vec3<f32>(1.0 / 2.2));

  return vec4<f32>(color, outAlpha);
}
`;

export const SKY_WGSL = /* wgsl */ `
struct SceneUniforms {
  viewProj : mat4x4<f32>,
  camRight : vec4<f32>,
  camUp : vec4<f32>,
  camForward : vec4<f32>,
  cameraPos : vec4<f32>,
  sunDir : vec4<f32>,
  sunColor : vec4<f32>,
  skyZenith : vec4<f32>,
  skyHorizon : vec4<f32>,
  groundBounce : vec4<f32>,
  fogColor : vec4<f32>,
  flags : vec4<f32>,
  selectedBlock : vec4<f32>,
  pointLightPos : array<vec4<f32>, 16>,
  pointLightColor : array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> scene : SceneUniforms;

struct SkyOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) ndc : vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx : u32) -> SkyOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[idx];
  var out : SkyOut;
  out.pos = vec4<f32>(p, 0.9999, 1.0);
  out.ndc = p;
  return out;
}

fn hash31(p : vec3<f32>) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn acesFilm(x : vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_sky(in : SkyOut) -> @location(0) vec4<f32> {
  let ray = normalize(
    scene.camForward.xyz +
    scene.camRight.xyz * (in.ndc.x * scene.camRight.w * scene.camUp.w) +
    scene.camUp.xyz * (in.ndc.y * scene.camUp.w)
  );

  if (scene.cameraPos.w > 0.5) {
    let uw = mix(vec3<f32>(0.015, 0.09, 0.16), vec3<f32>(0.05, 0.28, 0.40), clamp(ray.y * 0.5 + 0.5, 0.0, 1.0));
    return vec4<f32>(pow(acesFilm(uw), vec3<f32>(1.0 / 2.2)), 1.0);
  }

  let up = clamp(ray.y, 0.0, 1.0);
  let horizonCurve = pow(1.0 - up, 3.2);
  var sky = mix(scene.skyZenith.rgb, scene.skyHorizon.rgb, horizonCurve);

  // Below horizon softly blends into ground fog
  if (ray.y < 0.0) {
    sky = mix(scene.fogColor.rgb, scene.groundBounce.rgb * 0.7, clamp(-ray.y * 3.0, 0.0, 1.0));
  }

  // Rayleigh + Mie sun glow & crisp solar/lunar disk
  let L = normalize(scene.sunDir.xyz);
  let cosTheta = max(dot(ray, L), 0.0);
  let mieHalo = pow(cosTheta, 12.0) * 0.42 + pow(cosTheta, 180.0) * 1.4;
  let disk = smoothstep(0.9987, 0.99945, cosTheta) * 4.5;
  sky += scene.sunColor.rgb * (mieHalo + disk) * smoothstep(-0.08, 0.06, ray.y);

  // Subtle high-altitude procedural wispy clouds
  if (ray.y > 0.03) {
    let cloudUV = ray.xz / (ray.y + 0.16) * 1.15 + vec2<f32>(scene.camForward.w * 0.014, scene.camForward.w * 0.006);
    let c1 = sin(cloudUV.x * 2.1 + cos(cloudUV.y * 1.7)) * 0.5 + 0.5;
    let c2 = cos(cloudUV.x * 4.3 - sin(cloudUV.y * 3.9)) * 0.5 + 0.5;
    let cloudMask = smoothstep(0.58, 0.88, c1 * 0.65 + c2 * 0.35) * smoothstep(0.03, 0.22, ray.y);
    let cloudCol = mix(scene.skyHorizon.rgb * 0.92, scene.sunColor.rgb * 1.15, 0.45 + 0.35 * pow(cosTheta, 3.0));
    sky = mix(sky, cloudCol, cloudMask * 0.42);
  }

  // Crisp twinkling starfield at night/dusk
  if (scene.skyZenith.w > 0.01 && ray.y > 0.02) {
    let starCell = floor(ray * 220.0);
    let s = hash31(starCell);
    if (s > 0.9945) {
      let twinkle = 0.65 + 0.35 * sin(scene.camForward.w * 3.2 + s * 200.0);
      let starBright = (s - 0.9945) / 0.0055 * twinkle * scene.skyZenith.w * smoothstep(0.02, 0.25, ray.y);
      sky += vec3<f32>(0.82, 0.9, 1.0) * starBright * 1.6;
    }
  }

  let mapped = pow(acesFilm(sky * scene.sunColor.w), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(mapped, 1.0);
}
`;

export const LINE_WGSL = /* wgsl */ `
struct LineUniforms {
  mvp : mat4x4<f32>,
  color : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uLine : LineUniforms;

@vertex
fn vs_line(@location(0) pos : vec3<f32>) -> @builtin(position) vec4<f32> {
  return uLine.mvp * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_line() -> @location(0) vec4<f32> {
  return uLine.color;
}
`;
