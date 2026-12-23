/**
 * Mineforge Phase 1 — 3-Pass Quality-Gated GLSL ES 3.00 Shaders (WebGL2 Fallback)
 *
 * Visual parity with WebGPU WGSL shaders, tuned with explicit precision qualifiers
 * (`highp` for world/derivatives/camera, mobile-safe ALU paths) for iOS Safari & Android Chrome.
 */

export const VOXEL_VERT_GLSL = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in uint aWord0;
layout(location = 1) in uint aWord1;

uniform mat4 uViewProj;
uniform vec4 uChunkOrigin; // xyz = sub-chunk world origin, w = layerMode
uniform vec4 uCamForward;  // xyz = forward, w = timeSec
uniform vec4 uFlags;       // x = normalMap, y = specIBL, z = foliageSway, w = pointLightCount

out vec3 vWorldPos;
out vec2 vLocalUV;
flat out uint vFace;
flat out uint vTileId;
flat out uint vFlags;
out float vAO;
out vec2 vLight;
out vec2 vMatParams;

const float AO_CURVE[4] = float[4](0.42, 0.66, 0.85, 1.0);

void main() {
  float vx = float(aWord0 & 31u);
  float vy = float((aWord0 >> 5u) & 31u);
  float vz = float((aWord0 >> 10u) & 31u);
  uint face = (aWord0 >> 15u) & 7u;
  uint aoIdx = (aWord0 >> 18u) & 3u;
  float skyLight = float((aWord0 >> 20u) & 15u) / 15.0;
  float blockLight = float((aWord0 >> 24u) & 15u) / 15.0;
  uint flags = (aWord0 >> 28u) & 15u;

  uint tileId = aWord1 & 255u;
  float localU = float((aWord1 >> 8u) & 31u);
  float localV = float((aWord1 >> 13u) & 31u);
  float rough = float((aWord1 >> 24u) & 15u) / 15.0;
  float metal = float((aWord1 >> 28u) & 15u) / 15.0;

  vec3 worldPos = uChunkOrigin.xyz + vec3(vx, vy, vz);
  float t = uCamForward.w;

  if ((flags & 2u) != 0u && uFlags.z > 0.5) {
    float phase = worldPos.x * 0.7 + worldPos.z * 0.55 + worldPos.y * 0.3 + t * 2.1;
    worldPos.x += sin(phase) * 0.032;
    worldPos.z += cos(phase * 0.85) * 0.026;
  }

  if ((flags & 4u) != 0u) {
    float w1 = sin(worldPos.x * 0.65 + worldPos.z * 0.42 + t * 1.9) * 0.042;
    float w2 = cos(worldPos.x * 0.35 - worldPos.z * 0.78 + t * 1.4) * 0.028;
    worldPos.y += -0.11 + w1 + w2;
  }

  gl_Position = uViewProj * vec4(worldPos, 1.0);
  vWorldPos = worldPos;
  vLocalUV = vec2(localU, localV);
  vFace = face;
  vTileId = tileId;
  vFlags = flags;
  vAO = AO_CURVE[aoIdx];
  vLight = vec2(skyLight, blockLight);
  vMatParams = vec2(rough, metal);
}
`;

export const VOXEL_FRAG_GLSL = `#version 300 es
precision highp float;
precision highp int;
precision mediump sampler2D;

uniform sampler2D uAlbedoTex;
uniform sampler2D uNormalTex;
uniform sampler2D uOrmTex;

uniform vec4 uChunkOrigin;  // w = layerMode (0=opaque,1=cutout,2=translucent)
uniform vec4 uCamForward;   // w = timeSec
uniform vec4 uCameraPos;    // xyz = cameraPos, w = underwater
uniform vec4 uSunDir;       // xyz = sunDir, w = sunIntensity
uniform vec4 uSunColor;     // rgb = sunColor, w = exposure
uniform vec4 uSkyZenith;    // rgb = skyZenith, w = starIntensity
uniform vec4 uSkyHorizon;   // rgb = skyHorizon, w = fogDensity
uniform vec4 uGroundBounce; // rgb = groundBounce, w = renderDistBlocks
uniform vec4 uFogColor;     // rgb = fogColor, w = breakProgress
uniform vec4 uFlags;        // x = normalMap, y = specIBL, z = foliageSway, w = pointLightCount
uniform vec4 uSelectedBlock;// xyz = targeted block coords, w = breakProgress
uniform vec4 uPointLightPos[16];
uniform vec4 uPointLightColor[16];

in vec3 vWorldPos;
in vec2 vLocalUV;
flat in uint vFace;
flat in uint vTileId;
flat in uint vFlags;
in float vAO;
in vec2 vLight;
in vec2 vMatParams;

out vec4 fragColor;

const vec3 FACE_NORMALS[6] = vec3[6](
  vec3( 1.0,  0.0,  0.0),
  vec3(-1.0,  0.0,  0.0),
  vec3( 0.0,  1.0,  0.0),
  vec3( 0.0, -1.0,  0.0),
  vec3( 0.0,  0.0,  1.0),
  vec3( 0.0,  0.0, -1.0)
);

const vec3 FACE_TANGENTS[6] = vec3[6](
  vec3( 0.0,  0.0, -1.0),
  vec3( 0.0,  0.0,  1.0),
  vec3( 1.0,  0.0,  0.0),
  vec3( 1.0,  0.0,  0.0),
  vec3( 1.0,  0.0,  0.0),
  vec3(-1.0,  0.0,  0.0)
);

const vec3 FACE_BITANGENTS_UP[6] = vec3[6](
  vec3( 0.0,  1.0,  0.0),
  vec3( 0.0,  1.0,  0.0),
  vec3( 0.0,  0.0, -1.0),
  vec3( 0.0,  0.0,  1.0),
  vec3( 0.0,  1.0,  0.0),
  vec3( 0.0,  1.0,  0.0)
);

float distributionGGX(float NdotH, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * denom * denom, 1e-5);
}

float geometrySchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) * 0.125;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  float f = clamp(1.0 - cosTheta, 0.0, 1.0);
  float f2 = f * f;
  return F0 + (vec3(1.0) - F0) * (f2 * f2 * f);
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  // Compute mip-safe unwrapped UV derivatives BEFORE any alpha discard
  vec2 duvDx = dFdx(vLocalUV);
  vec2 duvDy = dFdy(vLocalUV);
  float footprint = max(length(duvDx), length(duvDy)) * 32.0;
  float estLod = clamp(log2(max(footprint, 1.0)), 0.0, 4.0);
  float inset = 0.5 * exp2(estLod) / 32.0;

  float tileCol = float(vTileId & 15u);
  float tileRow = float(vTileId >> 4u);
  vec2 tileUV = clamp(fract(vLocalUV), vec2(inset), vec2(1.0 - inset));
  vec2 atlasUV = (vec2(tileCol, tileRow) + tileUV) * (1.0 / 16.0);
  vec2 gradX = duvDx * (1.0 / 16.0);
  vec2 gradY = duvDy * (1.0 / 16.0);

  vec4 albedoSample = textureGrad(uAlbedoTex, atlasUV, gradX, gradY);
  vec4 normalSample = textureGrad(uNormalTex, atlasUV, gradX, gradY);
  vec4 ormSample = textureGrad(uOrmTex, atlasUV, gradX, gradY);

  if (uChunkOrigin.w > 0.5 && uChunkOrigin.w < 1.5 && albedoSample.a < 0.45) {
    discard;
  }

  vec3 geoN = FACE_NORMALS[vFace];
  vec3 T = FACE_TANGENTS[vFace];
  vec3 B = FACE_BITANGENTS_UP[vFace];

  vec3 N = geoN;
  if (uFlags.x > 0.5) {
    vec3 tn = normalSample.xyz * 2.0 - vec3(1.0);
    N = normalize(T * tn.x + B * tn.y + geoN * tn.z);
  }

  bool isWater = (vFlags & 4u) != 0u;
  bool isEmissive = (vFlags & 1u) != 0u;
  bool isSSS = (vFlags & 8u) != 0u;

  vec3 viewVec = uCameraPos.xyz - vWorldPos;
  float dist = length(viewVec);
  vec3 V = viewVec / max(dist, 1e-5);
  float t = uCamForward.w;

  if (isWater) {
    vec2 wp = vWorldPos.xz;
    float w1 = sin(wp.x * 2.4 + wp.y * 1.3 + t * 2.3);
    float w2 = cos(wp.x * 1.7 - wp.y * 2.9 + t * 1.8);
    float w3 = sin((wp.x - wp.y) * 4.1 - t * 3.1) * 0.45;
    N = normalize(vec3((w1 + w3) * 0.085, 1.0, (w2 - w3) * 0.085));
  }

  // Flip normal when viewing undersides of double-sided leaves or underwater surface
  if ((isWater || uChunkOrigin.w > 0.5) && dot(N, V) < 0.0) {
    N = -N;
  }

  // Pass 3: Geometric specular anti-aliasing (suppress grazing fireflies)
  vec3 dNdx = dFdx(N);
  vec3 dNdy = dFdy(N);
  float variance = max(dot(dNdx, dNdx), dot(dNdy, dNdy));
  float baseRough = mix(vMatParams.x, ormSample.g, 0.85);
  float roughness = clamp(sqrt(baseRough * baseRough + min(variance * 0.65, 0.25)), 0.09, 0.98);
  float metallic = max(ormSample.b, vMatParams.y * 0.5);
  float cavityAO = ormSample.r;
  float combinedAO = vAO * mix(0.65, 1.0, cavityAO);

  vec3 albedo = albedoSample.rgb;

  // Procedural mining fracture cracks on actively mined voxel (zero z-fighting)
  if (uSelectedBlock.w > 0.01) {
    vec3 voxelCoord = floor(vWorldPos - geoN * 0.02);
    vec3 diff = abs(voxelCoord - uSelectedBlock.xyz);
    if (diff.x + diff.y + diff.z < 0.5) {
      vec2 fuv = fract(vLocalUV) - vec2(0.5);
      float angle = atan(fuv.y, fuv.x);
      float radial = length(fuv);
      float crackWave = abs(sin(angle * 4.0 + sin(radial * 18.0) * 1.6));
      float crackMask = smoothstep(0.06 + uSelectedBlock.w * 0.14, 0.01, crackWave) * step(radial, 0.12 + uSelectedBlock.w * 0.62);
      albedo *= mix(1.0, 0.14, crackMask);
    }
  }
  vec3 F0 = mix(vec3(0.04), albedo, metallic);

  vec3 L = normalize(uSunDir.xyz);
  vec3 H = normalize(V + L);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.001);
  float NdotH = max(dot(N, H), 0.0);
  float HdotV = max(dot(H, V), 0.0);

  float skyFactor = pow(clamp(vLight.x, 0.0, 1.0), 1.75);
  float sunVis = smoothstep(0.18, 0.92, vLight.x);
  float faceContrast = (vFace == 2u) ? 1.0 : ((vFace == 3u) ? 0.72 : ((vFace < 2u) ? 0.94 : 0.88));

  float D = distributionGGX(NdotH, roughness);
  float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
  vec3 F = fresnelSchlick(HdotV, F0);
  vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);

  vec3 sunRadiance = uSunColor.rgb * uSunDir.w * sunVis;
  vec3 Lo = (kD * albedo / 3.14159265 + specular) * sunRadiance * NdotL;

  if (isSSS) {
    float wrapDiff = max(0.0, (dot(N, L) + 0.45) / 1.45);
    float backLight = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0);
    Lo += albedo * sunRadiance * (wrapDiff * 0.16 + backLight * 0.28) * combinedAO;
  }

  int lightCount = int(uFlags.w + 0.5);
  float flicker = 0.96 + 0.04 * sin(t * 7.3 + vWorldPos.x * 1.9) * cos(t * 5.1 + vWorldPos.z * 2.3);
  for (int i = 0; i < 16; i++) {
    if (i >= lightCount) break;
    vec3 pPos = uPointLightPos[i].xyz;
    float pRadius = uPointLightPos[i].w;
    vec3 pCol = uPointLightColor[i].rgb * uPointLightColor[i].w * flicker;
    vec3 toLight = pPos - vWorldPos;
    float d2 = dot(toLight, toLight);
    if (d2 < pRadius * pRadius) {
      float ld = sqrt(max(d2, 0.01));
      vec3 pL = toLight / ld;
      float pNdotL = max(dot(N, pL), 0.0);
      float atten = pow(clamp(1.0 - ld / pRadius, 0.0, 1.0), 2.0) / (1.0 + 0.16 * d2);
      vec3 pH = normalize(V + pL);
      vec3 pSpec = distributionGGX(max(dot(N, pH), 0.0), roughness) * fresnelSchlick(max(dot(pH, V), 0.0), F0) * 0.25;
      Lo += (kD * albedo / 3.14159265 + pSpec) * pCol * atten * (pNdotL * 0.85 + 0.15);
    }
  }

  float hemiMix = N.y * 0.5 + 0.5;
  vec3 skyAmbient = mix(uGroundBounce.rgb, mix(uSkyHorizon.rgb, uSkyZenith.rgb, 0.45), hemiMix);
  vec3 indirectSky = skyAmbient * (0.14 + 0.86 * skyFactor) * faceContrast;
  vec3 caveAmbient = vec3(0.018, 0.022, 0.032) * (1.0 - skyFactor);
  vec3 blockGlow = pow(clamp(vLight.y, 0.0, 1.0), 1.65) * vec3(1.15, 0.78, 0.42) * 0.68 * flicker;

  vec3 ambient = (indirectSky + caveAmbient + blockGlow) * albedo * (1.0 - metallic * 0.72) * combinedAO;

  float outAlpha = albedoSample.a;
  if (uFlags.y > 0.5 || isWater) {
    vec3 R = reflect(-V, N);
    float rUp = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 envSky = mix(uSkyHorizon.rgb, uSkyZenith.rgb, pow(rUp, 0.65));
    vec3 envColor = mix(uGroundBounce.rgb, envSky, smoothstep(-0.15, 0.12, R.y)) * (0.2 + 0.8 * skyFactor);
    vec3 fres = fresnelSchlick(NdotV, F0);
    float specStrength = (1.0 - roughness) * (1.0 - roughness);
    vec3 sunGlint = pow(max(dot(R, L), 0.0), mix(18.0, 220.0, 1.0 - roughness)) * uSunColor.rgb * uSunDir.w * sunVis * specStrength;
    ambient += (envColor * fres * specStrength * 1.15 + sunGlint * fres * 0.45) * combinedAO;

    if (isWater) {
      float waterFres = fresnelSchlick(NdotV, vec3(0.022)).r;
      vec3 shallowTint = vec3(0.05, 0.31, 0.42) * (0.25 + 0.75 * skyFactor);
      vec3 deepTint = vec3(0.015, 0.09, 0.18) * (0.25 + 0.75 * skyFactor);
      vec3 bodyColor = mix(shallowTint, deepTint, clamp(dist / 36.0, 0.0, 1.0));
      vec3 reflColor = envSky * (0.25 + 0.75 * skyFactor) + sunGlint * 0.65;
      Lo = mix(bodyColor, reflColor, clamp(waterFres * 1.35 + 0.12, 0.0, 0.92));
      ambient = vec3(0.0);
      outAlpha = clamp(mix(0.62, 0.94, waterFres), 0.55, 0.96);
    }
  }

  vec3 color = Lo + ambient;

  if (isEmissive || ormSample.a > 0.05) {
    float em = max(ormSample.a, isEmissive ? 0.35 : 0.0);
    color += vec3(2.4, 1.55, 0.65) * em * flicker;
  }

  if (uCameraPos.w > 0.5) {
    float uwFog = 1.0 - exp(-dist * 0.075);
    vec3 uwColor = vec3(0.03, 0.19, 0.29) * (0.35 + 0.65 * clamp(uSunDir.y + 0.35, 0.0, 1.0));
    color = mix(color, uwColor, clamp(uwFog, 0.0, 0.95));
  } else {
    float maxDist = max(uGroundBounce.w, 48.0);
    float distFog = smoothstep(maxDist * 0.52, maxDist * 1.02, dist);
    float heightAtten = exp(-max(vWorldPos.y - 62.0, 0.0) * 0.008);
    float expFog = 1.0 - exp(-dist * uSkyHorizon.w * heightAtten);
    float fogFactor = clamp(max(distFog, expFog * 0.78), 0.0, 1.0);
    vec3 sunScatter = pow(max(dot(-V, L), 0.0), 6.0) * uSunColor.rgb * 0.22 * clamp(uSunDir.y + 0.25, 0.0, 1.0);
    color = mix(color, uFogColor.rgb + sunScatter, fogFactor);
  }

  color = acesFilm(color * uSunColor.w);
  color = pow(color, vec3(1.0 / 2.2));
  fragColor = vec4(color, outAlpha);
}
`;

export const SKY_VERT_GLSL = `#version 300 es
precision highp float;

out vec2 vNdc;

void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  vNdc = pos;
  gl_Position = vec4(pos, 0.9999, 1.0);
}
`;

export const SKY_FRAG_GLSL = `#version 300 es
precision highp float;

uniform vec4 uCamRight;
uniform vec4 uCamUp;
uniform vec4 uCamForward;
uniform vec4 uCameraPos;
uniform vec4 uSunDir;
uniform vec4 uSunColor;
uniform vec4 uSkyZenith;
uniform vec4 uSkyHorizon;
uniform vec4 uGroundBounce;
uniform vec4 uFogColor;

in vec2 vNdc;
out vec4 fragColor;

float hash31(vec3 p) {
  vec3 q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 ray = normalize(
    uCamForward.xyz +
    uCamRight.xyz * (vNdc.x * uCamRight.w * uCamUp.w) +
    uCamUp.xyz * (vNdc.y * uCamUp.w)
  );

  if (uCameraPos.w > 0.5) {
    vec3 uw = mix(vec3(0.015, 0.09, 0.16), vec3(0.05, 0.28, 0.40), clamp(ray.y * 0.5 + 0.5, 0.0, 1.0));
    fragColor = vec4(pow(acesFilm(uw), vec3(1.0 / 2.2)), 1.0);
    return;
  }

  float up = clamp(ray.y, 0.0, 1.0);
  float horizonCurve = pow(1.0 - up, 3.2);
  vec3 sky = mix(uSkyZenith.rgb, uSkyHorizon.rgb, horizonCurve);

  if (ray.y < 0.0) {
    sky = mix(uFogColor.rgb, uGroundBounce.rgb * 0.7, clamp(-ray.y * 3.0, 0.0, 1.0));
  }

  vec3 L = normalize(uSunDir.xyz);
  float cosTheta = max(dot(ray, L), 0.0);
  float mieHalo = pow(cosTheta, 12.0) * 0.42 + pow(cosTheta, 180.0) * 1.4;
  float disk = smoothstep(0.9987, 0.99945, cosTheta) * 4.5;
  sky += uSunColor.rgb * (mieHalo + disk) * smoothstep(-0.08, 0.06, ray.y);

  if (ray.y > 0.03) {
    vec2 cloudUV = ray.xz / (ray.y + 0.16) * 1.15 + vec2(uCamForward.w * 0.014, uCamForward.w * 0.006);
    float c1 = sin(cloudUV.x * 2.1 + cos(cloudUV.y * 1.7)) * 0.5 + 0.5;
    float c2 = cos(cloudUV.x * 4.3 - sin(cloudUV.y * 3.9)) * 0.5 + 0.5;
    float cloudMask = smoothstep(0.58, 0.88, c1 * 0.65 + c2 * 0.35) * smoothstep(0.03, 0.22, ray.y);
    vec3 cloudCol = mix(uSkyHorizon.rgb * 0.92, uSunColor.rgb * 1.15, 0.45 + 0.35 * pow(cosTheta, 3.0));
    sky = mix(sky, cloudCol, cloudMask * 0.42);
  }

  if (uSkyZenith.w > 0.01 && ray.y > 0.02) {
    vec3 starCell = floor(ray * 220.0);
    float s = hash31(starCell);
    if (s > 0.9945) {
      float twinkle = 0.65 + 0.35 * sin(uCamForward.w * 3.2 + s * 200.0);
      float starBright = (s - 0.9945) / 0.0055 * twinkle * uSkyZenith.w * smoothstep(0.02, 0.25, ray.y);
      sky += vec3(0.82, 0.9, 1.0) * starBright * 1.6;
    }
  }

  vec3 mapped = pow(acesFilm(sky * uSunColor.w), vec3(1.0 / 2.2));
  fragColor = vec4(mapped, 1.0);
}
`;

export const LINE_VERT_GLSL = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
uniform mat4 uMvp;

void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
}
`;

export const LINE_FRAG_GLSL = `#version 300 es
precision mediump float;

uniform vec4 uColor;
out vec4 fragColor;

void main() {
  fragColor = uColor;
}
`;
