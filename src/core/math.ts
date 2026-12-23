import type { AABB, Vec3 } from './types';

export function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function floorDiv(a: number, b: number): number {
  return Math.floor(a / b);
}

export function floorMod(a: number, b: number): number {
  return ((a % b) + b) % b;
}

export function vec3(x = 0, y = 0, z = 0): Vec3 {
  return { x, y, z };
}

export function mat4Identity(out = new Float32Array(16)): Float32Array {
  out.fill(0);
  out[0] = 1;
  out[5] = 1;
  out[10] = 1;
  out[15] = 1;
  return out;
}

export function mat4Multiply(
  a: Float32Array,
  b: Float32Array,
  out = new Float32Array(16),
): Float32Array {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let col = 0; col < 4; col++) {
    const o = col * 4;
    const b0 = b[o], b1 = b[o + 1], b2 = b[o + 2], b3 = b[o + 3];
    out[o] = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
    out[o + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
    out[o + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
    out[o + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
  }
  return out;
}

/**
 * Right-handed perspective projection mapping z in [near, far] to NDC [0, 1] (WebGPU).
 */
export function mat4PerspectiveZeroToOne(
  fovYRad: number,
  aspect: number,
  near: number,
  far: number,
  out = new Float32Array(16),
): Float32Array {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

/**
 * Right-handed perspective projection mapping z in [near, far] to NDC [-1, 1] (WebGL2).
 */
export function mat4PerspectiveNegOneToOne(
  fovYRad: number,
  aspect: number,
  near: number,
  far: number,
  out = new Float32Array(16),
): Float32Array {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

export function mat4LookAt(
  eyeX: number,
  eyeY: number,
  eyeZ: number,
  targetX: number,
  targetY: number,
  targetZ: number,
  upX = 0,
  upY = 1,
  upZ = 0,
  out = new Float32Array(16),
): Float32Array {
  let zx = eyeX - targetX;
  let zy = eyeY - targetY;
  let zz = eyeZ - targetZ;
  let len = Math.hypot(zx, zy, zz);
  if (len < 1e-6) {
    zz = 1;
    len = 1;
  }
  zx /= len;
  zy /= len;
  zz /= len;

  let xx = upY * zz - upZ * zy;
  let xy = upZ * zx - upX * zz;
  let xz = upX * zy - upY * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    xx = 1;
    xy = 0;
    xz = 0;
  } else {
    xx /= len;
    xy /= len;
    xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eyeX + xy * eyeY + xz * eyeZ);
  out[13] = -(yx * eyeX + yy * eyeY + yz * eyeZ);
  out[14] = -(zx * eyeX + zy * eyeY + zz * eyeZ);
  out[15] = 1;
  return out;
}

export function mat4FromYawPitch(
  eyeX: number,
  eyeY: number,
  eyeZ: number,
  yaw: number,
  pitch: number,
  out = new Float32Array(16),
): Float32Array {
  const cosPitch = Math.cos(pitch);
  const fx = -Math.sin(yaw) * cosPitch;
  const fy = Math.sin(pitch);
  const fz = -Math.cos(yaw) * cosPitch;
  return mat4LookAt(eyeX, eyeY, eyeZ, eyeX + fx, eyeY + fy, eyeZ + fz, 0, 1, 0, out);
}

export function cameraForward(yaw: number, pitch: number): Vec3 {
  const cosPitch = Math.cos(pitch);
  return {
    x: -Math.sin(yaw) * cosPitch,
    y: Math.sin(pitch),
    z: -Math.cos(yaw) * cosPitch,
  };
}

export function cameraRight(yaw: number): Vec3 {
  return {
    x: Math.cos(yaw),
    y: 0,
    z: -Math.sin(yaw),
  };
}

export function mat4TranslationScale(
  tx: number,
  ty: number,
  tz: number,
  sx: number,
  sy: number,
  sz: number,
  out = new Float32Array(16),
): Float32Array {
  out.fill(0);
  out[0] = sx;
  out[5] = sy;
  out[10] = sz;
  out[12] = tx;
  out[13] = ty;
  out[14] = tz;
  out[15] = 1;
  return out;
}

/**
 * 6 frustum planes (nx, ny, nz, d) for fast AABB visibility culling.
 * Supports both WebGPU [0, 1] and WebGL2 [-1, 1] clip-space depth conventions.
 */
export class Frustum {
  // 6 planes * 4 floats = 24 floats
  public readonly planes = new Float32Array(24);

  public extractFromViewProjection(vp: Float32Array, zeroToOneDepth: boolean): void {
    // Column-major matrix elements: row r, col c -> vp[c * 4 + r]
    const r0x = vp[0], r0y = vp[4], r0z = vp[8], r0w = vp[12];
    const r1x = vp[1], r1y = vp[5], r1z = vp[9], r1w = vp[13];
    const r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
    const r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];

    // Left:   row3 + row0
    this.setPlane(0, r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w);
    // Right:  row3 - row0
    this.setPlane(1, r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w);
    // Bottom: row3 + row1
    this.setPlane(2, r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w);
    // Top:    row3 - row1
    this.setPlane(3, r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w);
    // Near:   row2 (WebGPU [0,1]) or row3 + row2 (WebGL [-1,1])
    if (zeroToOneDepth) {
      this.setPlane(4, r2x, r2y, r2z, r2w);
    } else {
      this.setPlane(4, r3x + r2x, r3y + r2y, r3z + r2z, r3w + r2w);
    }
    // Far:    row3 - row2
    this.setPlane(5, r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w);
  }

  private setPlane(idx: number, nx: number, ny: number, nz: number, d: number): void {
    const invLen = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-8);
    const o = idx * 4;
    this.planes[o] = nx * invLen;
    this.planes[o + 1] = ny * invLen;
    this.planes[o + 2] = nz * invLen;
    this.planes[o + 3] = d * invLen;
  }

  public intersectsAABB(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ): boolean {
    const p = this.planes;
    for (let i = 0; i < 24; i += 4) {
      const nx = p[i];
      const ny = p[i + 1];
      const nz = p[i + 2];
      const d = p[i + 3];
      const px = nx >= 0 ? maxX : minX;
      const py = ny >= 0 ? maxY : minY;
      const pz = nz >= 0 ? maxZ : minZ;
      if (nx * px + ny * py + nz * pz + d < 0) {
        return false;
      }
    }
    return true;
  }
}

export function aabbIntersects(a: AABB, b: AABB): boolean {
  return (
    a.minX < b.maxX &&
    a.maxX > b.minX &&
    a.minY < b.maxY &&
    a.maxY > b.minY &&
    a.minZ < b.maxZ &&
    a.maxZ > b.minZ
  );
}

/**
 * Fast deterministic 2D/3D gradient value noise for procedural terrain & PBR textures.
 */
export function hash2i(x: number, y: number, seed = 1337): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function hash3i(x: number, y: number, z: number, seed = 1337): number {
  let h =
    Math.imul(x, 374761393) ^
    Math.imul(y, 668265263) ^
    Math.imul(z, 2147483647) ^
    Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function fade(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

export function valueNoise2D(x: number, y: number, seed = 1337): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = fade(xf);
  const v = fade(yf);

  const n00 = hash2i(xi, yi, seed);
  const n10 = hash2i(xi + 1, yi, seed);
  const n01 = hash2i(xi, yi + 1, seed);
  const n11 = hash2i(xi + 1, yi + 1, seed);

  const nx0 = n00 + (n10 - n00) * u;
  const nx1 = n01 + (n11 - n01) * u;
  return (nx0 + (nx1 - nx0) * v) * 2 - 1;
}

export function valueNoise3D(x: number, y: number, z: number, seed = 1337): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const u = fade(x - xi);
  const v = fade(y - yi);
  const w = fade(z - zi);

  const n000 = hash3i(xi, yi, zi, seed);
  const n100 = hash3i(xi + 1, yi, zi, seed);
  const n010 = hash3i(xi, yi + 1, zi, seed);
  const n110 = hash3i(xi + 1, yi + 1, zi, seed);
  const n001 = hash3i(xi, yi, zi + 1, seed);
  const n101 = hash3i(xi + 1, yi, zi + 1, seed);
  const n011 = hash3i(xi, yi + 1, zi + 1, seed);
  const n111 = hash3i(xi + 1, yi + 1, zi + 1, seed);

  const x00 = n000 + (n100 - n000) * u;
  const x10 = n010 + (n110 - n010) * u;
  const x01 = n001 + (n101 - n001) * u;
  const x11 = n011 + (n111 - n011) * u;

  const y0 = x00 + (x10 - x00) * v;
  const y1 = x01 + (x11 - x01) * v;
  return (y0 + (y1 - y0) * w) * 2 - 1;
}

export function fbm2D(
  x: number,
  y: number,
  octaves: number,
  seed = 1337,
  lacunarity = 2.02,
  gain = 0.5,
): number {
  let amp = 0.5;
  let freq = 1.0;
  let sum = 0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise2D(x * freq, y * freq, seed + i * 97) * amp;
    norm += amp;
    freq *= lacunarity;
    amp *= gain;
  }
  return sum / Math.max(norm, 1e-6);
}

export function fbm3D(
  x: number,
  y: number,
  z: number,
  octaves: number,
  seed = 1337,
  lacunarity = 2.0,
  gain = 0.5,
): number {
  let amp = 0.5;
  let freq = 1.0;
  let sum = 0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise3D(x * freq, y * freq, z * freq, seed + i * 131) * amp;
    norm += amp;
    freq *= lacunarity;
    amp *= gain;
  }
  return sum / Math.max(norm, 1e-6);
}
