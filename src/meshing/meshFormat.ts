/**
 * Packed 8-byte (2 x uint32) voxel vertex encoding shared across CPU greedy mesher,
 * WebGPU WGSL shaders, and WebGL2 GLSL ES 3.00 shaders.
 *
 * word0:
 *   bits  0..4  : vx         (0..16)
 *   bits  5..9  : vy         (0..16)
 *   bits 10..14 : vz         (0..16)
 *   bits 15..17 : face       (0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z)
 *   bits 18..19 : ao         (0..3, where 3 = unoccluded, 0 = dark corner)
 *   bits 20..23 : skyLight   (0..15)
 *   bits 24..27 : blockLight (0..15)
 *   bits 28..31 : flags      (bit0=emissive, bit1=windSway, bit2=waterSurface, bit3=sss)
 *
 * word1:
 *   bits  0..7  : tileId     (0..255 atlas tile index)
 *   bits  8..12 : localU     (0..16 greedy quad tiled U)
 *   bits 13..17 : localV     (0..16 greedy quad tiled V)
 *   bits 18..23 : blockId    (0..63)
 *   bits 24..27 : roughness4 (0..15)
 *   bits 28..31 : metallic4  (0..15)
 */

export const VERTEX_WORDS = 2;
export const VERTEX_STRIDE_BYTES = VERTEX_WORDS * 4; // 8 bytes

export const FLAG_EMISSIVE = 1 << 0;
export const FLAG_WIND_SWAY = 1 << 1;
export const FLAG_WATER_SURFACE = 1 << 2;
export const FLAG_SSS = 1 << 3;

export function packVertexWord0(
  vx: number,
  vy: number,
  vz: number,
  face: number,
  ao: number,
  skyLight: number,
  blockLight: number,
  flags: number,
): number {
  return (
    ((vx & 31) |
      ((vy & 31) << 5) |
      ((vz & 31) << 10) |
      ((face & 7) << 15) |
      ((ao & 3) << 18) |
      ((skyLight & 15) << 20) |
      ((blockLight & 15) << 24) |
      ((flags & 15) << 28)) >>>
    0
  );
}

export function packVertexWord1(
  tileId: number,
  localU: number,
  localV: number,
  blockId: number,
  roughness4: number,
  metallic4: number,
): number {
  return (
    ((tileId & 255) |
      ((localU & 31) << 8) |
      ((localV & 31) << 13) |
      ((blockId & 63) << 18) |
      ((roughness4 & 15) << 24) |
      ((metallic4 & 15) << 28)) >>>
    0
  );
}

export function unpackVertexWord0(w0: number): {
  vx: number;
  vy: number;
  vz: number;
  face: number;
  ao: number;
  skyLight: number;
  blockLight: number;
  flags: number;
} {
  return {
    vx: w0 & 31,
    vy: (w0 >>> 5) & 31,
    vz: (w0 >>> 10) & 31,
    face: (w0 >>> 15) & 7,
    ao: (w0 >>> 18) & 3,
    skyLight: (w0 >>> 20) & 15,
    blockLight: (w0 >>> 24) & 15,
    flags: (w0 >>> 28) & 15,
  };
}

export function unpackVertexWord1(w1: number): {
  tileId: number;
  localU: number;
  localV: number;
  blockId: number;
  roughness4: number;
  metallic4: number;
} {
  return {
    tileId: w1 & 255,
    localU: (w1 >>> 8) & 31,
    localV: (w1 >>> 13) & 31,
    blockId: (w1 >>> 18) & 63,
    roughness4: (w1 >>> 24) & 15,
    metallic4: (w1 >>> 28) & 15,
  };
}
