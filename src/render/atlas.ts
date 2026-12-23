import { clamp, hash2i, lerp, smoothstep } from '../core/math';
import { ATLAS_SIZE, ATLAS_TILE_SIZE, ATLAS_TILES_PER_ROW } from '../core/types';
import { BlockId, TileId, getBlockDef } from '../world/blocks';

export const ATLAS_MIP_LEVELS = 5; // 32 -> 16 -> 8 -> 4 -> 2 (never bleeds across tile borders)

export interface PBRAtlasMip {
  level: number;
  size: number;
  albedo: Uint8Array;
  normalHeight: Uint8Array;
  ormEmissive: Uint8Array;
}

export interface ProceduralPBRAtlas {
  size: number;
  tileSize: number;
  tilesPerRow: number;
  mips: PBRAtlasMip[];
}

interface TileBuffers {
  r: Float32Array;
  g: Float32Array;
  b: Float32Array;
  a: Float32Array;
  height: Float32Array;
  roughness: Float32Array;
  metallic: Float32Array;
  emissive: Float32Array;
  normalStrength: number;
}

const N = ATLAS_TILE_SIZE;
const PIXELS = N * N;

function wrap(v: number, period: number): number {
  return ((v % period) + period) % period;
}

/**
 * Tileable periodic 2D value noise (exact seamless wrap across period).
 */
function periodicNoise(x: number, y: number, period: number, seed: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);

  const x0 = wrap(xi, period);
  const x1 = wrap(xi + 1, period);
  const y0 = wrap(yi, period);
  const y1 = wrap(yi + 1, period);

  const n00 = hash2i(x0, y0, seed);
  const n10 = hash2i(x1, y0, seed);
  const n01 = hash2i(x0, y1, seed);
  const n11 = hash2i(x1, y1, seed);

  return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v);
}

function periodicFbm(x: number, y: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let p = basePeriod;
  let fx = x;
  let fy = y;
  for (let i = 0; i < octaves; i++) {
    sum += periodicNoise(fx, fy, p, seed + i * 193) * amp;
    norm += amp;
    fx *= 2;
    fy *= 2;
    p *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

/**
 * Periodic Voronoi cellular distance (F1 and F2-F1 edge distance) for cobblestone, bark, bedrock.
 */
function periodicVoronoi(x: number, y: number, cells: number, seed: number): { f1: number; edge: number; cellId: number } {
  const gx = (x / N) * cells;
  const gy = (y / N) * cells;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);

  let f1 = 999;
  let f2 = 999;
  let cellId = 0;

  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = wrap(ix + dx, cells);
      const cy = wrap(iy + dy, cells);
      const rx = hash2i(cx, cy, seed);
      const ry = hash2i(cx, cy, seed + 517);
      const px = ix + dx + 0.15 + rx * 0.7;
      const py = iy + dy + 0.15 + ry * 0.7;
      const d = Math.hypot(px - gx, py - gy);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        cellId = hash2i(cx, cy, seed + 911);
      } else if (d < f2) {
        f2 = d;
      }
    }
  }

  return { f1, edge: f2 - f1, cellId };
}

function createTileBuffers(normalStrength = 1.6): TileBuffers {
  const buf: TileBuffers = {
    r: new Float32Array(PIXELS),
    g: new Float32Array(PIXELS),
    b: new Float32Array(PIXELS),
    a: new Float32Array(PIXELS),
    height: new Float32Array(PIXELS),
    roughness: new Float32Array(PIXELS),
    metallic: new Float32Array(PIXELS),
    emissive: new Float32Array(PIXELS),
    normalStrength,
  };
  buf.a.fill(1);
  buf.height.fill(0.5);
  buf.roughness.fill(0.82);
  return buf;
}

/**
 * Pass 1 -> Pass 2 -> Pass 3 procedural PBR tile synthesizer.
 * Every tile encodes:
 * - Calibrated PBR Albedo (no neon clipping or crushed blacks — Pass 3 calibrated)
 * - Micro-heightfield -> Sobel Normal Map + Cavity AO (Pass 2)
 * - Physically varying micro-roughness, metallic flecks/patina & emissive mask (Pass 2 & 3)
 */
function generateTile(tileId: TileId): TileBuffers {
  const t = createTileBuffers();

  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const idx = y * N + x;
      const u = x / N;
      const v = y / N;

      const nFine = periodicFbm(x * 0.5, y * 0.5, 16, 3, 100 + tileId * 37);
      const nMed = periodicFbm(x * 0.25, y * 0.25, 8, 3, 400 + tileId * 53);
      const nCoarse = periodicFbm(x * 0.125, y * 0.125, 4, 2, 900 + tileId * 71);
      const grain = hash2i(x, y, 2000 + tileId * 97);

      switch (tileId) {
        case TileId.Stone: {
          const strata = periodicFbm(x * 0.18, y * 0.42, 6, 3, 101);
          const crack = periodicVoronoi(x, y, 4, 111).edge;
          const fissure = smoothstep(0.08, 0.0, crack) * 0.24;
          const h = clamp(0.45 + strata * 0.34 + nFine * 0.22 - fissure, 0, 1);
          // Harmonized neutral cool-warm limestone-granite (Pass 3 calibrated)
          const base = 0.43 + (h - 0.5) * 0.19 + (nCoarse - 0.5) * 0.06;
          t.r[idx] = base * 0.99;
          t.g[idx] = base * 1.0;
          t.b[idx] = base * 1.03;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.76 + (1 - h) * 0.16 + grain * 0.05, 0.55, 0.95);
          t.normalStrength = 1.8;
          break;
        }

        case TileId.GrassTop: {
          // Pass 2/3: Organic chlorophyll blades with cool/warm dry-tip color variance
          const tuft = periodicFbm(x * 0.5, y * 0.5, 16, 3, 211);
          const blade = periodicNoise(x * 1.0, y * 0.5, 32, 223);
          const clump = periodicFbm(x * 0.125, y * 0.125, 4, 2, 239);
          const h = clamp(0.32 + tuft * 0.42 + blade * 0.28, 0, 1);
          const warm = smoothstep(0.35, 0.78, clump);
          t.r[idx] = lerp(0.24, 0.36, warm) + (h - 0.5) * 0.12;
          t.g[idx] = lerp(0.47, 0.55, warm) + (h - 0.5) * 0.16;
          t.b[idx] = lerp(0.17, 0.19, warm) + (h - 0.5) * 0.07;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.72 + (1 - h) * 0.18, 0.62, 0.92);
          t.normalStrength = 1.65;
          break;
        }

        case TileId.GrassSide: {
          // Top overhanging grass blades draping irregularly over textured loam soil
          const overhang = 5 + Math.floor(periodicFbm(x * 0.5, 0, 16, 2, 317) * 7.5);
          const bladeTip = overhang + Math.floor(hash2i(x, 7, 331) * 3);
          const inGrass = y < overhang || (y < bladeTip && hash2i(x, y, 347) > 0.32);

          if (inGrass) {
            const h = clamp(0.58 + nFine * 0.28 + (1 - y / Math.max(bladeTip, 1)) * 0.14, 0, 1);
            t.r[idx] = 0.28 + (h - 0.5) * 0.12;
            t.g[idx] = 0.51 + (h - 0.5) * 0.15;
            t.b[idx] = 0.18 + (h - 0.5) * 0.06;
            t.height[idx] = h;
            t.roughness[idx] = 0.78;
          } else {
            // Root contact shadow immediately beneath the overhanging grass fringe (Pass 2)
            const underShadow = smoothstep(0, 3.5, y - overhang);
            const pebble = smoothstep(0.84, 0.95, grain) * 0.18;
            const h = clamp(0.32 + nMed * 0.3 + nFine * 0.18 + pebble, 0, 1);
            const shade = lerp(0.68, 1.0, underShadow);
            t.r[idx] = (0.42 + (h - 0.5) * 0.15 + pebble * 0.2) * shade;
            t.g[idx] = (0.29 + (h - 0.5) * 0.11 + pebble * 0.18) * shade;
            t.b[idx] = (0.19 + (h - 0.5) * 0.08 + pebble * 0.16) * shade;
            t.height[idx] = h * lerp(0.75, 1.0, underShadow);
            t.roughness[idx] = clamp(0.86 + (1 - h) * 0.1, 0.72, 0.96);
          }
          t.normalStrength = 1.9;
          break;
        }

        case TileId.Dirt: {
          const pebble = smoothstep(0.82, 0.96, periodicNoise(x * 0.5, y * 0.5, 16, 419));
          const h = clamp(0.36 + nMed * 0.34 + nFine * 0.2 + pebble * 0.2, 0, 1);
          t.r[idx] = 0.42 + (h - 0.5) * 0.15 + pebble * 0.1;
          t.g[idx] = 0.29 + (h - 0.5) * 0.11 + pebble * 0.09;
          t.b[idx] = 0.19 + (h - 0.5) * 0.08 + pebble * 0.08;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.86 + grain * 0.09 - pebble * 0.12, 0.72, 0.96);
          t.normalStrength = 1.85;
          break;
        }

        case TileId.Cobblestone: {
          // Voronoi rounded cobbles with deep recessed mortar grooves
          const vor = periodicVoronoi(x, y, 5, 503);
          const mortar = smoothstep(0.06, 0.16, vor.edge);
          const bevel = Math.pow(mortar, 0.65);
          const stoneTint = (vor.cellId - 0.5) * 0.14;
          const h = clamp(mortar * (0.58 + nFine * 0.26 + (1 - vor.f1) * 0.18) + (1 - mortar) * 0.12, 0, 1);
          const base = lerp(0.24, 0.48 + stoneTint + (nFine - 0.5) * 0.12, bevel);
          t.r[idx] = base * 0.99;
          t.g[idx] = base * 1.0;
          t.b[idx] = base * 1.02;
          t.height[idx] = h;
          t.roughness[idx] = clamp(lerp(0.95, 0.72 + grain * 0.12, mortar), 0.65, 0.96);
          t.normalStrength = 2.6;
          break;
        }

        case TileId.OakPlanks: {
          // 4 horizontal beveled timber planks with staggered butt joints & fine wood grain
          const plankIdx = Math.floor(y / 8);
          const plankY = y % 8;
          const jointOffset = (plankIdx % 2) * 16 + ((plankIdx * 7) % 9);
          const jointDist = Math.min(wrap(x - jointOffset, N), N - wrap(x - jointOffset, N));
          const seamH = plankY === 0 ? 0 : plankY === 7 ? 0.55 : 1.0;
          const seamV = jointDist === 0 ? 0.15 : 1.0;
          const seam = Math.min(seamH, seamV);

          const grainStreak = periodicFbm(x * 0.125, y * 0.75 + plankIdx * 3.1, 8, 3, 613);
          const plankVar = (hash2i(plankIdx, 3, 619) - 0.5) * 0.08;
          const h = clamp(seam * (0.62 + grainStreak * 0.24) + (1 - seam) * 0.15, 0, 1);
          const shade = lerp(0.54, 1.0, seam);

          t.r[idx] = (0.61 + plankVar + (grainStreak - 0.5) * 0.12) * shade;
          t.g[idx] = (0.45 + plankVar * 0.8 + (grainStreak - 0.5) * 0.1) * shade;
          t.b[idx] = (0.27 + plankVar * 0.6 + (grainStreak - 0.5) * 0.07) * shade;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.64 + (1 - grainStreak) * 0.18 + (1 - seam) * 0.2, 0.52, 0.94);
          t.normalStrength = 2.0;
          break;
        }

        case TileId.OakLogSide: {
          // Deep vertical furrowed oak bark
          const ridge = periodicFbm(x * 0.55, y * 0.12, 16, 3, 701);
          const furrow = smoothstep(0.28, 0.72, ridge);
          const h = clamp(0.18 + furrow * 0.62 + nFine * 0.16, 0, 1);
          t.r[idx] = 0.29 + h * 0.17;
          t.g[idx] = 0.21 + h * 0.13;
          t.b[idx] = 0.13 + h * 0.08;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.84 + (1 - h) * 0.12, 0.74, 0.96);
          t.normalStrength = 2.4;
          break;
        }

        case TileId.OakLogTop: {
          // Concentric annual growth rings + rough outer bark rim
          const dx = (x + 0.5) / N - 0.5;
          const dy = (y + 0.5) / N - 0.5;
          const dist = Math.hypot(dx, dy) * 2.0;
          const warp = (nMed - 0.5) * 0.11;
          const rDist = dist + warp;
          if (rDist > 0.84) {
            const h = 0.4 + nFine * 0.45;
            t.r[idx] = 0.31 + h * 0.12;
            t.g[idx] = 0.22 + h * 0.09;
            t.b[idx] = 0.14 + h * 0.06;
            t.height[idx] = h;
            t.roughness[idx] = 0.9;
          } else {
            const ring = 0.5 + 0.5 * Math.sin(rDist * 28.0);
            const h = 0.55 + ring * 0.18 + nFine * 0.12;
            t.r[idx] = 0.62 + (ring - 0.5) * 0.14;
            t.g[idx] = 0.49 + (ring - 0.5) * 0.12;
            t.b[idx] = 0.31 + (ring - 0.5) * 0.09;
            t.height[idx] = h;
            t.roughness[idx] = 0.72 + (1 - ring) * 0.12;
          }
          t.normalStrength = 1.6;
          break;
        }

        case TileId.OakLeaves: {
          // Layered cutout botanical leaf clusters with crisp alpha gaps (Pass 3 shimmer-safe)
          const vor = periodicVoronoi(x, y, 6, 809);
          const leafMask = 1.0 - vor.f1 * 1.15 + (nFine - 0.5) * 0.32;
          const alpha = leafMask > 0.24 ? 1.0 : 0.0;
          const warm = vor.cellId;
          const h = clamp(0.25 + leafMask * 0.65, 0, 1);
          t.r[idx] = lerp(0.16, 0.29, warm) + (h - 0.5) * 0.09;
          t.g[idx] = lerp(0.38, 0.53, warm) + (h - 0.5) * 0.14;
          t.b[idx] = lerp(0.12, 0.17, warm) + (h - 0.5) * 0.06;
          t.a[idx] = alpha;
          t.height[idx] = h;
          t.roughness[idx] = 0.68 + (1 - h) * 0.16;
          t.normalStrength = 1.75;
          break;
        }

        case TileId.Sand: {
          // Wind-rippled quartz beach sand with micro-sparkle roughness
          const ripple = 0.5 + 0.5 * Math.sin((u * 3.0 + v * 1.0 + nMed * 0.35) * Math.PI * 2);
          const h = clamp(0.42 + ripple * 0.26 + grain * 0.16, 0, 1);
          const sparkle = grain > 0.94 ? 0.09 : 0;
          t.r[idx] = 0.78 + (h - 0.5) * 0.09 + sparkle;
          t.g[idx] = 0.72 + (h - 0.5) * 0.09 + sparkle;
          t.b[idx] = 0.54 + (h - 0.5) * 0.08 + sparkle;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.84 - sparkle * 3.2 + (1 - h) * 0.08, 0.42, 0.94);
          t.normalStrength = 1.15;
          break;
        }

        case TileId.SandstoneTop:
        case TileId.SandstoneSide:
        case TileId.SandstoneBottom: {
          const isSide = tileId === TileId.SandstoneSide;
          const bands = isSide
            ? 0.5 + 0.5 * Math.sin((v * 5.0 + nCoarse * 0.25) * Math.PI * 2)
            : nMed;
          const cap = isSide && y < 6 ? 0.08 : 0;
          const h = clamp(0.45 + bands * 0.26 + nFine * 0.18 + cap, 0, 1);
          t.r[idx] = 0.76 + (h - 0.5) * 0.13;
          t.g[idx] = 0.69 + (h - 0.5) * 0.12;
          t.b[idx] = 0.51 + (h - 0.5) * 0.1;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.82 + (1 - h) * 0.12, 0.68, 0.94);
          t.normalStrength = 1.45;
          break;
        }

        case TileId.Water: {
          // Subtle base capillary wave normal texture (augmented dynamically in shader!)
          const wave1 = Math.sin((u * 2 + v * 1) * Math.PI * 2 + nMed * 3.0);
          const wave2 = Math.cos((u * 1 - v * 3) * Math.PI * 2 + nFine * 2.5);
          const h = clamp(0.5 + (wave1 * 0.22 + wave2 * 0.18), 0, 1);
          // Clear physical turquoise-cerulean base (deepens via Fresnel & absorption in shader)
          t.r[idx] = 0.09 + h * 0.04;
          t.g[idx] = 0.44 + h * 0.08;
          t.b[idx] = 0.62 + h * 0.09;
          t.a[idx] = 0.74;
          t.height[idx] = h;
          t.roughness[idx] = 0.07;
          t.normalStrength = 0.9;
          break;
        }

        case TileId.Glass: {
          // Architectural beveled glass frame with subtle diagonal specular sheen
          const border = x <= 1 || x >= N - 2 || y <= 1 || y >= N - 2;
          const innerRim = x === 2 || x === N - 3 || y === 2 || y === N - 3;
          const sheen = Math.abs(x + y - 13) <= 1 && x > 4 && x < 12;
          if (border) {
            t.r[idx] = 0.72;
            t.g[idx] = 0.84;
            t.b[idx] = 0.9;
            t.a[idx] = 0.78;
            t.height[idx] = 0.85;
            t.roughness[idx] = 0.22;
          } else if (innerRim || sheen) {
            t.r[idx] = 0.84;
            t.g[idx] = 0.94;
            t.b[idx] = 0.98;
            t.a[idx] = 0.42;
            t.height[idx] = 0.6;
            t.roughness[idx] = 0.1;
          } else {
            t.r[idx] = 0.68;
            t.g[idx] = 0.88;
            t.b[idx] = 0.95;
            t.a[idx] = 0.19;
            t.height[idx] = 0.45;
            t.roughness[idx] = 0.08;
          }
          t.normalStrength = 1.0;
          break;
        }

        case TileId.Bedrock: {
          const vor = periodicVoronoi(x, y, 5, 1501);
          const jagged = smoothstep(0.04, 0.22, vor.edge);
          const h = clamp(jagged * 0.55 + nFine * 0.35, 0, 1);
          const base = 0.14 + h * 0.18 + (vor.cellId - 0.5) * 0.08;
          t.r[idx] = base;
          t.g[idx] = base * 0.99;
          t.b[idx] = base * 1.03;
          t.height[idx] = h;
          t.roughness[idx] = 0.88;
          t.normalStrength = 2.8;
          break;
        }

        case TileId.CoalOre:
        case TileId.IronOre:
        case TileId.GoldOre: {
          // Base stone + embedded crystalline mineral veins with metallic PBR response
          const strata = periodicFbm(x * 0.18, y * 0.42, 6, 3, 101);
          const hStone = clamp(0.45 + strata * 0.34 + nFine * 0.22, 0, 1);
          const oreNoise = periodicFbm(x * 0.45, y * 0.45, 12, 3, 1600 + tileId * 41);
          const inVein = oreNoise > 0.64 && x > 2 && x < N - 3 && y > 2 && y < N - 3;

          if (inVein) {
            const veinH = clamp(0.68 + (oreNoise - 0.64) * 1.4, 0, 1);
            t.height[idx] = veinH;
            if (tileId === TileId.CoalOre) {
              t.r[idx] = 0.13 + grain * 0.05;
              t.g[idx] = 0.13 + grain * 0.05;
              t.b[idx] = 0.15 + grain * 0.06;
              t.roughness[idx] = 0.52;
              t.metallic[idx] = 0.08;
            } else if (tileId === TileId.IronOre) {
              t.r[idx] = 0.72 + grain * 0.09;
              t.g[idx] = 0.63 + grain * 0.08;
              t.b[idx] = 0.56 + grain * 0.07;
              t.roughness[idx] = 0.34;
              t.metallic[idx] = 0.78;
            } else {
              t.r[idx] = 0.94;
              t.g[idx] = 0.76 + grain * 0.08;
              t.b[idx] = 0.24;
              t.roughness[idx] = 0.24;
              t.metallic[idx] = 0.94;
            }
          } else {
            const base = 0.43 + (hStone - 0.5) * 0.19;
            t.r[idx] = base * 0.99;
            t.g[idx] = base;
            t.b[idx] = base * 1.03;
            t.height[idx] = hStone;
            t.roughness[idx] = 0.84;
          }
          t.normalStrength = 2.0;
          break;
        }

        case TileId.Snow: {
          // Pass 3 calibrated albedo <= 0.86 so alpine snow retains micro-drift shading at noon
          const drift = periodicFbm(x * 0.18, y * 0.18, 6, 3, 1901);
          const h = clamp(0.45 + drift * 0.36 + grain * 0.1, 0, 1);
          const glint = grain > 0.955 ? 0.05 : 0;
          t.r[idx] = 0.79 + h * 0.07 + glint;
          t.g[idx] = 0.82 + h * 0.06 + glint;
          t.b[idx] = 0.87 + h * 0.05 + glint;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.74 - glint * 6.0, 0.35, 0.84);
          t.normalStrength = 0.95;
          break;
        }

        case TileId.Terracotta: {
          // Kiln-fired warm ochre-clay with horizontal sedimentary banding
          const band = periodicFbm(x * 0.125, y * 0.35, 6, 3, 2003);
          const h = clamp(0.44 + band * 0.3 + nFine * 0.16, 0, 1);
          t.r[idx] = 0.64 + (h - 0.5) * 0.14;
          t.g[idx] = 0.35 + (h - 0.5) * 0.09;
          t.b[idx] = 0.25 + (h - 0.5) * 0.07;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.76 + (1 - h) * 0.14, 0.65, 0.9);
          t.normalStrength = 1.45;
          break;
        }

        case TileId.GlowLantern: {
          // Ornate dark-bronze lantern lattice framing warm amber glowing crystal core
          const edge = x <= 2 || x >= N - 3 || y <= 2 || y >= N - 3;
          const cross = Math.abs(x - N * 0.5 + 0.5) < 1.2 || Math.abs(y - N * 0.5 + 0.5) < 1.2;
          if (edge || cross) {
            const bevel = x === 0 || x === N - 1 || y === 0 || y === N - 1 ? 0.7 : 0.92;
            t.r[idx] = 0.22 * bevel + grain * 0.03;
            t.g[idx] = 0.18 * bevel + grain * 0.03;
            t.b[idx] = 0.15 * bevel + grain * 0.02;
            t.height[idx] = 0.92;
            t.roughness[idx] = 0.38;
            t.metallic[idx] = 0.85;
            t.emissive[idx] = 0.0;
          } else {
            const cx = (x + 0.5) / N - 0.5;
            const cy = (y + 0.5) / N - 0.5;
            const radial = clamp(1.0 - Math.hypot(cx, cy) * 1.45, 0, 1);
            const glow = 0.62 + radial * 0.38 + (nFine - 0.5) * 0.12;
            t.r[idx] = clamp(1.0, 0, 1);
            t.g[idx] = clamp(0.74 + radial * 0.22, 0, 1);
            t.b[idx] = clamp(0.32 + radial * 0.44, 0, 1);
            t.height[idx] = 0.38 + radial * 0.2;
            t.roughness[idx] = 0.22;
            t.metallic[idx] = 0.0;
            t.emissive[idx] = clamp(glow, 0.45, 1.0);
          }
          t.normalStrength = 2.2;
          break;
        }

        case TileId.CopperBlock: {
          // Brushed architectural copper panels with rivets & subtle verdigris seam oxidation
          const seam = x === 0 || x === N - 1 || y === 0 || y === N - 1 || x === 16 || y === 16;
          const rivet =
            ((x === 3 || x === 12 || x === 19 || x === 28) && (y === 3 || y === 12 || y === 19 || y === 28));
          const brushed = periodicNoise(x * 0.18, y * 1.4, 16, 2207);
          const patina = seam ? 0.52 : smoothstep(0.78, 0.96, nCoarse) * 0.22;

          let r = 0.84 + (brushed - 0.5) * 0.08;
          let g = 0.48 + (brushed - 0.5) * 0.06;
          let b = 0.34 + (brushed - 0.5) * 0.05;
          // Blend subtle green-teal oxidized patina in panel seams
          r = lerp(r, 0.28, patina);
          g = lerp(g, 0.56, patina);
          b = lerp(b, 0.49, patina);

          t.r[idx] = seam ? r * 0.72 : r;
          t.g[idx] = seam ? g * 0.76 : g;
          t.b[idx] = seam ? b * 0.76 : b;
          t.height[idx] = seam ? 0.22 : rivet ? 0.92 : 0.62 + brushed * 0.1;
          t.roughness[idx] = clamp(lerp(0.24 + brushed * 0.1, 0.78, patina), 0.18, 0.85);
          t.metallic[idx] = lerp(0.94, 0.18, patina);
          t.normalStrength = 2.1;
          break;
        }

        case TileId.Deepslate: {
          // Dark metamorphic slate with sharp layered bedding planes
          const layer = periodicFbm(x * 0.16, y * 0.6, 8, 3, 2309);
          const h = clamp(0.38 + layer * 0.42 + nFine * 0.16, 0, 1);
          const base = 0.22 + (h - 0.5) * 0.13;
          t.r[idx] = base * 0.96;
          t.g[idx] = base * 0.98;
          t.b[idx] = base * 1.07;
          t.height[idx] = h;
          t.roughness[idx] = clamp(0.66 + (1 - h) * 0.2, 0.52, 0.9);
          t.normalStrength = 2.15;
          break;
        }
      }
    }
  }

  return t;
}

/**
 * Computes tangent-space Sobel normal map (+R = +U right, +G = -V up, +B = +N out)
 * and heightfield Cavity AO (stored in ORM.R) for a single 32x32 tile.
 */
function bakeTileMaps(tile: TileBuffers): {
  albedo: Uint8Array;
  normalHeight: Uint8Array;
  ormEmissive: Uint8Array;
} {
  const albedo = new Uint8Array(PIXELS * 4);
  const normalHeight = new Uint8Array(PIXELS * 4);
  const ormEmissive = new Uint8Array(PIXELS * 4);

  const sampleH = (x: number, y: number): number => tile.height[wrap(y, N) * N + wrap(x, N)];

  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const idx = y * N + x;
      const o = idx * 4;

      // 3x3 Sobel height gradients
      const tl = sampleH(x - 1, y - 1);
      const tc = sampleH(x, y - 1);
      const tr = sampleH(x + 1, y - 1);
      const ml = sampleH(x - 1, y);
      const mc = sampleH(x, y);
      const mr = sampleH(x + 1, y);
      const bl = sampleH(x - 1, y + 1);
      const bc = sampleH(x, y + 1);
      const br = sampleH(x + 1, y + 1);

      const dHdx = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * 0.25;
      const dHdy = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * 0.25;

      // Tangent-space normal: +nx tilts right (+U), +ny tilts up (-V, OpenGL convention)
      let nx = -dHdx * tile.normalStrength;
      let ny = dHdy * tile.normalStrength;
      let nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      // Pass 2: Micro Cavity AO from local neighborhood height average
      const avgNeighbor = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;
      const cavity = clamp(1.0 - Math.max(0, avgNeighbor - mc) * 1.9, 0.58, 1.0);

      albedo[o] = Math.round(clamp(tile.r[idx], 0, 1) * 255);
      albedo[o + 1] = Math.round(clamp(tile.g[idx], 0, 1) * 255);
      albedo[o + 2] = Math.round(clamp(tile.b[idx], 0, 1) * 255);
      albedo[o + 3] = Math.round(clamp(tile.a[idx], 0, 1) * 255);

      normalHeight[o] = Math.round(clamp(nx * 0.5 + 0.5, 0, 1) * 255);
      normalHeight[o + 1] = Math.round(clamp(ny * 0.5 + 0.5, 0, 1) * 255);
      normalHeight[o + 2] = Math.round(clamp(nz * 0.5 + 0.5, 0, 1) * 255);
      normalHeight[o + 3] = Math.round(clamp(mc, 0, 1) * 255);

      ormEmissive[o] = Math.round(cavity * 255);
      ormEmissive[o + 1] = Math.round(clamp(tile.roughness[idx], 0.05, 0.98) * 255);
      ormEmissive[o + 2] = Math.round(clamp(tile.metallic[idx], 0, 1) * 255);
      ormEmissive[o + 3] = Math.round(clamp(tile.emissive[idx], 0, 1) * 255);
    }
  }

  return { albedo, normalHeight, ormEmissive };
}

/**
 * Downsamples a single tile cleanly by 2x WITHOUT touching neighboring atlas tiles.
 * Preserves cutout alpha coverage on leaves so distant tree canopies stay lush instead of vanishing!
 */
function downsampleTile(
  src: Uint8Array,
  srcSize: number,
  isNormal: boolean,
  preserveCutoutAlpha: boolean,
): Uint8Array {
  const dstSize = srcSize >> 1;
  const dst = new Uint8Array(dstSize * dstSize * 4);

  for (let y = 0; y < dstSize; y++) {
    for (let x = 0; x < dstSize; x++) {
      const sx = x * 2;
      const sy = y * 2;
      const i00 = (sy * srcSize + sx) * 4;
      const i10 = (sy * srcSize + sx + 1) * 4;
      const i01 = ((sy + 1) * srcSize + sx) * 4;
      const i11 = ((sy + 1) * srcSize + sx + 1) * 4;
      const o = (y * dstSize + x) * 4;

      if (isNormal) {
        let nx = 0;
        let ny = 0;
        let nz = 0;
        let h = 0;
        for (const i of [i00, i10, i01, i11]) {
          nx += (src[i] / 255) * 2 - 1;
          ny += (src[i + 1] / 255) * 2 - 1;
          nz += (src[i + 2] / 255) * 2 - 1;
          h += src[i + 3];
        }
        const inv = 1 / Math.max(Math.hypot(nx, ny, nz), 1e-5);
        dst[o] = Math.round(clamp(nx * inv * 0.5 + 0.5, 0, 1) * 255);
        dst[o + 1] = Math.round(clamp(ny * inv * 0.5 + 0.5, 0, 1) * 255);
        dst[o + 2] = Math.round(clamp(nz * inv * 0.5 + 0.5, 0, 1) * 255);
        dst[o + 3] = Math.round(h * 0.25);
      } else if (preserveCutoutAlpha) {
        // Weight RGB by opaque samples so foliage doesn't darken at mip transitions
        let r = 0;
        let g = 0;
        let b = 0;
        let aSum = 0;
        let wSum = 0;
        for (const i of [i00, i10, i01, i11]) {
          const a = src[i + 3];
          aSum += a;
          if (a > 127) {
            r += src[i];
            g += src[i + 1];
            b += src[i + 2];
            wSum += 1;
          }
        }
        const scale = wSum > 0 ? 1 / wSum : 0.25;
        dst[o] = Math.round((wSum > 0 ? r : src[i00] + src[i10] + src[i01] + src[i11]) * scale);
        dst[o + 1] = Math.round((wSum > 0 ? g : src[i00 + 1] + src[i10 + 1] + src[i01 + 1] + src[i11 + 1]) * scale);
        dst[o + 2] = Math.round((wSum > 0 ? b : src[i00 + 2] + src[i10 + 2] + src[i01 + 2] + src[i11 + 2]) * scale);
        // Slightly boost alpha coverage at coarser mips to keep distant canopies volumetric
        dst[o + 3] = Math.min(255, Math.round((aSum * 0.25) * 1.18));
      } else {
        dst[o] = (src[i00] + src[i10] + src[i01] + src[i11] + 2) >> 2;
        dst[o + 1] = (src[i00 + 1] + src[i10 + 1] + src[i01 + 1] + src[i11 + 1] + 2) >> 2;
        dst[o + 2] = (src[i00 + 2] + src[i10 + 2] + src[i01 + 2] + src[i11 + 2] + 2) >> 2;
        dst[o + 3] = (src[i00 + 3] + src[i10 + 3] + src[i01 + 3] + src[i11 + 3] + 2) >> 2;
      }
    }
  }

  return dst;
}

function blitTile(
  atlas: Uint8Array,
  atlasSize: number,
  tileData: Uint8Array,
  tileSize: number,
  tileId: number,
): void {
  const tx = (tileId % ATLAS_TILES_PER_ROW) * tileSize;
  const ty = Math.floor(tileId / ATLAS_TILES_PER_ROW) * tileSize;
  for (let y = 0; y < tileSize; y++) {
    const srcStart = y * tileSize * 4;
    const dstStart = ((ty + y) * atlasSize + tx) * 4;
    atlas.set(tileData.subarray(srcStart, srcStart + tileSize * 4), dstStart);
  }
}

let cachedAtlas: ProceduralPBRAtlas | null = null;

export function buildProceduralPBRAtlas(): ProceduralPBRAtlas {
  if (cachedAtlas) return cachedAtlas;

  const mips: PBRAtlasMip[] = [];
  for (let level = 0; level < ATLAS_MIP_LEVELS; level++) {
    const size = ATLAS_SIZE >> level;
    mips.push({
      level,
      size,
      albedo: new Uint8Array(size * size * 4),
      normalHeight: new Uint8Array(size * size * 4),
      ormEmissive: new Uint8Array(size * size * 4),
    });
  }

  const totalTiles = 24;
  for (let id = 0; id < totalTiles; id++) {
    const tileId = id as TileId;
    const baked = bakeTileMaps(generateTile(tileId));
    const isCutout = tileId === TileId.OakLeaves;

    let curAlbedo = baked.albedo;
    let curNormal = baked.normalHeight;
    let curOrm = baked.ormEmissive;
    let curTileSize = ATLAS_TILE_SIZE;

    for (let level = 0; level < ATLAS_MIP_LEVELS; level++) {
      const mip = mips[level];
      blitTile(mip.albedo, mip.size, curAlbedo, curTileSize, tileId);
      blitTile(mip.normalHeight, mip.size, curNormal, curTileSize, tileId);
      blitTile(mip.ormEmissive, mip.size, curOrm, curTileSize, tileId);

      if (level < ATLAS_MIP_LEVELS - 1) {
        curAlbedo = downsampleTile(curAlbedo, curTileSize, false, isCutout);
        curNormal = downsampleTile(curNormal, curTileSize, true, false);
        curOrm = downsampleTile(curOrm, curTileSize, false, false);
        curTileSize >>= 1;
      }
    }
  }

  cachedAtlas = {
    size: ATLAS_SIZE,
    tileSize: ATLAS_TILE_SIZE,
    tilesPerRow: ATLAS_TILES_PER_ROW,
    mips,
  };
  return cachedAtlas;
}

/**
 * Renders a crisp miniature isometric 3D block icon onto a 2D canvas for the hotbar
 * directly from the procedural PBR atlas (zero external assets).
 */
export function renderBlockIconToCanvas(
  canvas: HTMLCanvasElement,
  blockId: BlockId,
  atlas: ProceduralPBRAtlas,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const def = getBlockDef(blockId);
  const mip0 = atlas.mips[0];

  const extractTileCanvas = (tileId: TileId, shade: number): HTMLCanvasElement => {
    const tc = document.createElement('canvas');
    tc.width = ATLAS_TILE_SIZE;
    tc.height = ATLAS_TILE_SIZE;
    const tctx = tc.getContext('2d')!;
    const img = tctx.createImageData(ATLAS_TILE_SIZE, ATLAS_TILE_SIZE);
    const tx = (tileId % ATLAS_TILES_PER_ROW) * ATLAS_TILE_SIZE;
    const ty = Math.floor(tileId / ATLAS_TILES_PER_ROW) * ATLAS_TILE_SIZE;

    for (let y = 0; y < ATLAS_TILE_SIZE; y++) {
      for (let x = 0; x < ATLAS_TILE_SIZE; x++) {
        const srcO = ((ty + y) * ATLAS_SIZE + (tx + x)) * 4;
        const dstO = (y * ATLAS_TILE_SIZE + x) * 4;
        img.data[dstO] = Math.min(255, Math.round(mip0.albedo[srcO] * shade));
        img.data[dstO + 1] = Math.min(255, Math.round(mip0.albedo[srcO + 1] * shade));
        img.data[dstO + 2] = Math.min(255, Math.round(mip0.albedo[srcO + 2] * shade));
        img.data[dstO + 3] = mip0.albedo[srcO + 3];
      }
    }
    tctx.putImageData(img, 0, 0);
    return tc;
  };

  const topImg = extractTileCanvas(def.topTile, 1.08);
  const leftImg = extractTileCanvas(def.sideTile, 0.82);
  const rightImg = extractTileCanvas(def.sideTile, 0.62);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const r = w * 0.42;
  const dy = r * 0.52;

  ctx.imageSmoothingEnabled = false;

  // Top isometric diamond
  ctx.save();
  ctx.setTransform(r / ATLAS_TILE_SIZE, dy / ATLAS_TILE_SIZE, -r / ATLAS_TILE_SIZE, dy / ATLAS_TILE_SIZE, cx, cy - r * 0.96);
  ctx.drawImage(topImg, 0, 0);
  ctx.restore();

  // Left face
  ctx.save();
  ctx.setTransform(r / ATLAS_TILE_SIZE, dy / ATLAS_TILE_SIZE, 0, r * 0.96 / ATLAS_TILE_SIZE, cx - r, cy - r * 0.44);
  ctx.drawImage(leftImg, 0, 0);
  ctx.restore();

  // Right face
  ctx.save();
  ctx.setTransform(r / ATLAS_TILE_SIZE, -dy / ATLAS_TILE_SIZE, 0, r * 0.96 / ATLAS_TILE_SIZE, cx, cy + r * 0.08);
  ctx.drawImage(rightImg, 0, 0);
  ctx.restore();
}
