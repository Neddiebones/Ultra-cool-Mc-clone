import { SUBCHUNK_SIZE, type RenderLayer, type SubChunkMeshPayload } from '../core/types';
import { BlockId, getBlockDef, getBlockFaceTile, isBlockOpaque } from '../world/blocks';
import {
  FLAG_EMISSIVE,
  FLAG_SSS,
  FLAG_WATER_SURFACE,
  FLAG_WIND_SWAY,
  packVertexWord0,
  packVertexWord1,
} from './meshFormat';

/**
 * Padded 18x18x18 neighborhood grid for meshing a single 16x16x16 sub-chunk
 * with zero callbacks in the hot inner loop (1-voxel border on all 6 sides).
 */
export const PADDED_SIZE = SUBCHUNK_SIZE + 2; // 18
export const PADDED_VOLUME = PADDED_SIZE * PADDED_SIZE * PADDED_SIZE; // 5832

export function paddedIndex(px: number, py: number, pz: number): number {
  return (py * PADDED_SIZE + pz) * PADDED_SIZE + px;
}

class MeshAccumulator {
  public vertices: number[] = [];
  public indices: number[] = [];
  public vertexCount = 0;

  public pushQuad(
    c0x: number, c0y: number, c0z: number, u0: number, v0: number, ao0: number,
    c1x: number, c1y: number, c1z: number, u1: number, v1: number, ao1: number,
    c2x: number, c2y: number, c2z: number, u2: number, v2: number, ao2: number,
    c3x: number, c3y: number, c3z: number, u3: number, v3: number, ao3: number,
    face: number,
    skyLight: number,
    blockLight: number,
    flags: number,
    tileId: number,
    blockId: number,
    roughness4: number,
    metallic4: number,
  ): void {
    const base = this.vertexCount;
    const verts = this.vertices;

    verts.push(
      packVertexWord0(c0x, c0y, c0z, face, ao0, skyLight, blockLight, flags),
      packVertexWord1(tileId, u0, v0, blockId, roughness4, metallic4),
      packVertexWord0(c1x, c1y, c1z, face, ao1, skyLight, blockLight, flags),
      packVertexWord1(tileId, u1, v1, blockId, roughness4, metallic4),
      packVertexWord0(c2x, c2y, c2z, face, ao2, skyLight, blockLight, flags),
      packVertexWord1(tileId, u2, v2, blockId, roughness4, metallic4),
      packVertexWord0(c3x, c3y, c3z, face, ao3, skyLight, blockLight, flags),
      packVertexWord1(tileId, u3, v3, blockId, roughness4, metallic4),
    );
    this.vertexCount += 4;

    // Anisotropic AO quad flip: align shared triangle diagonal to avoid harsh AO creases
    const idx = this.indices;
    if (ao0 + ao2 > ao1 + ao3) {
      idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    } else {
      idx.push(base + 1, base + 2, base + 3, base + 1, base + 3, base);
    }
  }

  public toTypedArrays(): { vertices: Uint32Array; indices: Uint32Array } {
    return {
      vertices: new Uint32Array(this.vertices),
      indices: new Uint32Array(this.indices),
    };
  }
}

function shouldRenderFace(blockId: number, neighborId: number, face: number): boolean {
  if (blockId === BlockId.Air) return false;
  if (neighborId === BlockId.Air) return true;

  const def = getBlockDef(blockId);
  const nDef = getBlockDef(neighborId);

  if (def.renderLayer === 'opaque') {
    return !nDef.opaque;
  }

  if (def.renderLayer === 'cutout') {
    // Render leaves against air, water, glass, and neighbor leaves for rich volumetric canopies
    return !nDef.opaque;
  }

  // Translucent blocks (water, glass)
  if (blockId === neighborId) {
    // Cull interior faces between identical translucent blocks (water-water, glass-glass)
    return false;
  }
  if (def.fluid && face === 2 && !nDef.fluid) {
    return true;
  }
  return !nDef.opaque;
}

function occludesAO(blockId: number): number {
  return isBlockOpaque(blockId) ? 1 : 0;
}

function computeCornerAO(side1: number, side2: number, corner: number): number {
  if (side1 && side2) return 0;
  return 3 - (side1 + side2 + corner);
}

interface FaceDescriptor {
  face: number;
  normal: [number, number, number];
  /**
   * 4 corner offsets (duSign, dvSign) relative to the quad's (x, y, z) base and (w, h) extent,
   * plus the two tangent axes in padded grid coordinates used to evaluate corner AO.
   */
  uAxis: 0 | 1 | 2;
  vAxis: 0 | 1 | 2;
  dAxis: 0 | 1 | 2;
}

const FACE_DESCRIPTORS: readonly FaceDescriptor[] = [
  { face: 0, normal: [1, 0, 0], dAxis: 0, uAxis: 2, vAxis: 1 }, // +X
  { face: 1, normal: [-1, 0, 0], dAxis: 0, uAxis: 2, vAxis: 1 }, // -X
  { face: 2, normal: [0, 1, 0], dAxis: 1, uAxis: 0, vAxis: 2 }, // +Y
  { face: 3, normal: [0, -1, 0], dAxis: 1, uAxis: 0, vAxis: 2 }, // -Y
  { face: 4, normal: [0, 0, 1], dAxis: 2, uAxis: 0, vAxis: 1 }, // +Z
  { face: 5, normal: [0, 0, -1], dAxis: 2, uAxis: 0, vAxis: 1 }, // -Z
];

/**
 * Greedy meshes a 16x16x16 sub-chunk from a padded 18x18x18 block + light volume.
 * Produces separate opaque, cutout, and translucent indexed buffers with:
 * - neighbor-aware face culling
 * - 4-corner smooth ambient occlusion + anisotropic quad flip
 * - packed 8-byte vertices (2 x uint32)
 * - exact CCW winding & consistent right-handed TBN orientation across all 6 faces
 */
export function greedyMeshSubChunk(
  cx: number,
  cz: number,
  sy: number,
  blocks: Uint16Array,
  lights: Uint8Array,
): SubChunkMeshPayload {
  const opaque = new MeshAccumulator();
  const cutout = new MeshAccumulator();
  const translucent = new MeshAccumulator();

  const mask = new Int32Array(SUBCHUNK_SIZE * SUBCHUNK_SIZE);
  const flagMask = new Uint8Array(SUBCHUNK_SIZE * SUBCHUNK_SIZE);

  const coord = [0, 0, 0];

  for (let f = 0; f < 6; f++) {
    const desc = FACE_DESCRIPTORS[f];
    const [nx, ny, nz] = desc.normal;
    const { dAxis, uAxis, vAxis } = desc;

    for (let d = 0; d < SUBCHUNK_SIZE; d++) {
      mask.fill(0);
      flagMask.fill(0);

      // 1. Build 16x16 visibility/AO/light mask for this slice
      for (let v = 0; v < SUBCHUNK_SIZE; v++) {
        for (let u = 0; u < SUBCHUNK_SIZE; u++) {
          coord[dAxis] = d + 1;
          coord[uAxis] = u + 1;
          coord[vAxis] = v + 1;

          const px = coord[0];
          const py = coord[1];
          const pz = coord[2];

          const blockId = blocks[paddedIndex(px, py, pz)];
          if (blockId === BlockId.Air) continue;

          const npx = px + nx;
          const npy = py + ny;
          const npz = pz + nz;
          const neighborId = blocks[paddedIndex(npx, npy, npz)];
          if (!shouldRenderFace(blockId, neighborId, f)) continue;

          const def = getBlockDef(blockId);
          const nLight = lights[paddedIndex(npx, npy, npz)];
          // Emissive blocks self-light their own faces to level 15
          const skyL = (nLight >> 4) & 0x0f;
          const blkL = Math.max(nLight & 0x0f, def.emissiveLevel);
          const packedLight = (skyL << 4) | blkL;

          // Compute 4 corner AO values corresponding to our exact c0, c1, c2, c3 corners
          let ao0 = 3;
          let ao1 = 3;
          let ao2 = 3;
          let ao3 = 3;

          if (!def.fluid && def.emissiveLevel === 0) {
            const sampleOcc = (du: number, dv: number): number => {
              const ax = npx + (uAxis === 0 ? du : 0) + (vAxis === 0 ? dv : 0);
              const ay = npy + (uAxis === 1 ? du : 0) + (vAxis === 1 ? dv : 0);
              const az = npz + (uAxis === 2 ? du : 0) + (vAxis === 2 ? dv : 0);
              return occludesAO(blocks[paddedIndex(ax, ay, az)]);
            };

            const sNegU = sampleOcc(-1, 0);
            const sPosU = sampleOcc(1, 0);
            const sNegV = sampleOcc(0, -1);
            const sPosV = sampleOcc(0, 1);
            const cNN = sampleOcc(-1, -1);
            const cPN = sampleOcc(1, -1);
            const cPP = sampleOcc(1, 1);
            const cNP = sampleOcc(-1, 1);

            const aoNN = computeCornerAO(sNegU, sNegV, cNN);
            const aoPN = computeCornerAO(sPosU, sNegV, cPN);
            const aoPP = computeCornerAO(sPosU, sPosV, cPP);
            const aoNP = computeCornerAO(sNegU, sPosV, cNP);

            // Map (uSign, vSign) -> corner index (c0, c1, c2, c3) matching emitQuad below!
            if (f === 0 || f === 5) {
              // c0=(+u,-v), c1=(-u,-v), c2=(-u,+v), c3=(+u,+v)
              ao0 = aoPN;
              ao1 = aoNN;
              ao2 = aoNP;
              ao3 = aoPP;
            } else if (f === 1 || f === 4) {
              // c0=(-u,-v), c1=(+u,-v), c2=(+u,+v), c3=(-u,+v)
              ao0 = aoNN;
              ao1 = aoPN;
              ao2 = aoPP;
              ao3 = aoNP;
            } else if (f === 2) {
              // +Y: c0=(-u,+v), c1=(+u,+v), c2=(+u,-v), c3=(-u,-v)
              ao0 = aoNP;
              ao1 = aoPP;
              ao2 = aoPN;
              ao3 = aoNN;
            } else {
              // -Y: c0=(-u,-v), c1=(+u,-v), c2=(+u,+v), c3=(-u,+v)
              ao0 = aoNN;
              ao1 = aoPN;
              ao2 = aoPP;
              ao3 = aoNP;
            }
          }

          let flags = 0;
          if (def.emissiveLevel > 0) flags |= FLAG_EMISSIVE;
          if (def.windSway) flags |= FLAG_WIND_SWAY;
          if (def.fluid && f === 2 && neighborId === BlockId.Air) flags |= FLAG_WATER_SURFACE;
          if (def.sss > 0.05) flags |= FLAG_SSS;

          const cellIdx = v * SUBCHUNK_SIZE + u;
          mask[cellIdx] =
            blockId |
            (packedLight << 8) |
            (ao0 << 16) |
            (ao1 << 18) |
            (ao2 << 20) |
            (ao3 << 22) |
            (1 << 24);
          flagMask[cellIdx] = flags;
        }
      }

      // 2. Greedy rectangle merge across the 16x16 slice
      for (let v = 0; v < SUBCHUNK_SIZE; v++) {
        let u = 0;
        while (u < SUBCHUNK_SIZE) {
          const idx = v * SUBCHUNK_SIZE + u;
          const key = mask[idx];
          if (key === 0) {
            u++;
            continue;
          }
          const flags = flagMask[idx];

          // Grow width along +u
          let w = 1;
          while (
            u + w < SUBCHUNK_SIZE &&
            mask[idx + w] === key &&
            flagMask[idx + w] === flags
          ) {
            w++;
          }

          // Grow height along +v
          let h = 1;
          outer: while (v + h < SUBCHUNK_SIZE) {
            const rowOffset = (v + h) * SUBCHUNK_SIZE + u;
            for (let k = 0; k < w; k++) {
              if (mask[rowOffset + k] !== key || flagMask[rowOffset + k] !== flags) {
                break outer;
              }
            }
            h++;
          }

          // Clear merged cells
          for (let dy = 0; dy < h; dy++) {
            const rowOffset = (v + dy) * SUBCHUNK_SIZE + u;
            for (let dx = 0; dx < w; dx++) {
              mask[rowOffset + dx] = 0;
            }
          }

          const blockId = key & 0xff;
          const packedLight = (key >>> 8) & 0xff;
          const skyLight = (packedLight >>> 4) & 0x0f;
          const blockLight = packedLight & 0x0f;
          const ao0 = (key >>> 16) & 3;
          const ao1 = (key >>> 18) & 3;
          const ao2 = (key >>> 20) & 3;
          const ao3 = (key >>> 22) & 3;

          const def = getBlockDef(blockId);
          const tileId = getBlockFaceTile(blockId, f);
          const roughness4 = Math.round(def.roughness * 15);
          const metallic4 = Math.round(def.metallic * 15);

          const acc = getAccumulator(def.renderLayer, opaque, cutout, translucent);
          emitFaceQuad(
            acc,
            f,
            d,
            u,
            v,
            w,
            h,
            ao0,
            ao1,
            ao2,
            ao3,
            skyLight,
            blockLight,
            flags,
            tileId,
            blockId,
            roughness4,
            metallic4,
          );

          u += w;
        }
      }
    }
  }

  const op = opaque.toTypedArrays();
  const cu = cutout.toTypedArrays();
  const tr = translucent.toTypedArrays();

  return {
    cx,
    cz,
    sy,
    opaqueVertices: op.vertices,
    opaqueIndices: op.indices,
    cutoutVertices: cu.vertices,
    cutoutIndices: cu.indices,
    translucentVertices: tr.vertices,
    translucentIndices: tr.indices,
  };
}

function getAccumulator(
  layer: RenderLayer,
  opaque: MeshAccumulator,
  cutout: MeshAccumulator,
  translucent: MeshAccumulator,
): MeshAccumulator {
  if (layer === 'cutout') return cutout;
  if (layer === 'translucent') return translucent;
  return opaque;
}

function emitFaceQuad(
  acc: MeshAccumulator,
  face: number,
  d: number,
  u: number,
  v: number,
  w: number,
  h: number,
  ao0: number,
  ao1: number,
  ao2: number,
  ao3: number,
  skyLight: number,
  blockLight: number,
  flags: number,
  tileId: number,
  blockId: number,
  roughness4: number,
  metallic4: number,
): void {
  switch (face) {
    case 0: {
      // +X: d=x, u=z, v=y
      const x = d + 1;
      acc.pushQuad(
        x, v,     u + w, 0, h, ao0,
        x, v,     u,     w, h, ao1,
        x, v + h, u,     w, 0, ao2,
        x, v + h, u + w, 0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
    case 1: {
      // -X: d=x, u=z, v=y
      const x = d;
      acc.pushQuad(
        x, v,     u,     0, h, ao0,
        x, v,     u + w, w, h, ao1,
        x, v + h, u + w, w, 0, ao2,
        x, v + h, u,     0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
    case 2: {
      // +Y: d=y, u=x, v=z
      const y = d + 1;
      acc.pushQuad(
        u,     y, v + h, 0, h, ao0,
        u + w, y, v + h, w, h, ao1,
        u + w, y, v,     w, 0, ao2,
        u,     y, v,     0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
    case 3: {
      // -Y: d=y, u=x, v=z
      const y = d;
      acc.pushQuad(
        u,     y, v,     0, h, ao0,
        u + w, y, v,     w, h, ao1,
        u + w, y, v + h, w, 0, ao2,
        u,     y, v + h, 0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
    case 4: {
      // +Z: d=z, u=x, v=y
      const z = d + 1;
      acc.pushQuad(
        u,     v,     z, 0, h, ao0,
        u + w, v,     z, w, h, ao1,
        u + w, v + h, z, w, 0, ao2,
        u,     v + h, z, 0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
    case 5: {
      // -Z: d=z, u=x, v=y
      const z = d;
      acc.pushQuad(
        u + w, v,     z, 0, h, ao0,
        u,     v,     z, w, h, ao1,
        u,     v + h, z, w, 0, ao2,
        u + w, v + h, z, 0, 0, ao3,
        face, skyLight, blockLight, flags, tileId, blockId, roughness4, metallic4,
      );
      break;
    }
  }
}
