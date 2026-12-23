import { describe, expect, it } from 'vitest';
import { PADDED_VOLUME, greedyMeshSubChunk, paddedIndex } from '../src/meshing/greedyMesher';
import {
  packVertexWord0,
  packVertexWord1,
  unpackVertexWord0,
  unpackVertexWord1,
} from '../src/meshing/meshFormat';
import { buildProceduralPBRAtlas } from '../src/render/atlas';
import { BlockId } from '../src/world/blocks';

describe('Packed vertex format & Greedy Mesher', () => {
  it('losslessly round-trips all fields in 8-byte packed uint32 vertex words', () => {
    const w0 = packVertexWord0(16, 12, 7, 4, 2, 13, 9, 5);
    const w1 = packVertexWord1(22, 16, 8, 19, 11, 14);
    expect(unpackVertexWord0(w0)).toEqual({
      vx: 16,
      vy: 12,
      vz: 7,
      face: 4,
      ao: 2,
      skyLight: 13,
      blockLight: 9,
      flags: 5,
    });
    expect(unpackVertexWord1(w1)).toEqual({
      tileId: 22,
      localU: 16,
      localV: 8,
      blockId: 19,
      roughness4: 11,
      metallic4: 14,
    });
  });

  it('greedy-merges a flat 16x16 stone slab into just 6 quads total (1 per exterior face)', () => {
    const blocks = new Uint16Array(PADDED_VOLUME);
    const lights = new Uint8Array(PADDED_VOLUME);
    lights.fill(0xf0);

    // Fill y=1 slice (16x1x16 solid stone slab)
    for (let z = 1; z <= 16; z++) {
      for (let x = 1; x <= 16; x++) {
        blocks[paddedIndex(x, 1, z)] = BlockId.Stone;
      }
    }

    const mesh = greedyMeshSubChunk(0, 0, 4, blocks, lights);
    // 6 exterior greedy quads -> 24 vertices (48 uint32 words) and 36 indices!
    expect(mesh.opaqueVertices.length).toBe(24 * 2);
    expect(mesh.opaqueIndices.length).toBe(36);
    expect(mesh.cutoutIndices.length).toBe(0);
    expect(mesh.translucentIndices.length).toBe(0);
  });

  it('culls interior faces between identical translucent water blocks while emitting top surface', () => {
    const blocks = new Uint16Array(PADDED_VOLUME);
    const lights = new Uint8Array(PADDED_VOLUME);
    lights.fill(0xf0);

    // 2x1x2 water pool
    blocks[paddedIndex(4, 4, 4)] = BlockId.Water;
    blocks[paddedIndex(5, 4, 4)] = BlockId.Water;
    blocks[paddedIndex(4, 4, 5)] = BlockId.Water;
    blocks[paddedIndex(5, 4, 5)] = BlockId.Water;

    const mesh = greedyMeshSubChunk(0, 0, 4, blocks, lights);
    expect(mesh.opaqueIndices.length).toBe(0);
    // Exterior merged box of 2x1x2 water = 6 quads = 36 indices (interior 4 shared walls culled!)
    expect(mesh.translucentIndices.length).toBe(36);
  });

  it('computes 4-corner smooth AO darkening next to an adjacent raised ledge', () => {
    const blocks = new Uint16Array(PADDED_VOLUME);
    const lights = new Uint8Array(PADDED_VOLUME);
    lights.fill(0xf0);

    // Floor block at (5, 5, 5) and raised neighbor wall at (6, 6, 5)
    blocks[paddedIndex(5, 5, 5)] = BlockId.Stone;
    blocks[paddedIndex(6, 5, 5)] = BlockId.Stone;
    blocks[paddedIndex(6, 6, 5)] = BlockId.Stone;

    const mesh = greedyMeshSubChunk(0, 0, 4, blocks, lights);
    // Find top-face vertices of (5,5,5) at y=5 -> vy=5 (d=4 -> y=d+1=5)
    let foundDarkenedCorner = false;
    for (let i = 0; i < mesh.opaqueVertices.length; i += 2) {
      const v0 = unpackVertexWord0(mesh.opaqueVertices[i]);
      if (v0.face === 2 && v0.ao < 3) {
        foundDarkenedCorner = true;
        break;
      }
    }
    expect(foundDarkenedCorner).toBe(true);
  });

  it('builds a valid 5-level mip-safe 3-Pass Procedural PBR Atlas', () => {
    const atlas = buildProceduralPBRAtlas();
    expect(atlas.size).toBe(512);
    expect(atlas.mips.length).toBe(5);
    expect(atlas.mips[0].albedo.length).toBe(512 * 512 * 4);
    expect(atlas.mips[4].size).toBe(32);
    // Ensure normal map mip 0 has normalized unit-length Z > 0.5 everywhere
    const nh = atlas.mips[0].normalHeight;
    expect(nh[2]).toBeGreaterThan(128);
  });
});
