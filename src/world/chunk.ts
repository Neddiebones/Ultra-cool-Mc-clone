import { BlockId, getBlockDef, isBlockOpaque } from './blocks';
import {
  CHUNK_SIZE,
  SUBCHUNK_COUNT,
  SUBCHUNK_SIZE,
  WORLD_HEIGHT,
  WORLD_MIN_Y,
} from '../core/types';

export const SUBCHUNK_VOLUME = SUBCHUNK_SIZE * SUBCHUNK_SIZE * SUBCHUNK_SIZE; // 4096

/**
 * Palette-compressed 16x16x16 sub-chunk storage.
 * - Uniform sub-chunks (all air, all stone, etc.) use 0 bytes of voxel buffer!
 * - 2..16 unique blocks pack into 4-bit nibbles (2048 bytes).
 * - 17..256 unique blocks pack into 8-bit Uint8Array (4096 bytes).
 * - >256 unique blocks pack into 16-bit Uint16Array (8192 bytes).
 */
export class SubChunk {
  public palette: number[] = [BlockId.Air];
  public bitsPerEntry = 0; // 0 (uniform), 4, 8, or 16
  public data: Uint8Array | Uint16Array | null = null;
  public nonAirCount = 0;

  // Packed lighting: upper 4 bits = skyLight (0..15), lower 4 bits = blockLight (0..15)
  public uniformLight = 0xf0; // full sky light, 0 block light
  public lightData: Uint8Array | null = null;

  public dirty = true;

  public static index(lx: number, ly: number, lz: number): number {
    return (ly << 8) | (lz << 4) | lx;
  }

  public isEmpty(): boolean {
    return this.nonAirCount === 0;
  }

  public getBlock(lx: number, ly: number, lz: number): number {
    if (this.bitsPerEntry === 0 || this.data === null) {
      return this.palette[0];
    }
    const idx = (ly << 8) | (lz << 4) | lx;
    if (this.bitsPerEntry === 4) {
      const byte = (this.data as Uint8Array)[idx >> 1];
      const pIdx = (idx & 1) === 0 ? byte & 0x0f : (byte >> 4) & 0x0f;
      return this.palette[pIdx];
    }
    return this.palette[this.data[idx]];
  }

  public setBlock(lx: number, ly: number, lz: number, blockId: number): boolean {
    const prev = this.getBlock(lx, ly, lz);
    if (prev === blockId) return false;

    if (prev === BlockId.Air && blockId !== BlockId.Air) {
      this.nonAirCount++;
    } else if (prev !== BlockId.Air && blockId === BlockId.Air) {
      this.nonAirCount--;
    }

    let paletteIndex = this.palette.indexOf(blockId);
    if (paletteIndex === -1) {
      paletteIndex = this.palette.length;
      this.palette.push(blockId);
      const neededBits =
        this.palette.length <= 1 ? 0 : this.palette.length <= 16 ? 4 : this.palette.length <= 256 ? 8 : 16;
      if (neededBits > this.bitsPerEntry) {
        this.repack(neededBits);
      }
    }

    const idx = (ly << 8) | (lz << 4) | lx;
    if (this.bitsPerEntry === 4) {
      const arr = this.data as Uint8Array;
      const byteIdx = idx >> 1;
      if ((idx & 1) === 0) {
        arr[byteIdx] = (arr[byteIdx] & 0xf0) | (paletteIndex & 0x0f);
      } else {
        arr[byteIdx] = (arr[byteIdx] & 0x0f) | ((paletteIndex & 0x0f) << 4);
      }
    } else if (this.bitsPerEntry > 0 && this.data !== null) {
      this.data[idx] = paletteIndex;
    }

    this.dirty = true;
    return true;
  }

  public fill(blockId: number): void {
    this.palette = [blockId];
    this.bitsPerEntry = 0;
    this.data = null;
    this.nonAirCount = blockId === BlockId.Air ? 0 : SUBCHUNK_VOLUME;
    this.dirty = true;
  }

  private repack(newBits: number): void {
    const oldBits = this.bitsPerEntry;
    const oldData = this.data;
    let newData: Uint8Array | Uint16Array;

    if (newBits === 4) {
      newData = new Uint8Array(SUBCHUNK_VOLUME >> 1);
    } else if (newBits === 8) {
      newData = new Uint8Array(SUBCHUNK_VOLUME);
    } else {
      newData = new Uint16Array(SUBCHUNK_VOLUME);
    }

    if (oldBits === 0 || oldData === null) {
      // Every entry previously held palette index 0 -> newData is already zero-filled!
    } else if (oldBits === 4 && newBits === 8) {
      const src = oldData as Uint8Array;
      const dst = newData as Uint8Array;
      for (let i = 0; i < SUBCHUNK_VOLUME; i++) {
        const b = src[i >> 1];
        dst[i] = (i & 1) === 0 ? b & 0x0f : (b >> 4) & 0x0f;
      }
    } else if (oldBits === 4 && newBits === 16) {
      const src = oldData as Uint8Array;
      const dst = newData as Uint16Array;
      for (let i = 0; i < SUBCHUNK_VOLUME; i++) {
        const b = src[i >> 1];
        dst[i] = (i & 1) === 0 ? b & 0x0f : (b >> 4) & 0x0f;
      }
    } else if (oldBits === 8 && newBits === 16) {
      const src = oldData as Uint8Array;
      const dst = newData as Uint16Array;
      for (let i = 0; i < SUBCHUNK_VOLUME; i++) {
        dst[i] = src[i];
      }
    }

    this.bitsPerEntry = newBits;
    this.data = newData;
  }

  /**
   * Compacts uniform sub-chunks back to 0-bit storage after edits/generation.
   */
  public compact(): void {
    if (this.bitsPerEntry === 0 || this.data === null) return;
    const first = this.getBlock(0, 0, 0);
    for (let i = 1; i < SUBCHUNK_VOLUME; i++) {
      const lx = i & 15;
      const lz = (i >> 4) & 15;
      const ly = i >> 8;
      if (this.getBlock(lx, ly, lz) !== first) {
        return;
      }
    }
    this.fill(first);
  }

  public getPackedLight(lx: number, ly: number, lz: number): number {
    if (this.lightData === null) return this.uniformLight;
    return this.lightData[(ly << 8) | (lz << 4) | lx];
  }

  public getSkyLight(lx: number, ly: number, lz: number): number {
    return (this.getPackedLight(lx, ly, lz) >> 4) & 0x0f;
  }

  public getBlockLight(lx: number, ly: number, lz: number): number {
    return this.getPackedLight(lx, ly, lz) & 0x0f;
  }

  public setSkyLight(lx: number, ly: number, lz: number, level: number): void {
    const current = this.getPackedLight(lx, ly, lz);
    const next = ((level & 0x0f) << 4) | (current & 0x0f);
    if (current === next) return;
    if (this.lightData === null) {
      this.lightData = new Uint8Array(SUBCHUNK_VOLUME);
      this.lightData.fill(this.uniformLight);
    }
    this.lightData[(ly << 8) | (lz << 4) | lx] = next;
  }

  public setBlockLight(lx: number, ly: number, lz: number, level: number): void {
    const current = this.getPackedLight(lx, ly, lz);
    const next = (current & 0xf0) | (level & 0x0f);
    if (current === next) return;
    if (this.lightData === null) {
      this.lightData = new Uint8Array(SUBCHUNK_VOLUME);
      this.lightData.fill(this.uniformLight);
    }
    this.lightData[(ly << 8) | (lz << 4) | lx] = next;
  }

  public fillLight(sky: number, block: number): void {
    this.uniformLight = ((sky & 0x0f) << 4) | (block & 0x0f);
    this.lightData = null;
  }

  /**
   * Unpacks into a flat Uint16Array(4096) for ultra-fast greedy meshing loops.
   */
  public unpackBlocks(out: Uint16Array): void {
    if (this.bitsPerEntry === 0 || this.data === null) {
      out.fill(this.palette[0]);
      return;
    }
    const pal = this.palette;
    if (this.bitsPerEntry === 4) {
      const src = this.data as Uint8Array;
      for (let i = 0, j = 0; i < src.length; i++, j += 2) {
        const b = src[i];
        out[j] = pal[b & 0x0f];
        out[j + 1] = pal[(b >> 4) & 0x0f];
      }
      return;
    }
    const src = this.data;
    for (let i = 0; i < SUBCHUNK_VOLUME; i++) {
      out[i] = pal[src[i]];
    }
  }

  public unpackLight(out: Uint8Array): void {
    if (this.lightData === null) {
      out.fill(this.uniformLight);
    } else {
      out.set(this.lightData);
    }
  }
}

export interface SerializedSubChunk {
  palette: number[];
  bitsPerEntry: number;
  nonAirCount: number;
  data: Uint8Array | Uint16Array | null;
  uniformLight: number;
  lightData: Uint8Array | null;
}

export interface SerializedChunk {
  cx: number;
  cz: number;
  heightMap: Int16Array;
  subChunks: SerializedSubChunk[];
}

export class Chunk {
  public readonly cx: number;
  public readonly cz: number;
  public readonly subChunks: SubChunk[];
  public readonly heightMap = new Int16Array(CHUNK_SIZE * CHUNK_SIZE);

  constructor(cx: number, cz: number) {
    this.cx = cx;
    this.cz = cz;
    this.subChunks = Array.from({ length: SUBCHUNK_COUNT }, () => new SubChunk());
    this.heightMap.fill(WORLD_MIN_Y);
  }

  public static key(cx: number, cz: number): string {
    return `${cx},${cz}`;
  }

  public getBlock(lx: number, wy: number, lz: number): number {
    const relY = wy - WORLD_MIN_Y;
    if (relY < 0 || relY >= WORLD_HEIGHT) return BlockId.Air;
    const sy = relY >> 4;
    return this.subChunks[sy].getBlock(lx, relY & 15, lz);
  }

  public setBlock(lx: number, wy: number, lz: number, blockId: number): boolean {
    const relY = wy - WORLD_MIN_Y;
    if (relY < 0 || relY >= WORLD_HEIGHT) return false;
    const sy = relY >> 4;
    const changed = this.subChunks[sy].setBlock(lx, relY & 15, lz, blockId);
    if (changed) {
      this.updateHeightColumn(lx, lz, wy, blockId);
    }
    return changed;
  }

  public getPackedLight(lx: number, wy: number, lz: number): number {
    const relY = wy - WORLD_MIN_Y;
    if (relY < 0) return 0x00;
    if (relY >= WORLD_HEIGHT) return 0xf0;
    return this.subChunks[relY >> 4].getPackedLight(lx, relY & 15, lz);
  }

  public getSkyLight(lx: number, wy: number, lz: number): number {
    return (this.getPackedLight(lx, wy, lz) >> 4) & 0x0f;
  }

  public getBlockLight(lx: number, wy: number, lz: number): number {
    return this.getPackedLight(lx, wy, lz) & 0x0f;
  }

  public setSkyLight(lx: number, wy: number, lz: number, level: number): void {
    const relY = wy - WORLD_MIN_Y;
    if (relY < 0 || relY >= WORLD_HEIGHT) return;
    this.subChunks[relY >> 4].setSkyLight(lx, relY & 15, lz, level);
  }

  public setBlockLight(lx: number, wy: number, lz: number, level: number): void {
    const relY = wy - WORLD_MIN_Y;
    if (relY < 0 || relY >= WORLD_HEIGHT) return;
    this.subChunks[relY >> 4].setBlockLight(lx, relY & 15, lz, level);
  }

  private updateHeightColumn(lx: number, lz: number, wy: number, blockId: number): void {
    const hIdx = (lz << 4) | lx;
    const cur = this.heightMap[hIdx];
    if (isBlockOpaque(blockId)) {
      if (wy > cur) this.heightMap[hIdx] = wy;
    } else if (wy === cur) {
      for (let y = wy - 1; y >= WORLD_MIN_Y; y--) {
        if (isBlockOpaque(this.getBlock(lx, y, lz))) {
          this.heightMap[hIdx] = y;
          return;
        }
      }
      this.heightMap[hIdx] = WORLD_MIN_Y;
    }
  }

  public recomputeHeightMapAndLight(): void {
    // 1. Recompute heightmap & vertical sky-light columns
    const skyQueue: number[] = [];
    const blockQueue: number[] = [];

    for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
      this.subChunks[sy].fillLight(0, 0);
    }

    for (let lz = 0; lz < CHUNK_SIZE; lz++) {
      for (let lx = 0; lx < CHUNK_SIZE; lx++) {
        let sky = 15;
        let topOpaque = WORLD_MIN_Y;
        for (let relY = WORLD_HEIGHT - 1; relY >= 0; relY--) {
          const sy = relY >> 4;
          const ly = relY & 15;
          const sub = this.subChunks[sy];
          const id = sub.getBlock(lx, ly, lz);
          const def = getBlockDef(id);

          if (def.opaque) {
            if (topOpaque === WORLD_MIN_Y) {
              topOpaque = relY + WORLD_MIN_Y;
            }
            sky = 0;
          } else if (def.fluid) {
            sky = Math.max(0, sky - 2);
          } else if (id === BlockId.OakLeaves) {
            sky = Math.max(0, sky - 1);
          }

          if (sky > 0) {
            sub.setSkyLight(lx, ly, lz, sky);
            // Only enqueue boundary sky cells that might bleed sideways into caves/overhangs
            if (relY + WORLD_MIN_Y <= topOpaque + 1) {
              skyQueue.push((relY << 8) | (lz << 4) | lx);
            }
          }

          if (def.emissiveLevel > 0) {
            sub.setBlockLight(lx, ly, lz, def.emissiveLevel);
            blockQueue.push((relY << 8) | (lz << 4) | lx);
          }
        }
        this.heightMap[(lz << 4) | lx] = topOpaque;
      }
    }

    // 2. Local intra-chunk BFS propagation for sky overhangs & emissive cave lights
    const dirs = [
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
      [0, 0, 1],
      [0, 0, -1],
    ];

    // Seed sky light near cave entrances where neighboring columns are shaded
    for (let lz = 0; lz < CHUNK_SIZE; lz++) {
      for (let lx = 0; lx < CHUNK_SIZE; lx++) {
        const topY = this.heightMap[(lz << 4) | lx] - WORLD_MIN_Y;
        const maxNeighborTop = Math.max(
          lx > 0 ? this.heightMap[(lz << 4) | (lx - 1)] - WORLD_MIN_Y : topY,
          lx < 15 ? this.heightMap[(lz << 4) | (lx + 1)] - WORLD_MIN_Y : topY,
          lz > 0 ? this.heightMap[((lz - 1) << 4) | lx] - WORLD_MIN_Y : topY,
          lz < 15 ? this.heightMap[((lz + 1) << 4) | lx] - WORLD_MIN_Y : topY,
        );
        for (let relY = Math.max(0, topY + 1); relY <= Math.min(WORLD_HEIGHT - 1, maxNeighborTop); relY++) {
          skyQueue.push((relY << 8) | (lz << 4) | lx);
        }
      }
    }

    let head = 0;
    while (head < skyQueue.length) {
      const packed = skyQueue[head++];
      const lx = packed & 15;
      const lz = (packed >> 4) & 15;
      const relY = packed >> 8;
      const level = this.subChunks[relY >> 4].getSkyLight(lx, relY & 15, lz);
      if (level <= 1) continue;
      const nextLevel = level - 1;
      for (let d = 0; d < 6; d++) {
        const nx = lx + dirs[d][0];
        const ny = relY + dirs[d][1];
        const nz = lz + dirs[d][2];
        if (nx < 0 || nx >= 16 || nz < 0 || nz >= 16 || ny < 0 || ny >= WORLD_HEIGHT) continue;
        const nSub = this.subChunks[ny >> 4];
        const nId = nSub.getBlock(nx, ny & 15, nz);
        if (isBlockOpaque(nId)) continue;
        if (nSub.getSkyLight(nx, ny & 15, nz) < nextLevel) {
          nSub.setSkyLight(nx, ny & 15, nz, nextLevel);
          skyQueue.push((ny << 8) | (nz << 4) | nx);
        }
      }
    }

    head = 0;
    while (head < blockQueue.length) {
      const packed = blockQueue[head++];
      const lx = packed & 15;
      const lz = (packed >> 4) & 15;
      const relY = packed >> 8;
      const level = this.subChunks[relY >> 4].getBlockLight(lx, relY & 15, lz);
      if (level <= 1) continue;
      const nextLevel = level - 1;
      for (let d = 0; d < 6; d++) {
        const nx = lx + dirs[d][0];
        const ny = relY + dirs[d][1];
        const nz = lz + dirs[d][2];
        if (nx < 0 || nx >= 16 || nz < 0 || nz >= 16 || ny < 0 || ny >= WORLD_HEIGHT) continue;
        const nSub = this.subChunks[ny >> 4];
        const nId = nSub.getBlock(nx, ny & 15, nz);
        if (isBlockOpaque(nId)) continue;
        if (nSub.getBlockLight(nx, ny & 15, nz) < nextLevel) {
          nSub.setBlockLight(nx, ny & 15, nz, nextLevel);
          blockQueue.push((ny << 8) | (nz << 4) | nx);
        }
      }
    }

    // Compact uniform all-air high sub-chunks back to uniform sky=15 light for minimal memory
    for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
      const sub = this.subChunks[sy];
      if (sub.isEmpty() && sub.lightData !== null) {
        const first = sub.lightData[0];
        let uniform = true;
        for (let i = 1; i < SUBCHUNK_VOLUME; i++) {
          if (sub.lightData[i] !== first) {
            uniform = false;
            break;
          }
        }
        if (uniform) {
          sub.uniformLight = first;
          sub.lightData = null;
        }
      }
    }
  }

  public serialize(cloneBuffers = true): SerializedChunk {
    return {
      cx: this.cx,
      cz: this.cz,
      heightMap: cloneBuffers ? new Int16Array(this.heightMap) : this.heightMap,
      subChunks: this.subChunks.map((sub) => ({
        palette: sub.palette.slice(),
        bitsPerEntry: sub.bitsPerEntry,
        nonAirCount: sub.nonAirCount,
        data:
          sub.data === null
            ? null
            : cloneBuffers
              ? sub.data instanceof Uint16Array
                ? new Uint16Array(sub.data)
                : new Uint8Array(sub.data)
              : sub.data,
        uniformLight: sub.uniformLight,
        lightData: sub.lightData === null ? null : cloneBuffers ? new Uint8Array(sub.lightData) : sub.lightData,
      })),
    };
  }

  public static deserialize(s: SerializedChunk): Chunk {
    const chunk = new Chunk(s.cx, s.cz);
    chunk.heightMap.set(s.heightMap);
    for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
      const src = s.subChunks[sy];
      const dst = chunk.subChunks[sy];
      dst.palette = src.palette;
      dst.bitsPerEntry = src.bitsPerEntry;
      dst.nonAirCount = src.nonAirCount;
      dst.data = src.data;
      dst.uniformLight = src.uniformLight;
      dst.lightData = src.lightData;
      dst.dirty = false;
    }
    return chunk;
  }

  public collectTransferables(serialized: SerializedChunk): Transferable[] {
    const out: Transferable[] = [serialized.heightMap.buffer];
    for (const sub of serialized.subChunks) {
      if (sub.data) out.push(sub.data.buffer);
      if (sub.lightData) out.push(sub.lightData.buffer);
    }
    return out;
  }
}
