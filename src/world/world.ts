import { floorDiv, floorMod } from '../core/math';
import {
  CHUNK_SIZE,
  SUBCHUNK_COUNT,
  SUBCHUNK_SIZE,
  WORLD_HEIGHT,
  WORLD_MIN_Y,
  type PointLightData,
  type SubChunkMeshPayload,
} from '../core/types';
import { PADDED_VOLUME, greedyMeshSubChunk, paddedIndex } from '../meshing/greedyMesher';
import { ChunkWorkerPool } from '../workers/workerPool';
import { BlockId, getBlockDef } from './blocks';
import { Chunk } from './chunk';

export interface WorldCallbacks {
  onSubChunkMeshReady: (mesh: SubChunkMeshPayload) => void;
  onChunkUnloaded: (cx: number, cz: number) => void;
}

export class VoxelWorld {
  public readonly seed: number;
  private readonly chunks = new Map<string, Chunk>();
  private readonly generating = new Set<string>();
  private readonly meshingSubChunks = new Set<string>();
  private readonly emissiveBlocks = new Map<string, PointLightData>();
  private readonly pool: ChunkWorkerPool;
  private readonly callbacks: WorldCallbacks;

  private renderDistance = 7;
  private lastCenterCx = Number.NaN;
  private lastCenterCz = Number.NaN;

  constructor(seed: number, callbacks: WorldCallbacks, workerCount?: number) {
    this.seed = seed;
    this.callbacks = callbacks;
    this.pool = new ChunkWorkerPool(workerCount);
  }

  public get loadedChunkCount(): number {
    return this.chunks.size;
  }

  public get activeWorkerCount(): number {
    return this.pool.activeWorkers;
  }

  public setRenderDistance(distance: number): void {
    const clamped = Math.max(2, Math.min(14, Math.round(distance)));
    if (clamped !== this.renderDistance) {
      this.renderDistance = clamped;
      this.lastCenterCx = Number.NaN;
      this.lastCenterCz = Number.NaN;
    }
  }

  public getRenderDistance(): number {
    return this.renderDistance;
  }

  public getChunk(cx: number, cz: number): Chunk | undefined {
    return this.chunks.get(Chunk.key(cx, cz));
  }

  public getBlock(wx: number, wy: number, wz: number): number {
    if (wy < WORLD_MIN_Y || wy >= WORLD_MIN_Y + WORLD_HEIGHT) return BlockId.Air;
    const cx = floorDiv(wx, CHUNK_SIZE);
    const cz = floorDiv(wz, CHUNK_SIZE);
    const chunk = this.chunks.get(Chunk.key(cx, cz));
    if (!chunk) return BlockId.Air;
    return chunk.getBlock(floorMod(wx, CHUNK_SIZE), wy, floorMod(wz, CHUNK_SIZE));
  }

  public getPackedLight(wx: number, wy: number, wz: number): number {
    if (wy < WORLD_MIN_Y) return 0x00;
    if (wy >= WORLD_MIN_Y + WORLD_HEIGHT) return 0xf0;
    const cx = floorDiv(wx, CHUNK_SIZE);
    const cz = floorDiv(wz, CHUNK_SIZE);
    const chunk = this.chunks.get(Chunk.key(cx, cz));
    if (!chunk) return 0xf0;
    return chunk.getPackedLight(floorMod(wx, CHUNK_SIZE), wy, floorMod(wz, CHUNK_SIZE));
  }

  public getSurfaceY(wx: number, wz: number): number | null {
    const cx = floorDiv(wx, CHUNK_SIZE);
    const cz = floorDiv(wz, CHUNK_SIZE);
    const chunk = this.chunks.get(Chunk.key(cx, cz));
    if (!chunk) return null;
    const lx = floorMod(wx, CHUNK_SIZE);
    const lz = floorMod(wz, CHUNK_SIZE);
    return chunk.heightMap[(lz << 4) | lx];
  }

  /**
   * Edits a voxel in world coordinates, updates local lighting + emissive registry,
   * and immediately rebuilds affected sub-chunk meshes (zero-latency feedback).
   */
  public setBlock(wx: number, wy: number, wz: number, blockId: number): boolean {
    if (wy < WORLD_MIN_Y || wy >= WORLD_MIN_Y + WORLD_HEIGHT) return false;
    const cx = floorDiv(wx, CHUNK_SIZE);
    const cz = floorDiv(wz, CHUNK_SIZE);
    const chunk = this.chunks.get(Chunk.key(cx, cz));
    if (!chunk) return false;

    const lx = floorMod(wx, CHUNK_SIZE);
    const lz = floorMod(wz, CHUNK_SIZE);
    const prevId = chunk.getBlock(lx, wy, lz);
    if (prevId === blockId) return false;

    chunk.setBlock(lx, wy, lz, blockId);
    chunk.recomputeHeightMapAndLight();

    // Update dynamic point light registry for emissives
    const key = `${wx},${wy},${wz}`;
    const def = getBlockDef(blockId);
    if (def.emissiveLevel > 0) {
      this.emissiveBlocks.set(key, {
        x: wx + 0.5,
        y: wy + 0.5,
        z: wz + 0.5,
        radius: 13.0,
        r: def.emissiveColor[0],
        g: def.emissiveColor[1],
        b: def.emissiveColor[2],
        intensity: 2.25,
      });
    } else {
      this.emissiveBlocks.delete(key);
    }

    // Immediately mesh touched sub-chunk + neighboring sub-chunks if light/border changed
    const relY = wy - WORLD_MIN_Y;
    const sy = relY >> 4;
    const ly = relY & 15;

    const rebuildSet = new Map<string, { cx: number; cz: number; sy: number }>();
    const enqueueRebuild = (rcx: number, rcz: number, rsy: number) => {
      if (rsy < 0 || rsy >= SUBCHUNK_COUNT) return;
      if (!this.chunks.has(Chunk.key(rcx, rcz))) return;
      rebuildSet.set(`${rcx},${rcz},${rsy}`, { cx: rcx, cz: rcz, sy: rsy });
    };

    // Vertical column sub-chunks that may change sky light below an edited block
    const minSy = Math.max(0, sy - 2);
    const maxSy = Math.min(SUBCHUNK_COUNT - 1, sy + 1);
    for (let y = minSy; y <= maxSy; y++) {
      enqueueRebuild(cx, cz, y);
    }
    if (lx === 0) enqueueRebuild(cx - 1, cz, sy);
    if (lx === CHUNK_SIZE - 1) enqueueRebuild(cx + 1, cz, sy);
    if (lz === 0) enqueueRebuild(cx, cz - 1, sy);
    if (lz === CHUNK_SIZE - 1) enqueueRebuild(cx, cz + 1, sy);
    if (ly === 0) enqueueRebuild(cx, cz, sy - 1);
    if (ly === SUBCHUNK_SIZE - 1) enqueueRebuild(cx, cz, sy + 1);

    for (const item of rebuildSet.values()) {
      this.meshSubChunkImmediate(item.cx, item.cz, item.sy);
    }

    return true;
  }

  /**
   * Streams chunks around the player, schedules parallel worker generation & meshing,
   * and unloads chunks beyond renderDistance + 2.
   */
  public updateStreaming(playerX: number, playerZ: number): void {
    const centerCx = floorDiv(Math.floor(playerX), CHUNK_SIZE);
    const centerCz = floorDiv(Math.floor(playerZ), CHUNK_SIZE);

    if (centerCx !== this.lastCenterCx || centerCz !== this.lastCenterCz) {
      this.lastCenterCx = centerCx;
      this.lastCenterCz = centerCz;

      const unloadRadius = this.renderDistance + 2;
      for (const [key, chunk] of this.chunks.entries()) {
        const dx = chunk.cx - centerCx;
        const dz = chunk.cz - centerCz;
        if (dx * dx + dz * dz > unloadRadius * unloadRadius) {
          this.chunks.delete(key);
          this.removeEmissivesInChunk(chunk.cx, chunk.cz);
          this.callbacks.onChunkUnloaded(chunk.cx, chunk.cz);
        }
      }

      // Queue missing chunks in circular order around player
      const targets: Array<{ cx: number; cz: number; distSq: number }> = [];
      const r = this.renderDistance;
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          const distSq = dx * dx + dz * dz;
          if (distSq > r * r + 1) continue;
          const cx = centerCx + dx;
          const cz = centerCz + dz;
          const key = Chunk.key(cx, cz);
          if (!this.chunks.has(key) && !this.generating.has(key)) {
            targets.push({ cx, cz, distSq });
          }
        }
      }
      targets.sort((a, b) => a.distSq - b.distSq);

      for (const t of targets) {
        this.requestGenerateChunk(t.cx, t.cz, t.distSq);
      }
    }

    // Dispatch pending dirty sub-chunk meshes (throttled per frame to keep main thread smooth)
    let dispatched = 0;
    const maxDispatchPerFrame = 10;
    if (this.pool.queuedJobs < 24) {
      for (const chunk of this.chunks.values()) {
        if (dispatched >= maxDispatchPerFrame) break;
        const dx = chunk.cx - centerCx;
        const dz = chunk.cz - centerCz;
        const distSq = dx * dx + dz * dz;

        for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
          if (dispatched >= maxDispatchPerFrame) break;
          const sub = chunk.subChunks[sy];
          if (!sub.dirty) continue;
          if (sub.isEmpty()) {
            sub.dirty = false;
            continue;
          }
          const subKey = `${chunk.cx},${chunk.cz},${sy}`;
          if (this.meshingSubChunks.has(subKey)) continue;

          sub.dirty = false;
          this.requestMeshSubChunk(chunk.cx, chunk.cz, sy, distSq);
          dispatched++;
        }
      }
    }
  }

  public getNearestPointLights(
    camX: number,
    camY: number,
    camZ: number,
    maxCount: number,
  ): PointLightData[] {
    if (maxCount <= 0 || this.emissiveBlocks.size === 0) return [];
    const list: Array<{ light: PointLightData; distSq: number }> = [];
    for (const light of this.emissiveBlocks.values()) {
      const dx = light.x - camX;
      const dy = light.y - camY;
      const dz = light.z - camZ;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq <= 48 * 48) {
        list.push({ light, distSq });
      }
    }
    list.sort((a, b) => a.distSq - b.distSq);
    return list.slice(0, maxCount).map((e) => e.light);
  }

  private requestGenerateChunk(cx: number, cz: number, priority: number): void {
    const key = Chunk.key(cx, cz);
    this.generating.add(key);

    this.pool
      .generateChunk(cx, cz, this.seed, priority)
      .then((serialized) => {
        this.generating.delete(key);
        const chunk = Chunk.deserialize(serialized);

        // If player moved far away while generating, discard cleanly
        if (!Number.isNaN(this.lastCenterCx)) {
          const dx = cx - this.lastCenterCx;
          const dz = cz - this.lastCenterCz;
          const maxR = this.renderDistance + 2;
          if (dx * dx + dz * dz > maxR * maxR) return;
        }

        this.chunks.set(key, chunk);
        this.scanChunkEmissives(chunk);

        // Mark this chunk's non-empty sub-chunks dirty + mark 4 neighbor chunks dirty at shared edges
        for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
          if (!chunk.subChunks[sy].isEmpty()) {
            chunk.subChunks[sy].dirty = true;
          }
        }
        const neighbors = [
          [cx - 1, cz],
          [cx + 1, cz],
          [cx, cz - 1],
          [cx, cz + 1],
        ];
        for (const [ncx, ncz] of neighbors) {
          const nChunk = this.chunks.get(Chunk.key(ncx, ncz));
          if (!nChunk) continue;
          for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
            if (!nChunk.subChunks[sy].isEmpty()) {
              nChunk.subChunks[sy].dirty = true;
            }
          }
        }
      })
      .catch(() => {
        this.generating.delete(key);
      });
  }

  private scanChunkEmissives(chunk: Chunk): void {
    const baseX = chunk.cx * CHUNK_SIZE;
    const baseZ = chunk.cz * CHUNK_SIZE;
    for (let sy = 0; sy < SUBCHUNK_COUNT; sy++) {
      const sub = chunk.subChunks[sy];
      if (sub.isEmpty()) continue;
      let hasEmissive = false;
      for (const blockId of sub.palette) {
        if (getBlockDef(blockId).emissiveLevel > 0) {
          hasEmissive = true;
          break;
        }
      }
      if (!hasEmissive) continue;

      const baseY = WORLD_MIN_Y + sy * SUBCHUNK_SIZE;
      for (let ly = 0; ly < SUBCHUNK_SIZE; ly++) {
        for (let lz = 0; lz < CHUNK_SIZE; lz++) {
          for (let lx = 0; lx < CHUNK_SIZE; lx++) {
            const id = sub.getBlock(lx, ly, lz);
            const def = getBlockDef(id);
            if (def.emissiveLevel > 0) {
              const wx = baseX + lx;
              const wy = baseY + ly;
              const wz = baseZ + lz;
              this.emissiveBlocks.set(`${wx},${wy},${wz}`, {
                x: wx + 0.5,
                y: wy + 0.5,
                z: wz + 0.5,
                radius: 13.0,
                r: def.emissiveColor[0],
                g: def.emissiveColor[1],
                b: def.emissiveColor[2],
                intensity: 2.25,
              });
            }
          }
        }
      }
    }
  }

  private removeEmissivesInChunk(cx: number, cz: number): void {
    const minX = cx * CHUNK_SIZE;
    const maxX = minX + CHUNK_SIZE;
    const minZ = cz * CHUNK_SIZE;
    const maxZ = minZ + CHUNK_SIZE;
    for (const [key, light] of this.emissiveBlocks.entries()) {
      if (light.x >= minX && light.x < maxX && light.z >= minZ && light.z < maxZ) {
        this.emissiveBlocks.delete(key);
      }
    }
  }

  private extractPaddedSubChunk(
    cx: number,
    cz: number,
    sy: number,
  ): { blocks: Uint16Array; lights: Uint8Array } | null {
    const chunk = this.chunks.get(Chunk.key(cx, cz));
    if (!chunk) return null;

    const blocks = new Uint16Array(PADDED_VOLUME);
    const lights = new Uint8Array(PADDED_VOLUME);
    lights.fill(0xf0);

    const baseX = cx * CHUNK_SIZE;
    const baseY = WORLD_MIN_Y + sy * SUBCHUNK_SIZE;
    const baseZ = cz * CHUNK_SIZE;

    // Fast path for interior 16x16x16
    const sub = chunk.subChunks[sy];
    const tmpBlocks = new Uint16Array(4096);
    const tmpLights = new Uint8Array(4096);
    sub.unpackBlocks(tmpBlocks);
    sub.unpackLight(tmpLights);

    for (let ly = 0; ly < SUBCHUNK_SIZE; ly++) {
      for (let lz = 0; lz < SUBCHUNK_SIZE; lz++) {
        const srcRow = (ly << 8) | (lz << 4);
        const dstRow = paddedIndex(1, ly + 1, lz + 1);
        for (let lx = 0; lx < SUBCHUNK_SIZE; lx++) {
          blocks[dstRow + lx] = tmpBlocks[srcRow + lx];
          lights[dstRow + lx] = tmpLights[srcRow + lx];
        }
      }
    }

    // Fill 1-voxel outer padding shell from neighbors
    for (let py = 0; py < 18; py++) {
      const wy = baseY + py - 1;
      for (let pz = 0; pz < 18; pz++) {
        const wz = baseZ + pz - 1;
        for (let px = 0; px < 18; px++) {
          if (px >= 1 && px <= 16 && py >= 1 && py <= 16 && pz >= 1 && pz <= 16) continue;
          const wx = baseX + px - 1;
          const idx = paddedIndex(px, py, pz);
          blocks[idx] = this.getBlock(wx, wy, wz);
          lights[idx] = this.getPackedLight(wx, wy, wz);
        }
      }
    }

    return { blocks, lights };
  }

  private requestMeshSubChunk(cx: number, cz: number, sy: number, priority: number): void {
    const extracted = this.extractPaddedSubChunk(cx, cz, sy);
    if (!extracted) return;

    const subKey = `${cx},${cz},${sy}`;
    this.meshingSubChunks.add(subKey);

    this.pool
      .meshSubChunk(cx, cz, sy, extracted.blocks, extracted.lights, priority)
      .then((mesh) => {
        this.meshingSubChunks.delete(subKey);
        if (!this.chunks.has(Chunk.key(cx, cz))) return;
        this.callbacks.onSubChunkMeshReady(mesh);
      })
      .catch(() => {
        this.meshingSubChunks.delete(subKey);
      });
  }

  private meshSubChunkImmediate(cx: number, cz: number, sy: number): void {
    const extracted = this.extractPaddedSubChunk(cx, cz, sy);
    if (!extracted) return;
    const mesh = greedyMeshSubChunk(cx, cz, sy, extracted.blocks, extracted.lights);
    this.callbacks.onSubChunkMeshReady(mesh);
  }

  public dispose(): void {
    this.pool.dispose();
    this.chunks.clear();
    this.emissiveBlocks.clear();
  }
}
