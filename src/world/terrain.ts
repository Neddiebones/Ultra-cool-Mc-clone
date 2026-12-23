import { fbm2D, fbm3D, hash2i, hash3i, smoothstep } from '../core/math';
import { CHUNK_SIZE, SEA_LEVEL, WORLD_MIN_Y } from '../core/types';
import { BlockId } from './blocks';
import { Chunk } from './chunk';

/**
 * Deterministic Phase 1 terrain generator.
 * Produces varied hills, coastal beaches, alpine peaks, terracotta mesas,
 * 3D carved caves, ore veins, trees, and water basins across 16x16x384 chunks.
 * (Phase 4 will expand this into the full 18+ biome & structure generator.)
 */
export function generateStarterChunk(cx: number, cz: number, seed = 42069): Chunk {
  const chunk = new Chunk(cx, cz);
  const baseX = cx * CHUNK_SIZE;
  const baseZ = cz * CHUNK_SIZE;

  const surfaceHeights = new Int16Array(CHUNK_SIZE * CHUNK_SIZE);
  const dryFlags = new Uint8Array(CHUNK_SIZE * CHUNK_SIZE);

  for (let lz = 0; lz < CHUNK_SIZE; lz++) {
    const wz = baseZ + lz;
    for (let lx = 0; lx < CHUNK_SIZE; lx++) {
      const wx = baseX + lx;

      // Continentalness + rolling hills + dramatic peaks
      const continental = fbm2D(wx * 0.0045, wz * 0.0045, 4, seed);
      const erosion = fbm2D(wx * 0.011, wz * 0.011, 3, seed + 701);
      const ridgeRaw = 1 - Math.abs(fbm2D(wx * 0.0085, wz * 0.0085, 3, seed + 1409));
      const ridge = ridgeRaw * ridgeRaw;
      const humidity = fbm2D(wx * 0.0035, wz * 0.0035, 3, seed + 2903);

      // Keep spawn area (near 0,0) scenic and above sea level with nearby shoreline & cliffside
      const spawnDist = Math.hypot(wx, wz);
      const spawnLift = smoothstep(85, 12, spawnDist) * 10;

      const baseElevation =
        SEA_LEVEL +
        continental * 26 +
        erosion * 11 +
        Math.max(0, ridge - 0.35) * 44 * smoothstep(-0.2, 0.55, continental) +
        spawnLift;

      const surfaceY = Math.max(WORLD_MIN_Y + 8, Math.min(240, Math.floor(baseElevation)));
      surfaceHeights[(lz << 4) | lx] = surfaceY;
      dryFlags[(lz << 4) | lx] = humidity < -0.22 ? 1 : 0;

      const isDry = dryFlags[(lz << 4) | lx] === 1;
      const isBeach = surfaceY <= SEA_LEVEL + 2 && surfaceY >= SEA_LEVEL - 4;
      const isSnowPeak = surfaceY >= 102;

      // Bedrock floor
      const bedrockTop = WORLD_MIN_Y + 1 + Math.floor(hash2i(wx, wz, seed + 55) * 4);
      for (let wy = WORLD_MIN_Y; wy <= bedrockTop; wy++) {
        chunk.setBlock(lx, wy, lz, BlockId.Bedrock);
      }

      // Fill solid terrain column with strata, ores & 3D carved caves
      for (let wy = bedrockTop + 1; wy <= surfaceY; wy++) {
        // 3D cave carving (spaghetti/cheese tunnels below surface, opening occasional cave mouths)
        if (wy < surfaceY - 1 && wy > WORLD_MIN_Y + 6) {
          const caveNoiseA = fbm3D(wx * 0.042, wy * 0.055, wz * 0.042, 2, seed + 4099);
          const caveNoiseB = fbm3D(wx * 0.042, wy * 0.055, wz * 0.042, 2, seed + 7919);
          const tunnel = caveNoiseA * caveNoiseA + caveNoiseB * caveNoiseB;
          const isUnderwater = surfaceY < SEA_LEVEL + 1;
          const caveThreshold = isUnderwater ? 0.011 : 0.022;
          if (tunnel < caveThreshold && wy < 90) {
            if (wy < WORLD_MIN_Y + 12) {
              chunk.setBlock(lx, wy, lz, BlockId.Water);
            }
            continue;
          }
        }

        const depth = surfaceY - wy;
        let block = wy < 0 ? BlockId.Deepslate : BlockId.Stone;

        if (depth === 0) {
          if (surfaceY < SEA_LEVEL - 1) {
            block = BlockId.Sand;
          } else if (isSnowPeak) {
            block = BlockId.Snow;
          } else if (isDry) {
            block = surfaceY > SEA_LEVEL + 14 ? BlockId.Terracotta : BlockId.Sand;
          } else if (isBeach) {
            block = BlockId.Sand;
          } else {
            block = BlockId.Grass;
          }
        } else if (depth <= 3) {
          if (isDry) {
            block = surfaceY > SEA_LEVEL + 14 ? BlockId.Terracotta : BlockId.Sandstone;
          } else if (isBeach || surfaceY < SEA_LEVEL) {
            block = depth === 1 ? BlockId.Sand : BlockId.Sandstone;
          } else if (isSnowPeak) {
            block = depth === 1 ? BlockId.Snow : BlockId.Stone;
          } else {
            block = BlockId.Dirt;
          }
        } else {
          // Depth-stratified ores inside stone/deepslate
          const oreRoll = hash3i(wx, wy, wz, seed + 9973);
          if (wy < 16 && oreRoll > 0.992) {
            block = BlockId.GoldOre;
          } else if (wy < 48 && oreRoll > 0.985) {
            block = BlockId.IronOre;
          } else if (wy < 84 && oreRoll > 0.978) {
            block = BlockId.CoalOre;
          }
        }

        chunk.setBlock(lx, wy, lz, block);
      }

      // Fill ocean/lake water up to SEA_LEVEL
      if (surfaceY < SEA_LEVEL) {
        for (let wy = surfaceY + 1; wy <= SEA_LEVEL; wy++) {
          chunk.setBlock(lx, wy, lz, BlockId.Water);
        }
      }
    }
  }

  // Deterministic Oak Trees (kept cleanly inside chunk bounds lx/lz in [2..13] for Phase 1 seam safety)
  for (let lz = 2; lz <= CHUNK_SIZE - 3; lz++) {
    const wz = baseZ + lz;
    for (let lx = 2; lx <= CHUNK_SIZE - 3; lx++) {
      const wx = baseX + lx;
      const surfaceY = surfaceHeights[(lz << 4) | lx];
      if (dryFlags[(lz << 4) | lx] === 1) continue;
      if (surfaceY <= SEA_LEVEL + 3 || surfaceY >= 96) continue;
      if (chunk.getBlock(lx, surfaceY, lz) !== BlockId.Grass) continue;

      // Clear small landing around world origin spawn
      if (Math.hypot(wx, wz) < 7) continue;

      const forestDensity = fbm2D(wx * 0.025, wz * 0.025, 2, seed + 5511);
      const treeChance = forestDensity > 0.0 ? 0.024 : 0.008;
      if (hash2i(wx, wz, seed + 8821) > treeChance) continue;

      // Check local spacing
      let clear = true;
      for (let dz = -2; dz <= 2 && clear; dz++) {
        for (let dx = -2; dx <= 2; dx++) {
          if (chunk.getBlock(lx + dx, surfaceY + 1, lz + dz) === BlockId.OakLog) {
            clear = false;
            break;
          }
        }
      }
      if (!clear) continue;

      const trunkHeight = 4 + Math.floor(hash2i(wx + 19, wz - 7, seed + 331) * 3);
      for (let y = 1; y <= trunkHeight; y++) {
        chunk.setBlock(lx, surfaceY + y, lz, BlockId.OakLog);
      }

      const canopyBase = surfaceY + trunkHeight - 2;
      for (let dy = 0; dy <= 3; dy++) {
        const radius = dy === 3 ? 1 : 2;
        for (let dz = -radius; dz <= radius; dz++) {
          for (let dx = -radius; dx <= radius; dx++) {
            if (Math.abs(dx) === radius && Math.abs(dz) === radius && (dy === 3 || hash3i(wx + dx, canopyBase + dy, wz + dz, seed) > 0.45)) {
              continue;
            }
            const tx = lx + dx;
            const tz = lz + dz;
            const ty = canopyBase + dy;
            if (tx < 0 || tx >= CHUNK_SIZE || tz < 0 || tz >= CHUNK_SIZE) continue;
            if (chunk.getBlock(tx, ty, tz) === BlockId.Air) {
              chunk.setBlock(tx, ty, tz, BlockId.OakLeaves);
            }
          }
        }
      }
    }
  }

  // Place a scenic starter lantern beacon near spawn (cx=0, cz=0) to immediately showcase dynamic emissive lighting
  if (cx === 0 && cz === 0) {
    const px = 4;
    const pz = 4;
    const sy = surfaceHeights[(pz << 4) | px];
    if (sy > SEA_LEVEL) {
      chunk.setBlock(px, sy + 1, pz, BlockId.Cobblestone);
      chunk.setBlock(px, sy + 2, pz, BlockId.OakLog);
      chunk.setBlock(px, sy + 3, pz, BlockId.GlowLantern);
      // Small copper + stone landmark accent nearby
      const sy2 = surfaceHeights[((pz + 2) << 4) | (px + 2)];
      if (sy2 > SEA_LEVEL) {
        chunk.setBlock(px + 2, sy2 + 1, pz + 2, BlockId.CopperBlock);
      }
    }
  }

  for (let sy = 0; sy < chunk.subChunks.length; sy++) {
    chunk.subChunks[sy].compact();
  }
  chunk.recomputeHeightMapAndLight();

  return chunk;
}
