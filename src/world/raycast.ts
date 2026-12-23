import type { RaycastHit } from '../core/types';
import { BlockId, isBlockFluid } from './blocks';

export type BlockGetter = (wx: number, wy: number, wz: number) => number;

/**
 * Exact Amanatides-Woo 3D Digital Differential Analyzer (DDA) voxel raycaster.
 * Finds the first non-air, non-fluid block hit within maxDistance and returns
 * both the hit block coordinates and the exact face normal for block placement.
 */
export function raycastVoxels(
  originX: number,
  originY: number,
  originZ: number,
  dirX: number,
  dirY: number,
  dirZ: number,
  maxDistance: number,
  getBlock: BlockGetter,
): RaycastHit | null {
  const len = Math.hypot(dirX, dirY, dirZ);
  if (len < 1e-8) return null;
  const dx = dirX / len;
  const dy = dirY / len;
  const dz = dirZ / len;

  let x = Math.floor(originX);
  let y = Math.floor(originY);
  let z = Math.floor(originZ);

  const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
  const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
  const stepZ = dz > 0 ? 1 : dz < 0 ? -1 : 0;

  const tDeltaX = stepX !== 0 ? Math.abs(1 / dx) : Number.POSITIVE_INFINITY;
  const tDeltaY = stepY !== 0 ? Math.abs(1 / dy) : Number.POSITIVE_INFINITY;
  const tDeltaZ = stepZ !== 0 ? Math.abs(1 / dz) : Number.POSITIVE_INFINITY;

  let tMaxX =
    stepX > 0
      ? (x + 1 - originX) * tDeltaX
      : stepX < 0
        ? (originX - x) * tDeltaX
        : Number.POSITIVE_INFINITY;
  let tMaxY =
    stepY > 0
      ? (y + 1 - originY) * tDeltaY
      : stepY < 0
        ? (originY - y) * tDeltaY
        : Number.POSITIVE_INFINITY;
  let tMaxZ =
    stepZ > 0
      ? (z + 1 - originZ) * tDeltaZ
      : stepZ < 0
        ? (originZ - z) * tDeltaZ
        : Number.POSITIVE_INFINITY;

  let normalX = 0;
  let normalY = 0;
  let normalZ = 0;
  let t = 0;

  const maxSteps = Math.ceil(maxDistance * 3) + 4;
  for (let i = 0; i < maxSteps; i++) {
    const id = getBlock(x, y, z);
    if (id !== BlockId.Air && !isBlockFluid(id)) {
      return {
        blockX: x,
        blockY: y,
        blockZ: z,
        normalX,
        normalY,
        normalZ,
        placeX: x + normalX,
        placeY: y + normalY,
        placeZ: z + normalZ,
        distance: t,
        blockId: id,
      };
    }

    if (tMaxX < tMaxY) {
      if (tMaxX < tMaxZ) {
        t = tMaxX;
        if (t > maxDistance) break;
        x += stepX;
        tMaxX += tDeltaX;
        normalX = -stepX;
        normalY = 0;
        normalZ = 0;
      } else {
        t = tMaxZ;
        if (t > maxDistance) break;
        z += stepZ;
        tMaxZ += tDeltaZ;
        normalX = 0;
        normalY = 0;
        normalZ = -stepZ;
      }
    } else if (tMaxY < tMaxZ) {
      t = tMaxY;
      if (t > maxDistance) break;
      y += stepY;
      tMaxY += tDeltaY;
      normalX = 0;
      normalY = -stepY;
      normalZ = 0;
    } else {
      t = tMaxZ;
      if (t > maxDistance) break;
      z += stepZ;
      tMaxZ += tDeltaZ;
      normalX = 0;
      normalY = 0;
      normalZ = -stepZ;
    }
  }

  return null;
}
