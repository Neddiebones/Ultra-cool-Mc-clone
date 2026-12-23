import { describe, expect, it } from 'vitest';
import {
  Frustum,
  mat4FromYawPitch,
  mat4Multiply,
  mat4PerspectiveNegOneToOne,
  mat4PerspectiveZeroToOne,
} from '../src/core/math';
import { PlayerController } from '../src/physics/player';
import { BlockId } from '../src/world/blocks';
import { raycastVoxels } from '../src/world/raycast';

describe('DDA Raycast, Frustum Culling & Player AABB Physics', () => {
  it('hits the exact voxel face and computes placement normal via 3D DDA', () => {
    const getBlock = (x: number, y: number, z: number) =>
      x === 3 && y === 1 && z === 0 ? BlockId.Stone : BlockId.Air;

    const hit = raycastVoxels(0.5, 1.5, 0.5, 1, 0, 0, 6, getBlock);
    expect(hit).not.toBeNull();
    expect(hit?.blockX).toBe(3);
    expect(hit?.blockY).toBe(1);
    expect(hit?.blockZ).toBe(0);
    expect(hit?.normalX).toBe(-1);
    expect(hit?.placeX).toBe(2);
    expect(hit?.placeY).toBe(1);
    expect(hit?.placeZ).toBe(0);
  });

  it('ignores water blocks during solid-block raycasting', () => {
    const getBlock = (x: number, y: number, z: number) => {
      if (x === 2 && y === 0 && z === 0) return BlockId.Water;
      if (x === 4 && y === 0 && z === 0) return BlockId.Sand;
      return BlockId.Air;
    };
    const hit = raycastVoxels(0.5, 0.5, 0.5, 1, 0, 0, 6, getBlock);
    expect(hit?.blockX).toBe(4);
    expect(hit?.blockId).toBe(BlockId.Sand);
  });

  it('extracts accurate frustum planes for both WebGPU [0,1] and WebGL2 [-1,1] depth conventions', () => {
    const view = mat4FromYawPitch(0, 10, 0, 0, 0); // Looking down -Z
    for (const zeroToOne of [true, false]) {
      const proj = zeroToOne
        ? mat4PerspectiveZeroToOne(Math.PI / 3, 16 / 9, 0.1, 200)
        : mat4PerspectiveNegOneToOne(Math.PI / 3, 16 / 9, 0.1, 200);
      const vp = mat4Multiply(proj, view);
      const frustum = new Frustum();
      frustum.extractFromViewProjection(vp, zeroToOne);

      // Box directly in front of camera at z in [-20, -10]
      expect(frustum.intersectsAABB(-2, 8, -20, 2, 12, -10)).toBe(true);
      // Box strictly behind camera at z in [10, 20]
      expect(frustum.intersectsAABB(-2, 8, 10, 2, 12, 20)).toBe(false);
    }
  });

  it('lands player cleanly on solid ground and resolves horizontal wall collision', () => {
    const player = new PlayerController();
    player.x = 0.5;
    player.y = 12.0;
    player.z = 0.5;
    player.yaw = 0;

    // Flat floor at y = 9 (top surface at y = 10) + wall at z = -2
    const getBlock = (_x: number, y: number, z: number) => {
      if (y <= 9) return BlockId.Stone;
      if (z === -2 && y <= 13) return BlockId.Stone;
      return BlockId.Air;
    };

    // Simulate gravity drop until grounded
    for (let i = 0; i < 60; i++) {
      player.update(1 / 60, { forward: 0, strafe: 0, jump: false, crouch: false, sprint: false }, getBlock);
    }
    expect(player.onGround).toBe(true);
    expect(player.y).toBeCloseTo(10, 3);

    // Walk forward (-Z) into wall at z = -2 (wall spans [-2, -1])
    for (let i = 0; i < 60; i++) {
      player.update(1 / 60, { forward: 1, strafe: 0, jump: false, crouch: false, sprint: false }, getBlock);
    }
    expect(player.z).toBeGreaterThanOrEqual(-1 + player.halfWidth - 1e-3);
  });
});
