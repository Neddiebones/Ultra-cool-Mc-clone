import { clamp } from '../core/math';
import type { AABB } from '../core/types';
import { isBlockFluid, isBlockSolid } from '../world/blocks';
import type { BlockGetter } from '../world/raycast';

export interface PlayerMoveInput {
  forward: number; // -1..1
  strafe: number;  // -1..1
  jump: boolean;
  crouch: boolean;
  sprint: boolean;
}

export class PlayerController {
  // Feet-center world coordinates
  public x = 0.5;
  public y = 82;
  public z = 0.5;

  public vx = 0;
  public vy = 0;
  public vz = 0;

  public yaw = -2.35; // Facing (+X, +Z) toward spawn lantern landmark, copper block & coastline
  public pitch = -0.1;

  public readonly halfWidth = 0.3;
  public readonly height = 1.8;
  public readonly standingEyeHeight = 1.62;
  public readonly crouchEyeHeight = 1.32;

  public onGround = false;
  public inWater = false;
  public eyeUnderwater = false;
  public flying = false;
  public crouching = false;
  public sprinting = false;

  public bobPhase = 0;
  public bobAmp = 0;

  public get eyeX(): number {
    return this.x;
  }

  public get eyeY(): number {
    return this.y + (this.crouching ? this.crouchEyeHeight : this.standingEyeHeight);
  }

  public get eyeZ(): number {
    return this.z;
  }

  public getAABB(): AABB {
    return {
      minX: this.x - this.halfWidth,
      minY: this.y,
      minZ: this.z - this.halfWidth,
      maxX: this.x + this.halfWidth,
      maxY: this.y + this.height,
      maxZ: this.z + this.halfWidth,
    };
  }

  public intersectsBlock(bx: number, by: number, bz: number): boolean {
    const a = this.getAABB();
    return (
      a.minX < bx + 1 &&
      a.maxX > bx &&
      a.minY < by + 1 &&
      a.maxY > by &&
      a.minZ < bz + 1 &&
      a.maxZ > bz
    );
  }

  public rotateLook(deltaYaw: number, deltaPitch: number): void {
    this.yaw -= deltaYaw;
    this.pitch = clamp(this.pitch - deltaPitch, -Math.PI * 0.492, Math.PI * 0.492);
  }

  public update(dt: number, input: PlayerMoveInput, getBlock: BlockGetter): void {
    const stepDt = clamp(dt, 0, 0.05);
    this.crouching = input.crouch && !this.flying;

    // Detect fluid immersion at torso and eye height
    const feetBlock = getBlock(Math.floor(this.x), Math.floor(this.y + 0.25), Math.floor(this.z));
    const eyeBlock = getBlock(Math.floor(this.x), Math.floor(this.eyeY), Math.floor(this.z));
    this.inWater = isBlockFluid(feetBlock) || isBlockFluid(eyeBlock);
    this.eyeUnderwater = isBlockFluid(eyeBlock);

    // Horizontal movement wish vector from camera yaw
    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);
    let wishX = -sinY * input.forward + cosY * input.strafe;
    let wishZ = -cosY * input.forward - sinY * input.strafe;
    const wishLen = Math.hypot(wishX, wishZ);
    if (wishLen > 1e-4) {
      const scale = Math.min(1, wishLen) / wishLen;
      wishX *= scale;
      wishZ *= scale;
    }

    this.sprinting = input.sprint && input.forward > 0.25 && !this.crouching;

    const baseSpeed = this.flying
      ? this.sprinting
        ? 18.0
        : 10.5
      : this.inWater
        ? 3.4
        : this.crouching
          ? 2.45
          : this.sprinting
            ? 7.35
            : 4.8;

    const accel = this.flying ? 14.0 : this.onGround ? 18.0 : this.inWater ? 8.0 : 5.5;
    const blend = clamp(accel * stepDt, 0, 1);
    this.vx += (wishX * baseSpeed - this.vx) * blend;
    this.vz += (wishZ * baseSpeed - this.vz) * blend;

    if (this.flying) {
      const vertWish = (input.jump ? 1 : 0) - (input.crouch ? 1 : 0);
      const vertSpeed = this.sprinting ? 13.0 : 8.5;
      this.vy += (vertWish * vertSpeed - this.vy) * clamp(12 * stepDt, 0, 1);
      this.onGround = false;
    } else if (this.inWater) {
      // Gentle buoyancy & swim ascent
      if (input.jump) {
        this.vy = Math.min(4.6, this.vy + 18.0 * stepDt);
      } else if (input.crouch) {
        this.vy = Math.max(-4.5, this.vy - 16.0 * stepDt);
      } else {
        this.vy = Math.max(-2.6, this.vy - 5.2 * stepDt);
      }
      this.vy *= Math.pow(0.25, stepDt);
    } else {
      // Crisp sandbox gravity & jumping
      this.vy -= 28.0 * stepDt;
      if (this.vy < -48.0) this.vy = -48.0;

      if (this.onGround && input.jump) {
        this.vy = 9.0;
        this.onGround = false;
      }
    }

    // Axis-separated swept AABB collision resolution
    this.moveAxis('x', this.vx * stepDt, getBlock);
    this.moveAxis('z', this.vz * stepDt, getBlock);
    this.moveAxis('y', this.vy * stepDt, getBlock);

    // Walking head/hand bob
    const horizSpeed = Math.hypot(this.vx, this.vz);
    if (this.onGround && horizSpeed > 0.25) {
      this.bobPhase += stepDt * (this.sprinting ? 11.5 : 8.5);
      this.bobAmp += (clamp(horizSpeed / 6.0, 0, 1) - this.bobAmp) * clamp(stepDt * 10, 0, 1);
    } else {
      this.bobAmp *= Math.pow(0.02, stepDt);
    }
  }

  private moveAxis(axis: 'x' | 'y' | 'z', delta: number, getBlock: BlockGetter): void {
    if (Math.abs(delta) < 1e-7) return;

    const eps = 1e-4;
    if (axis === 'x') this.x += delta;
    else if (axis === 'y') this.y += delta;
    else this.z += delta;

    const minX = Math.floor(this.x - this.halfWidth + eps);
    const maxX = Math.floor(this.x + this.halfWidth - eps);
    const minY = Math.floor(this.y + eps);
    const maxY = Math.floor(this.y + this.height - eps);
    const minZ = Math.floor(this.z - this.halfWidth + eps);
    const maxZ = Math.floor(this.z + this.halfWidth - eps);

    if (axis === 'y') {
      this.onGround = false;
    }

    for (let by = minY; by <= maxY; by++) {
      for (let bz = minZ; bz <= maxZ; bz++) {
        for (let bx = minX; bx <= maxX; bx++) {
          if (!isBlockSolid(getBlock(bx, by, bz))) continue;

          if (axis === 'x') {
            if (delta > 0) this.x = bx - this.halfWidth - eps;
            else this.x = bx + 1 + this.halfWidth + eps;
            this.vx = 0;
            return;
          }
          if (axis === 'z') {
            if (delta > 0) this.z = bz - this.halfWidth - eps;
            else this.z = bz + 1 + this.halfWidth + eps;
            this.vz = 0;
            return;
          }
          if (axis === 'y') {
            if (delta > 0) {
              this.y = by - this.height - eps;
            } else {
              this.y = by + 1;
              this.onGround = true;
            }
            this.vy = 0;
            return;
          }
        }
      }
    }
  }
}
