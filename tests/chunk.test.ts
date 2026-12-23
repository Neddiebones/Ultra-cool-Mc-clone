import { describe, expect, it } from 'vitest';
import { WORLD_MIN_Y } from '../src/core/types';
import { BlockId } from '../src/world/blocks';
import { Chunk, SubChunk } from '../src/world/chunk';
import { generateStarterChunk } from '../src/world/terrain';

describe('SubChunk palette compression & Chunk storage', () => {
  it('stores uniform sub-chunks in 0-bit mode and dynamically grows 4-bit -> 8-bit palettes', () => {
    const sub = new SubChunk();
    expect(sub.bitsPerEntry).toBe(0);
    expect(sub.data).toBeNull();
    expect(sub.isEmpty()).toBe(true);

    // Adding a second unique block upgrades to 4-bit nibble packing (2048 bytes)
    sub.setBlock(3, 5, 7, BlockId.Stone);
    expect(sub.bitsPerEntry).toBe(4);
    expect(sub.data).toBeInstanceOf(Uint8Array);
    expect(sub.data?.length).toBe(2048);
    expect(sub.nonAirCount).toBe(1);
    expect(sub.getBlock(3, 5, 7)).toBe(BlockId.Stone);
    expect(sub.getBlock(0, 0, 0)).toBe(BlockId.Air);

    // Inserting 16+ distinct block IDs upgrades smoothly to 8-bit packing (4096 bytes)
    for (let i = 1; i <= 18; i++) {
      sub.setBlock(i & 15, (i >> 4) & 15, 0, i);
    }
    expect(sub.bitsPerEntry).toBe(8);
    expect(sub.data?.length).toBe(4096);
    for (let i = 1; i <= 18; i++) {
      expect(sub.getBlock(i & 15, (i >> 4) & 15, 0)).toBe(i);
    }
    expect(sub.getBlock(3, 5, 7)).toBe(BlockId.Stone);
  });

  it('compacts uniform filled sub-chunks back to 0-bit mode', () => {
    const sub = new SubChunk();
    sub.setBlock(0, 0, 0, BlockId.Dirt);
    sub.setBlock(0, 0, 0, BlockId.Air);
    sub.compact();
    expect(sub.bitsPerEntry).toBe(0);
    expect(sub.data).toBeNull();
    expect(sub.isEmpty()).toBe(true);
  });

  it('round-trips Chunk serialization and generates valid 384-tall terrain with lighting', () => {
    const chunk = generateStarterChunk(0, 0, 42069);
    expect(chunk.subChunks.length).toBe(24);
    expect(chunk.getBlock(0, WORLD_MIN_Y, 0)).toBe(BlockId.Bedrock);

    const topY = chunk.heightMap[0];
    expect(topY).toBeGreaterThan(50);
    expect(chunk.getSkyLight(0, topY + 1, 0)).toBe(15);

    // Verify spawn Glow Lantern emits block light = 15
    const lanternTop = chunk.heightMap[(4 << 4) | 4];
    expect(chunk.getBlock(4, lanternTop, 4)).toBe(BlockId.GlowLantern);
    expect(chunk.getBlockLight(4, lanternTop, 4)).toBe(15);
    expect(chunk.getBlockLight(5, lanternTop, 4)).toBeGreaterThanOrEqual(13);

    const serialized = chunk.serialize(true);
    const restored = Chunk.deserialize(serialized);
    expect(restored.getBlock(4, lanternTop, 4)).toBe(BlockId.GlowLantern);
    expect(restored.getBlockLight(4, lanternTop, 4)).toBe(15);
  });
});
