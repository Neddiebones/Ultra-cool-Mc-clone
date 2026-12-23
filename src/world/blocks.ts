import type { RenderLayer } from '../core/types';

export const enum BlockId {
  Air = 0,
  Stone = 1,
  Grass = 2,
  Dirt = 3,
  Cobblestone = 4,
  OakPlanks = 5,
  OakLog = 6,
  OakLeaves = 7,
  Sand = 8,
  Sandstone = 9,
  Water = 10,
  Glass = 11,
  Bedrock = 12,
  CoalOre = 13,
  IronOre = 14,
  GoldOre = 15,
  Snow = 16,
  Terracotta = 17,
  GlowLantern = 18,
  CopperBlock = 19,
  Deepslate = 20,
}

export const enum TileId {
  Stone = 0,
  GrassTop = 1,
  GrassSide = 2,
  Dirt = 3,
  Cobblestone = 4,
  OakPlanks = 5,
  OakLogSide = 6,
  OakLogTop = 7,
  OakLeaves = 8,
  Sand = 9,
  SandstoneTop = 10,
  SandstoneSide = 11,
  SandstoneBottom = 12,
  Water = 13,
  Glass = 14,
  Bedrock = 15,
  CoalOre = 16,
  IronOre = 17,
  GoldOre = 18,
  Snow = 19,
  Terracotta = 20,
  GlowLantern = 21,
  CopperBlock = 22,
  Deepslate = 23,
}

export interface BlockDefinition {
  id: BlockId;
  name: string;
  renderLayer: RenderLayer;
  solid: boolean;
  opaque: boolean;
  fluid: boolean;
  hardness: number; // seconds to break by hand in Phase 1 (Infinity = unbreakable)
  emissiveLevel: number; // 0..15 voxel light emission
  emissiveColor: [number, number, number];
  topTile: TileId;
  bottomTile: TileId;
  sideTile: TileId;
  roughness: number;
  metallic: number;
  sss: number; // subsurface scattering weight (leaves, snow, ice)
  windSway: boolean;
  swayStrength: number;
}

function makeBlock(
  id: BlockId,
  name: string,
  tile: TileId,
  overrides: Partial<BlockDefinition> = {},
): BlockDefinition {
  return {
    id,
    name,
    renderLayer: 'opaque',
    solid: true,
    opaque: true,
    fluid: false,
    hardness: 0.75,
    emissiveLevel: 0,
    emissiveColor: [0, 0, 0],
    topTile: tile,
    bottomTile: tile,
    sideTile: tile,
    roughness: 0.82,
    metallic: 0.0,
    sss: 0.0,
    windSway: false,
    swayStrength: 0,
    ...overrides,
  };
}

export const BLOCK_DEFINITIONS: readonly BlockDefinition[] = [
  makeBlock(BlockId.Air, 'Air', TileId.Stone, {
    solid: false,
    opaque: false,
    hardness: 0,
  }),
  makeBlock(BlockId.Stone, 'Stone', TileId.Stone, {
    hardness: 0.9,
    roughness: 0.84,
  }),
  makeBlock(BlockId.Grass, 'Grass Block', TileId.Dirt, {
    topTile: TileId.GrassTop,
    sideTile: TileId.GrassSide,
    bottomTile: TileId.Dirt,
    hardness: 0.45,
    roughness: 0.86,
    sss: 0.14,
  }),
  makeBlock(BlockId.Dirt, 'Dirt', TileId.Dirt, {
    hardness: 0.4,
    roughness: 0.92,
  }),
  makeBlock(BlockId.Cobblestone, 'Cobblestone', TileId.Cobblestone, {
    hardness: 1.0,
    roughness: 0.86,
  }),
  makeBlock(BlockId.OakPlanks, 'Oak Planks', TileId.OakPlanks, {
    hardness: 0.65,
    roughness: 0.72,
  }),
  makeBlock(BlockId.OakLog, 'Oak Log', TileId.OakLogSide, {
    topTile: TileId.OakLogTop,
    bottomTile: TileId.OakLogTop,
    sideTile: TileId.OakLogSide,
    hardness: 0.8,
    roughness: 0.84,
  }),
  makeBlock(BlockId.OakLeaves, 'Oak Leaves', TileId.OakLeaves, {
    renderLayer: 'cutout',
    opaque: false,
    hardness: 0.2,
    roughness: 0.74,
    sss: 0.48,
    windSway: true,
    swayStrength: 1.0,
  }),
  makeBlock(BlockId.Sand, 'Sand', TileId.Sand, {
    hardness: 0.4,
    roughness: 0.88,
  }),
  makeBlock(BlockId.Sandstone, 'Sandstone', TileId.SandstoneSide, {
    topTile: TileId.SandstoneTop,
    bottomTile: TileId.SandstoneBottom,
    sideTile: TileId.SandstoneSide,
    hardness: 0.85,
    roughness: 0.85,
  }),
  makeBlock(BlockId.Water, 'Water', TileId.Water, {
    renderLayer: 'translucent',
    solid: false,
    opaque: false,
    fluid: true,
    hardness: Infinity,
    roughness: 0.06,
    metallic: 0.0,
    sss: 0.22,
  }),
  makeBlock(BlockId.Glass, 'Architectural Glass', TileId.Glass, {
    renderLayer: 'translucent',
    opaque: false,
    hardness: 0.3,
    roughness: 0.08,
    metallic: 0.05,
  }),
  makeBlock(BlockId.Bedrock, 'Bedrock', TileId.Bedrock, {
    hardness: Infinity,
    roughness: 0.9,
  }),
  makeBlock(BlockId.CoalOre, 'Coal Ore', TileId.CoalOre, {
    hardness: 1.1,
    roughness: 0.78,
  }),
  makeBlock(BlockId.IronOre, 'Iron Ore', TileId.IronOre, {
    hardness: 1.2,
    roughness: 0.68,
    metallic: 0.25,
  }),
  makeBlock(BlockId.GoldOre, 'Gold Ore', TileId.GoldOre, {
    hardness: 1.2,
    roughness: 0.56,
    metallic: 0.42,
  }),
  makeBlock(BlockId.Snow, 'Alpine Snow', TileId.Snow, {
    hardness: 0.35,
    roughness: 0.78,
    sss: 0.38,
  }),
  makeBlock(BlockId.Terracotta, 'Terracotta', TileId.Terracotta, {
    hardness: 0.8,
    roughness: 0.8,
  }),
  makeBlock(BlockId.GlowLantern, 'Glow Lantern', TileId.GlowLantern, {
    hardness: 0.45,
    emissiveLevel: 15,
    emissiveColor: [1.0, 0.76, 0.42],
    roughness: 0.35,
    metallic: 0.2,
  }),
  makeBlock(BlockId.CopperBlock, 'Brushed Copper', TileId.CopperBlock, {
    hardness: 1.1,
    roughness: 0.28,
    metallic: 0.92,
  }),
  makeBlock(BlockId.Deepslate, 'Deepslate', TileId.Deepslate, {
    hardness: 1.35,
    roughness: 0.76,
  }),
];

export const BLOCK_COUNT = BLOCK_DEFINITIONS.length;

export const HOTBAR_BLOCKS: readonly BlockId[] = [
  BlockId.Grass,
  BlockId.Stone,
  BlockId.Cobblestone,
  BlockId.OakPlanks,
  BlockId.OakLog,
  BlockId.Glass,
  BlockId.GlowLantern,
  BlockId.CopperBlock,
  BlockId.Terracotta,
];

export function getBlockDef(id: number): BlockDefinition {
  return BLOCK_DEFINITIONS[id] ?? BLOCK_DEFINITIONS[0];
}

export function isBlockOpaque(id: number): boolean {
  return (BLOCK_DEFINITIONS[id]?.opaque ?? false);
}

export function isBlockSolid(id: number): boolean {
  return (BLOCK_DEFINITIONS[id]?.solid ?? false);
}

export function isBlockFluid(id: number): boolean {
  return (BLOCK_DEFINITIONS[id]?.fluid ?? false);
}

/**
 * Face index convention:
 * 0: +X (East), 1: -X (West), 2: +Y (Top), 3: -Y (Bottom), 4: +Z (South), 5: -Z (North)
 */
export function getBlockFaceTile(id: number, face: number): TileId {
  const def = getBlockDef(id);
  if (face === 2) return def.topTile;
  if (face === 3) return def.bottomTile;
  return def.sideTile;
}
