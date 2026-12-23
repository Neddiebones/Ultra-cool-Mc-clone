export const CHUNK_SIZE = 16;
export const SUBCHUNK_SIZE = 16;
export const SUBCHUNK_COUNT = 24;
export const WORLD_MIN_Y = -64;
export const WORLD_HEIGHT = SUBCHUNK_COUNT * SUBCHUNK_SIZE; // 384
export const WORLD_MAX_Y = WORLD_MIN_Y + WORLD_HEIGHT - 1; // 319
export const SEA_LEVEL = 62;

export const ATLAS_TILES_PER_ROW = 16;
export const ATLAS_TILE_SIZE = 32; // 32x32 procedural PBR texels per tile (512x512 atlas, mobile-safe)
export const ATLAS_SIZE = ATLAS_TILES_PER_ROW * ATLAS_TILE_SIZE;

export type RenderBackendType = 'webgpu' | 'webgl2';

export type QualityTier = 'ultra' | 'high' | 'medium' | 'mobile-low';

export type RenderLayer = 'opaque' | 'cutout' | 'translucent';

export interface QualityPreset {
  tier: QualityTier;
  label: string;
  renderDistance: number;
  minResolutionScale: number;
  maxResolutionScale: number;
  targetFrameMs: number;
  enableNormalMapping: boolean;
  enableSpecularIBL: boolean;
  enableFogScattering: boolean;
  enableFoliageSway: boolean;
  maxPointLights: number;
  maxAnisotropy: number;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface AABB {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

export interface RaycastHit {
  blockX: number;
  blockY: number;
  blockZ: number;
  normalX: number;
  normalY: number;
  normalZ: number;
  placeX: number;
  placeY: number;
  placeZ: number;
  distance: number;
  blockId: number;
}

export interface PointLightData {
  x: number;
  y: number;
  z: number;
  radius: number;
  r: number;
  g: number;
  b: number;
  intensity: number;
}

export interface CameraState {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  fovRad: number;
  near: number;
  far: number;
  underwater: boolean;
}

export interface SubChunkMeshPayload {
  cx: number;
  cz: number;
  sy: number;
  opaqueVertices: Uint32Array;
  opaqueIndices: Uint32Array;
  cutoutVertices: Uint32Array;
  cutoutIndices: Uint32Array;
  translucentVertices: Uint32Array;
  translucentIndices: Uint32Array;
}

export interface RenderStats {
  backend: RenderBackendType;
  adapterName: string;
  fps: number;
  frameTimeMs: number;
  resolutionScale: number;
  canvasWidth: number;
  canvasHeight: number;
  drawCalls: number;
  triangles: number;
  visibleSubChunks: number;
  culledSubChunks: number;
  loadedChunks: number;
  activeWorkers: number;
  qualityTier: QualityTier;
}

export type LightingPreset = 'noon' | 'golden' | 'night' | 'storm';
