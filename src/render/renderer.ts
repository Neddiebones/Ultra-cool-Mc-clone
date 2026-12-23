import type {
  CameraState,
  LightingPreset,
  PointLightData,
  QualityPreset,
  RaycastHit,
  RenderBackendType,
  RenderStats,
  SubChunkMeshPayload,
} from '../core/types';
import type { BlockId } from '../world/blocks';
import type { ProceduralPBRAtlas } from './atlas';

export interface SceneLightingParams {
  preset: LightingPreset;
  sunDir: [number, number, number];
  sunColor: [number, number, number];
  sunIntensity: number;
  skyZenith: [number, number, number];
  skyHorizon: [number, number, number];
  groundBounce: [number, number, number];
  fogColor: [number, number, number];
  fogDensity: number;
  starIntensity: number;
  exposure: number;
  timeOfDay: number; // 0..1
}

export interface FrameRenderContext {
  camera: CameraState;
  timeSec: number;
  lighting: SceneLightingParams;
  quality: QualityPreset;
  pointLights: PointLightData[];
  selection: RaycastHit | null;
  breakProgress: number; // 0..1
  heldBlockId: BlockId;
  handSwing: number; // 0..1
  handBobPhase: number;
  handBobAmp: number;
  loadedChunks: number;
  activeWorkers: number;
  resolutionScale: number;
  fps: number;
  frameTimeMs: number;
}

export interface IRenderer {
  readonly backend: RenderBackendType;
  readonly adapterName: string;
  resize(width: number, height: number): void;
  uploadSubChunkMesh(mesh: SubChunkMeshPayload): void;
  unloadChunk(cx: number, cz: number): void;
  render(ctx: FrameRenderContext): RenderStats;
  dispose(): void;
}

/**
 * Evaluates physically harmonized atmospheric & lighting parameters across
 * extreme lighting states (Noon, Golden Hour, Midnight, Storm) for Pass 3 stress testing.
 */
export function evaluateLightingPreset(preset: LightingPreset): SceneLightingParams {
  switch (preset) {
    case 'noon': {
      const sun = normalize3(0.42, 0.86, 0.29);
      return {
        preset,
        sunDir: sun,
        sunColor: [1.0, 0.96, 0.89],
        sunIntensity: 3.1,
        skyZenith: [0.11, 0.32, 0.78],
        skyHorizon: [0.62, 0.79, 0.96],
        groundBounce: [0.22, 0.25, 0.21],
        fogColor: [0.64, 0.8, 0.95],
        fogDensity: 0.0055,
        starIntensity: 0.0,
        exposure: 1.02,
        timeOfDay: 0.5,
      };
    }
    case 'golden': {
      const sun = normalize3(0.86, 0.24, 0.45);
      return {
        preset,
        sunDir: sun,
        sunColor: [1.0, 0.62, 0.3],
        sunIntensity: 2.9,
        skyZenith: [0.09, 0.16, 0.42],
        skyHorizon: [0.96, 0.56, 0.32],
        groundBounce: [0.26, 0.17, 0.12],
        fogColor: [0.88, 0.56, 0.37],
        fogDensity: 0.0068,
        starIntensity: 0.12,
        exposure: 1.08,
        timeOfDay: 0.76,
      };
    }
    case 'night': {
      const moon = normalize3(-0.48, 0.72, -0.5);
      return {
        preset,
        sunDir: moon,
        sunColor: [0.48, 0.64, 0.95],
        sunIntensity: 0.42,
        skyZenith: [0.012, 0.022, 0.058],
        skyHorizon: [0.045, 0.075, 0.155],
        groundBounce: [0.035, 0.048, 0.078],
        fogColor: [0.04, 0.065, 0.135],
        fogDensity: 0.0072,
        starIntensity: 1.0,
        exposure: 1.18,
        timeOfDay: 0.02,
      };
    }
    case 'storm': {
      const sun = normalize3(0.35, 0.64, 0.68);
      return {
        preset,
        sunDir: sun,
        sunColor: [0.76, 0.82, 0.9],
        sunIntensity: 1.25,
        skyZenith: [0.14, 0.18, 0.25],
        skyHorizon: [0.34, 0.39, 0.46],
        groundBounce: [0.13, 0.15, 0.17],
        fogColor: [0.33, 0.38, 0.45],
        fogDensity: 0.0115,
        starIntensity: 0.0,
        exposure: 1.06,
        timeOfDay: 0.35,
      };
    }
  }
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const inv = 1 / Math.hypot(x, y, z);
  return [x * inv, y * inv, z * inv];
}

export async function createRenderer(
  canvas: HTMLCanvasElement,
  atlas: ProceduralPBRAtlas,
): Promise<IRenderer> {
  // Prefer WebGPU when available, gracefully fall back to WebGL2 on Safari/older devices
  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const { WebGPURenderer } = await import('./webgpu/webgpuRenderer');
      const gpuRenderer = await WebGPURenderer.tryCreate(canvas, atlas);
      if (gpuRenderer) {
        return gpuRenderer;
      }
    } catch (err) {
      console.warn('[Mineforge] WebGPU init failed; falling back to WebGL2:', err);
    }
  }

  const { WebGL2Renderer } = await import('./webgl2/webgl2Renderer');
  return new WebGL2Renderer(canvas, atlas);
}
