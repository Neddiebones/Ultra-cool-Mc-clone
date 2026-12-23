import { clamp } from './math';
import type { QualityPreset, QualityTier } from './types';

export const QUALITY_PRESETS: Record<QualityTier, QualityPreset> = {
  ultra: {
    tier: 'ultra',
    label: 'Ultra',
    renderDistance: 9,
    minResolutionScale: 0.75,
    maxResolutionScale: 1.5,
    targetFrameMs: 16.6,
    enableNormalMapping: true,
    enableSpecularIBL: true,
    enableFogScattering: true,
    enableFoliageSway: true,
    maxPointLights: 16,
    maxAnisotropy: 8,
  },
  high: {
    tier: 'high',
    label: 'High',
    renderDistance: 7,
    minResolutionScale: 0.65,
    maxResolutionScale: 1.25,
    targetFrameMs: 16.6,
    enableNormalMapping: true,
    enableSpecularIBL: true,
    enableFogScattering: true,
    enableFoliageSway: true,
    maxPointLights: 12,
    maxAnisotropy: 4,
  },
  medium: {
    tier: 'medium',
    label: 'Medium',
    renderDistance: 5,
    minResolutionScale: 0.6,
    maxResolutionScale: 1.0,
    targetFrameMs: 20.0,
    enableNormalMapping: true,
    enableSpecularIBL: true,
    enableFogScattering: true,
    enableFoliageSway: false,
    maxPointLights: 8,
    maxAnisotropy: 2,
  },
  'mobile-low': {
    tier: 'mobile-low',
    label: 'Mobile Eco',
    renderDistance: 4,
    minResolutionScale: 0.5,
    maxResolutionScale: 0.85,
    targetFrameMs: 24.0,
    enableNormalMapping: false,
    enableSpecularIBL: false,
    enableFogScattering: true,
    enableFoliageSway: false,
    maxPointLights: 4,
    maxAnisotropy: 1,
  },
};

export const QUALITY_ORDER: QualityTier[] = ['mobile-low', 'medium', 'high', 'ultra'];

export interface DeviceProfile {
  isMobile: boolean;
  isIPad: boolean;
  isTouchCapable: boolean;
  preferTouchUI: boolean;
  cores: number;
  deviceMemoryGB: number;
  devicePixelRatio: number;
  recommendedTier: QualityTier;
}

export function detectDeviceProfile(): DeviceProfile {
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const maxTouchPoints = typeof navigator !== 'undefined' ? navigator.maxTouchPoints ?? 0 : 0;
  const isTouchCapable =
    maxTouchPoints > 0 ||
    (typeof window !== 'undefined' && 'ontouchstart' in window) ||
    /Mobi|Android|iPhone|iPad|iPod/i.test(ua);
  const isIPad =
    /iPad/i.test(ua) || (/Macintosh/i.test(ua) && maxTouchPoints > 1);
  const isMobile =
    /Mobi|Android|iPhone|iPod/i.test(ua) ||
    (!isIPad && isTouchCapable && typeof window !== 'undefined' && Math.min(window.innerWidth, window.innerHeight) < 820);
  const preferTouchUI = isMobile || isIPad;

  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  const deviceMemoryGB =
    typeof navigator !== 'undefined' && 'deviceMemory' in navigator
      ? Number((navigator as Navigator & { deviceMemory?: number }).deviceMemory || 4)
      : 4;
  const devicePixelRatio = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;

  let recommendedTier: QualityTier = 'high';
  if (isMobile) {
    recommendedTier = cores >= 6 && deviceMemoryGB >= 4 ? 'medium' : 'mobile-low';
  } else if (isIPad) {
    recommendedTier = cores >= 6 ? 'high' : 'medium';
  } else if (cores >= 8 && deviceMemoryGB >= 8) {
    recommendedTier = 'high';
  } else if (cores <= 4) {
    recommendedTier = 'medium';
  }

  return {
    isMobile,
    isIPad,
    isTouchCapable,
    preferTouchUI,
    cores,
    deviceMemoryGB,
    devicePixelRatio,
    recommendedTier,
  };
}

/**
 * Dynamically scales internal render resolution to hold smooth frame pacing
 * and avoid thermal throttling on mobile GPUs.
 */
export class AdaptiveResolutionScaler {
  private preset: QualityPreset;
  private currentScale: number;
  private emaFrameMs = 16.6;
  private cooldownFrames = 0;

  constructor(preset: QualityPreset, devicePixelRatio: number) {
    this.preset = preset;
    this.currentScale = clamp(
      Math.min(devicePixelRatio, preset.maxResolutionScale),
      preset.minResolutionScale,
      preset.maxResolutionScale,
    );
  }

  public setPreset(preset: QualityPreset, devicePixelRatio: number): void {
    this.preset = preset;
    this.currentScale = clamp(
      Math.min(devicePixelRatio, preset.maxResolutionScale),
      preset.minResolutionScale,
      preset.maxResolutionScale,
    );
    this.cooldownFrames = 20;
  }

  public getScale(): number {
    return this.currentScale;
  }

  public getEmaFrameMs(): number {
    return this.emaFrameMs;
  }

  /**
   * Returns true if the render target size should be resized.
   */
  public recordFrame(frameMs: number): boolean {
    const clampedMs = clamp(frameMs, 2, 120);
    this.emaFrameMs = this.emaFrameMs * 0.92 + clampedMs * 0.08;

    if (this.cooldownFrames > 0) {
      this.cooldownFrames--;
      return false;
    }

    const prev = this.currentScale;
    if (this.emaFrameMs > this.preset.targetFrameMs * 1.25) {
      this.currentScale = clamp(
        this.currentScale - 0.08,
        this.preset.minResolutionScale,
        this.preset.maxResolutionScale,
      );
      this.cooldownFrames = 45;
    } else if (this.emaFrameMs < this.preset.targetFrameMs * 0.82) {
      this.currentScale = clamp(
        this.currentScale + 0.04,
        this.preset.minResolutionScale,
        this.preset.maxResolutionScale,
      );
      this.cooldownFrames = 90;
    }

    return Math.abs(this.currentScale - prev) > 0.005;
  }
}
