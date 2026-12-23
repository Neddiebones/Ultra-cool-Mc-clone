import { QUALITY_PRESETS } from '../core/quality';
import type { LightingPreset, QualityTier, RaycastHit, RenderStats } from '../core/types';
import { renderBlockIconToCanvas, type ProceduralPBRAtlas } from '../render/atlas';
import { HOTBAR_BLOCKS, getBlockDef } from '../world/blocks';

export interface HudCallbacks {
  onPlayClick: () => void;
  onSelectSlot: (slot: number) => void;
  onCycleLighting: () => void;
  onCycleQuality: () => void;
  onToggleTouch: () => void;
  onToggleDebug: () => void;
  onToggleFly: () => void;
}

const LIGHTING_LABELS: Record<LightingPreset, string> = {
  noon: 'Sun: Noon',
  golden: 'Sun: Golden',
  night: 'Sky: Night',
  storm: 'Sky: Storm',
};

export class HudManager {
  public readonly root: HTMLElement;

  private readonly backendBadge: HTMLSpanElement;
  private readonly fpsLabel: HTMLSpanElement;
  private readonly lightingBtn: HTMLButtonElement;
  private readonly qualityBtn: HTMLButtonElement;
  private readonly flyBtn: HTMLButtonElement;
  private readonly touchBtn: HTMLButtonElement;
  private readonly debugBtn: HTMLButtonElement;
  private readonly debugPanel: HTMLDivElement;
  private readonly blockLabel: HTMLDivElement;
  private readonly hotbarSlots: HTMLButtonElement[] = [];
  private readonly modalOverlay: HTMLDivElement;
  private readonly ringSvg: SVGSVGElement;
  private readonly ringCircle: SVGCircleElement;
  private readonly ringCircumference = 2 * Math.PI * 15;

  private debugVisible = true;

  constructor(root: HTMLElement, atlas: ProceduralPBRAtlas, callbacks: HudCallbacks) {
    this.root = root;

    // Crosshair + radial mining ring
    const crosshair = document.createElement('div');
    crosshair.className = 'crosshair';
    root.appendChild(crosshair);

    const svgNS = 'http://www.w3.org/2000/svg';
    this.ringSvg = document.createElementNS(svgNS, 'svg');
    this.ringSvg.setAttribute('viewBox', '0 0 38 38');
    this.ringSvg.setAttribute('class', 'crosshair-ring');

    const bgCircle = document.createElementNS(svgNS, 'circle');
    bgCircle.setAttribute('cx', '19');
    bgCircle.setAttribute('cy', '19');
    bgCircle.setAttribute('r', '15');
    bgCircle.setAttribute('fill', 'none');
    bgCircle.setAttribute('stroke', 'rgba(255,255,255,0.2)');
    bgCircle.setAttribute('stroke-width', '3');

    this.ringCircle = document.createElementNS(svgNS, 'circle');
    this.ringCircle.setAttribute('cx', '19');
    this.ringCircle.setAttribute('cy', '19');
    this.ringCircle.setAttribute('r', '15');
    this.ringCircle.setAttribute('fill', 'none');
    this.ringCircle.setAttribute('stroke', '#38bdf8');
    this.ringCircle.setAttribute('stroke-width', '3');
    this.ringCircle.setAttribute('stroke-linecap', 'round');
    this.ringCircle.setAttribute('transform', 'rotate(-90 19 19)');
    this.ringCircle.setAttribute('stroke-dasharray', `${this.ringCircumference}`);
    this.ringCircle.setAttribute('stroke-dashoffset', `${this.ringCircumference}`);

    this.ringSvg.append(bgCircle, this.ringCircle);
    root.appendChild(this.ringSvg);

    // Top bar
    const topBar = document.createElement('div');
    topBar.className = 'top-bar';

    const brandChip = document.createElement('div');
    brandChip.className = 'brand-chip';

    const title = document.createElement('span');
    title.className = 'brand-title';
    title.textContent = 'MINEFORGE';

    this.backendBadge = document.createElement('span');
    this.backendBadge.className = 'badge';
    this.backendBadge.textContent = 'INIT';

    this.fpsLabel = document.createElement('span');
    this.fpsLabel.style.color = '#cbd5e1';
    this.fpsLabel.style.fontFamily = 'ui-monospace, monospace';
    this.fpsLabel.textContent = '-- FPS';

    brandChip.append(title, this.backendBadge, this.fpsLabel);

    const quick = document.createElement('div');
    quick.className = 'quick-controls';

    this.lightingBtn = this.makeButton('Sun: Noon', callbacks.onCycleLighting);
    this.qualityBtn = this.makeButton('High', callbacks.onCycleQuality);
    this.flyBtn = this.makeButton('Fly', callbacks.onToggleFly);
    this.touchBtn = this.makeButton('Touch', callbacks.onToggleTouch);
    this.debugBtn = this.makeButton('F3', callbacks.onToggleDebug);
    this.debugBtn.classList.add('active');

    quick.append(this.lightingBtn, this.qualityBtn, this.flyBtn, this.touchBtn, this.debugBtn);
    topBar.append(brandChip, quick);
    root.appendChild(topBar);

    // F3 telemetry panel
    this.debugPanel = document.createElement('div');
    this.debugPanel.className = 'debug-panel';
    root.appendChild(this.debugPanel);

    // Bottom Hotbar
    const hotbarWrap = document.createElement('div');
    hotbarWrap.className = 'hotbar-wrap';

    this.blockLabel = document.createElement('div');
    this.blockLabel.className = 'block-label';
    this.blockLabel.textContent = getBlockDef(HOTBAR_BLOCKS[0]).name;

    const hotbar = document.createElement('div');
    hotbar.className = 'hotbar';

    HOTBAR_BLOCKS.forEach((blockId, idx) => {
      const slot = document.createElement('button');
      slot.type = 'button';
      slot.className = idx === 0 ? 'hotbar-slot selected' : 'hotbar-slot';
      slot.title = `${idx + 1}: ${getBlockDef(blockId).name}`;

      const num = document.createElement('span');
      num.className = 'hotbar-num';
      num.textContent = String(idx + 1);

      const iconCanvas = document.createElement('canvas');
      iconCanvas.width = 48;
      iconCanvas.height = 48;
      renderBlockIconToCanvas(iconCanvas, blockId, atlas);

      slot.append(num, iconCanvas);
      slot.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        callbacks.onSelectSlot(idx);
      });

      this.hotbarSlots.push(slot);
      hotbar.appendChild(slot);
    });

    hotbarWrap.append(this.blockLabel, hotbar);
    root.appendChild(hotbarWrap);

    // Welcome / Pointer Lock overlay
    this.modalOverlay = document.createElement('div');
    this.modalOverlay.className = 'overlay-modal';
    this.modalOverlay.innerHTML = `
      <div class="modal-card">
        <h1 class="modal-title">MINEFORGE</h1>
        <p class="modal-subtitle">
          Phase 1 — WebGPU / WebGL2 Voxel Engine · Multi-Threaded Greedy Meshing · 3-Pass PBR Lighting
        </p>
        <div class="controls-grid">
          <div class="control-item"><span class="control-key">WASD</span>Move · <span class="control-key">Space</span>Jump</div>
          <div class="control-item"><span class="control-key">LMB / RMB</span>Mine / Place</div>
          <div class="control-item"><span class="control-key">F / 2×Space</span>Toggle Flight</div>
          <div class="control-item"><span class="control-key">1–9 / Wheel</span>Hotbar Slot</div>
          <div class="control-item"><span class="control-key">T / Q</span>Time / Quality</div>
          <div class="control-item"><span class="control-key">Touch</span>Joystick + Swipe Look</div>
        </div>
        <button type="button" class="play-btn" id="mf-play-btn">Enter World</button>
        <div class="modal-footer">Works seamlessly on Desktop & Mobile · Zero downloads</div>
      </div>
    `;
    root.appendChild(this.modalOverlay);

    const playBtn = this.modalOverlay.querySelector<HTMLButtonElement>('#mf-play-btn');
    playBtn?.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.setOverlayVisible(false);
      callbacks.onPlayClick();
    });
  }

  private makeButton(label: string, onClick: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'hud-btn';
    btn.textContent = label;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      onClick();
    });
    return btn;
  }

  public setOverlayVisible(visible: boolean): void {
    this.modalOverlay.classList.toggle('hidden', !visible);
  }

  public setSelectedSlot(slot: number): void {
    this.hotbarSlots.forEach((el, idx) => {
      el.classList.toggle('selected', idx === slot);
    });
    const def = getBlockDef(HOTBAR_BLOCKS[slot]);
    this.blockLabel.textContent = def.name;
  }

  public setLightingPreset(preset: LightingPreset): void {
    this.lightingBtn.textContent = LIGHTING_LABELS[preset];
  }

  public setQualityTier(tier: QualityTier): void {
    this.qualityBtn.textContent = QUALITY_PRESETS[tier].label;
  }

  public setFlyActive(active: boolean): void {
    this.flyBtn.classList.toggle('active', active);
  }

  public setTouchActive(active: boolean): void {
    this.touchBtn.classList.toggle('active', active);
  }

  public setDebugVisible(visible: boolean): void {
    this.debugVisible = visible;
    this.debugPanel.classList.toggle('hidden', !visible);
    this.debugBtn.classList.toggle('active', visible);
  }

  public toggleDebug(): boolean {
    this.setDebugVisible(!this.debugVisible);
    return this.debugVisible;
  }

  public setBreakProgress(progress: number): void {
    const active = progress > 0.01;
    this.ringSvg.classList.toggle('active', active);
    const offset = this.ringCircumference * (1 - Math.max(0, Math.min(1, progress)));
    this.ringCircle.setAttribute('stroke-dashoffset', `${offset.toFixed(2)}`);
  }

  public updateTelemetry(
    stats: RenderStats,
    playerX: number,
    playerY: number,
    playerZ: number,
    yaw: number,
    flying: boolean,
    selection: RaycastHit | null,
  ): void {
    const isWebGPU = stats.backend === 'webgpu';
    this.backendBadge.textContent = isWebGPU ? 'WebGPU' : 'WebGL2';
    this.backendBadge.className = isWebGPU ? 'badge' : 'badge webgl';
    this.fpsLabel.textContent = `${Math.round(stats.fps)} FPS`;

    if (!this.debugVisible) return;

    const cx = Math.floor(playerX / 16);
    const cz = Math.floor(playerZ / 16);
    const facing = yawToCompass(yaw);
    const targetStr = selection
      ? `${getBlockDef(selection.blockId).name} (${selection.blockX}, ${selection.blockY}, ${selection.blockZ})`
      : 'None';

    this.debugPanel.textContent = [
      `Renderer : ${stats.backend.toUpperCase()} (${stats.adapterName.slice(0, 30)})`,
      `Frame    : ${stats.fps.toFixed(0)} FPS (${stats.frameTimeMs.toFixed(1)} ms) · DPR ${stats.resolutionScale.toFixed(2)}x (${stats.canvasWidth}×${stats.canvasHeight})`,
      `Geometry : ${stats.drawCalls} draws · ${(stats.triangles / 1000).toFixed(1)}k tris · SubChunks ${stats.visibleSubChunks} vis / ${stats.culledSubChunks} culled`,
      `World    : ${stats.loadedChunks} chunks · ${stats.activeWorkers} workers busy · Tier: ${QUALITY_PRESETS[stats.qualityTier].label}`,
      `Player   : X ${playerX.toFixed(1)}  Y ${playerY.toFixed(1)}  Z ${playerZ.toFixed(1)}  [Chunk ${cx}, ${cz}]`,
      `State    : Facing ${facing}${flying ? ' · FLYING' : ''} · Target: ${targetStr}`,
    ].join('\n');
  }
}

function yawToCompass(yaw: number): string {
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  if (Math.abs(fx) > Math.abs(fz)) {
    return fx > 0 ? 'East (+X)' : 'West (-X)';
  }
  return fz > 0 ? 'South (+Z)' : 'North (-Z)';
}
