import './styles/main.css';
import {
  AdaptiveResolutionScaler,
  QUALITY_ORDER,
  QUALITY_PRESETS,
  detectDeviceProfile,
} from './core/quality';
import type { LightingPreset, QualityTier } from './core/types';
import { InputManager } from './input/inputManager';
import { PlayerController } from './physics/player';
import { buildProceduralPBRAtlas } from './render/atlas';
import { createRenderer, evaluateLightingPreset } from './render/renderer';
import { HudManager } from './ui/hud';
import { BlockId, HOTBAR_BLOCKS, getBlockDef } from './world/blocks';
import { raycastVoxels } from './world/raycast';
import { VoxelWorld } from './world/world';

const LIGHTING_CYCLE: LightingPreset[] = ['noon', 'golden', 'night', 'storm'];

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('game-canvas') as HTMLCanvasElement | null;
  const hudRoot = document.getElementById('hud-root');
  if (!canvas || !hudRoot) {
    throw new Error('Missing #game-canvas or #hud-root in index.html');
  }

  // 1. Build 3-Pass Procedural PBR Texture Atlas (Albedo, Normal+Height, ORM+Emissive + mip-safe pyramid)
  const atlas = buildProceduralPBRAtlas();

  // 2. Detect device & GPU tier for adaptive desktop/mobile performance scaling
  const deviceProfile = detectDeviceProfile();
  let qualityTier: QualityTier = deviceProfile.recommendedTier;
  let lightingIndex = 0; // Start on crisp Noon daylight
  let selectedSlot = 0;

  const scaler = new AdaptiveResolutionScaler(
    QUALITY_PRESETS[qualityTier],
    deviceProfile.devicePixelRatio,
  );

  // 3. Create Renderer (WebGPU primary -> WebGL2 automatic fallback)
  const renderer = await createRenderer(canvas, atlas);

  // 4. Create Voxel World with Web Worker pool
  const world = new VoxelWorld(42069, {
    onSubChunkMeshReady: (mesh) => renderer.uploadSubChunkMesh(mesh),
    onChunkUnloaded: (cx, cz) => renderer.unloadChunk(cx, cz),
  });
  world.setRenderDistance(QUALITY_PRESETS[qualityTier].renderDistance);

  // 5. Player Controller (placed cleanly on spawn surface once chunk (0,0) arrives)
  const player = new PlayerController();
  player.x = 0.5;
  player.z = 0.5;
  player.y = 88;
  let spawnSettled = false;

  const resizeRenderer = () => {
    const scale = scaler.getScale();
    const w = Math.max(1, Math.floor(window.innerWidth * scale));
    const h = Math.max(1, Math.floor(window.innerHeight * scale));
    renderer.resize(w, h);
  };
  resizeRenderer();
  window.addEventListener('resize', resizeRenderer);

  // Interaction state (hold-to-mine with fracture progress + tap/click-to-place)
  let miningKey = '';
  let miningTime = 0;
  let breakProgress = 0;
  let lastSelection = null as ReturnType<typeof raycastVoxels>;
  let placeCooldown = 0;

  const applyQualityTier = (tier: QualityTier) => {
    qualityTier = tier;
    const preset = QUALITY_PRESETS[tier];
    world.setRenderDistance(preset.renderDistance);
    scaler.setPreset(preset, deviceProfile.devicePixelRatio);
    resizeRenderer();
    hud.setQualityTier(tier);
  };

  const cycleQuality = () => {
    const idx = (QUALITY_ORDER.indexOf(qualityTier) + 1) % QUALITY_ORDER.length;
    applyQualityTier(QUALITY_ORDER[idx]);
  };

  const cycleLighting = () => {
    lightingIndex = (lightingIndex + 1) % LIGHTING_CYCLE.length;
    hud.setLightingPreset(LIGHTING_CYCLE[lightingIndex]);
  };

  const toggleFly = () => {
    player.flying = !player.flying;
    if (player.flying) {
      player.vy = 0;
    }
    hud.setFlyActive(player.flying);
    input.touch.setFlyActive(player.flying);
  };

  const selectSlot = (slot: number) => {
    selectedSlot = ((slot % HOTBAR_BLOCKS.length) + HOTBAR_BLOCKS.length) % HOTBAR_BLOCKS.length;
    input.setSelectedSlot(selectedSlot);
    hud.setSelectedSlot(selectedSlot);
  };

  const placeSelectedBlock = () => {
    if (placeCooldown > 0 || !lastSelection) return;
    const { placeX, placeY, placeZ } = lastSelection;
    const blockToPlace = HOTBAR_BLOCKS[selectedSlot];
    const def = getBlockDef(blockToPlace);
    // Prevent embedding a solid block inside the player's own AABB
    if (def.solid && player.intersectsBlock(placeX, placeY, placeZ)) return;
    if (world.setBlock(placeX, placeY, placeZ, blockToPlace)) {
      placeCooldown = 0.14;
    }
  };

  let hud!: HudManager;
  let input!: InputManager;

  const toggleTouchMode = () => {
    const next = !input.isTouchMode;
    input.setTouchMode(next);
    hud.setTouchActive(next);
  };

  hud = new HudManager(hudRoot, atlas, {
    onPlayClick: () => {
      if (!input.isTouchMode) {
        input.requestPointerLock();
      }
    },
    onSelectSlot: selectSlot,
    onCycleLighting: cycleLighting,
    onCycleQuality: cycleQuality,
    onToggleTouch: toggleTouchMode,
    onToggleDebug: () => hud.toggleDebug(),
    onToggleFly: toggleFly,
  });

  input = new InputManager(canvas, hudRoot, deviceProfile.preferTouchUI, {
    onLookDelta: (dx, dy) => player.rotateLook(dx, dy),
    onPlaceBlock: placeSelectedBlock,
    onSelectSlot: selectSlot,
    onToggleDebug: () => hud.toggleDebug(),
    onCycleLighting: cycleLighting,
    onCycleQuality: cycleQuality,
    onToggleFly: toggleFly,
    onToggleTouchUI: toggleTouchMode,
    onPointerLockChange: (locked) => {
      if (locked) {
        hud.setOverlayVisible(false);
      }
    },
  });

  hud.setQualityTier(qualityTier);
  hud.setLightingPreset(LIGHTING_CYCLE[lightingIndex]);
  hud.setTouchActive(input.isTouchMode);
  hud.setFlyActive(player.flying);

  // Kick off initial spawn chunk streaming immediately so the live 3D world renders behind the title card
  world.updateStreaming(player.x, player.z);

  let prevTime = performance.now();
  let fpsEma = 60;
  let telemetryTimer = 0;

  const frame = (now: number) => {
    const rawDt = Math.max(0.001, (now - prevTime) / 1000);
    prevTime = now;
    const dt = Math.min(rawDt, 0.05);
    const frameMs = rawDt * 1000;
    fpsEma = fpsEma * 0.9 + (1000 / Math.max(frameMs, 1)) * 0.1;

    if (placeCooldown > 0) placeCooldown = Math.max(0, placeCooldown - dt);

    // 1. Stream chunks around player via Web Workers
    world.updateStreaming(player.x, player.z);

    // Settle spawn position accurately onto generated surface near (0, 0)
    if (!spawnSettled) {
      const surfaceY = world.getSurfaceY(0, 0);
      if (surfaceY !== null && surfaceY > 0) {
        player.y = surfaceY + 1.05;
        player.vy = 0;
        spawnSettled = true;
      }
    }

    // 2. Player physics & AABB collision
    const moveInput = input.getMoveInput();
    if (spawnSettled) {
      player.update(dt, moveInput, (wx, wy, wz) => world.getBlock(wx, wy, wz));
    }

    // 3. Exact 3D DDA voxel raycast for mining & placing
    const cosP = Math.cos(player.pitch);
    const dirX = -Math.sin(player.yaw) * cosP;
    const dirY = Math.sin(player.pitch);
    const dirZ = -Math.cos(player.yaw) * cosP;

    lastSelection = raycastVoxels(
      player.eyeX,
      player.eyeY,
      player.eyeZ,
      dirX,
      dirY,
      dirZ,
      6.5,
      (wx, wy, wz) => world.getBlock(wx, wy, wz),
    );

    // 4. Hold-to-mine with block hardness & procedural crack progression
    if (input.isMiningHeld() && lastSelection) {
      const def = getBlockDef(lastSelection.blockId);
      const key = `${lastSelection.blockX},${lastSelection.blockY},${lastSelection.blockZ}`;
      if (key !== miningKey) {
        miningKey = key;
        miningTime = 0;
      }
      if (Number.isFinite(def.hardness) && def.hardness > 0) {
        miningTime += dt;
        breakProgress = Math.min(1, miningTime / def.hardness);
        if (breakProgress >= 1) {
          world.setBlock(
            lastSelection.blockX,
            lastSelection.blockY,
            lastSelection.blockZ,
            BlockId.Air,
          );
          miningKey = '';
          miningTime = 0;
          breakProgress = 0;
        }
      } else {
        breakProgress = 0;
      }
    } else {
      miningKey = '';
      miningTime = 0;
      breakProgress = 0;
    }
    hud.setBreakProgress(breakProgress);

    // 5. Adaptive dynamic resolution scaling (mobile thermal & frame-pacing guard)
    if (scaler.recordFrame(frameMs)) {
      resizeRenderer();
    }

    // 6. Render PBR Voxel Scene + Sky + Dynamic Point Lights + Selection Wireframe
    const qualityPreset = QUALITY_PRESETS[qualityTier];
    const lighting = evaluateLightingPreset(LIGHTING_CYCLE[lightingIndex]);
    const pointLights = world.getNearestPointLights(
      player.eyeX,
      player.eyeY,
      player.eyeZ,
      qualityPreset.maxPointLights,
    );

    const stats = renderer.render({
      camera: {
        x: player.eyeX,
        y: player.eyeY + Math.sin(player.bobPhase * 2) * 0.032 * player.bobAmp,
        z: player.eyeZ,
        yaw: player.yaw,
        pitch: player.pitch,
        fovRad: (player.sprinting ? 76 : 70) * (Math.PI / 180),
        near: 0.1,
        far: qualityPreset.renderDistance * 16 + 48,
        underwater: player.eyeUnderwater,
      },
      timeSec: now * 0.001,
      lighting,
      quality: qualityPreset,
      pointLights,
      selection: lastSelection,
      breakProgress,
      heldBlockId: HOTBAR_BLOCKS[selectedSlot],
      handSwing: breakProgress,
      handBobPhase: player.bobPhase,
      handBobAmp: player.bobAmp,
      loadedChunks: world.loadedChunkCount,
      activeWorkers: world.activeWorkerCount,
      resolutionScale: scaler.getScale(),
      fps: fpsEma,
      frameTimeMs: scaler.getEmaFrameMs(),
    });

    telemetryTimer += dt;
    if (telemetryTimer >= 0.15) {
      telemetryTimer = 0;
      hud.updateTelemetry(
        stats,
        player.x,
        player.y,
        player.z,
        player.yaw,
        player.flying,
        lastSelection,
      );
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

bootstrap().catch((err) => {
  console.error('[Mineforge] Fatal initialization error:', err);
  const hudRoot = document.getElementById('hud-root');
  if (hudRoot) {
    hudRoot.innerHTML = `<div class="overlay-modal"><div class="modal-card"><h2 class="modal-title">MINEFORGE</h2><p class="modal-subtitle">${String(err)}</p></div></div>`;
  }
});
