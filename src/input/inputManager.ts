import { clamp } from '../core/math';
import type { PlayerMoveInput } from '../physics/player';
import { HOTBAR_BLOCKS } from '../world/blocks';
import { TouchControls } from './touchControls';

export interface InputCallbacks {
  onLookDelta: (dx: number, dy: number) => void;
  onPlaceBlock: () => void;
  onSelectSlot: (slot: number) => void;
  onToggleDebug: () => void;
  onCycleLighting: () => void;
  onCycleQuality: () => void;
  onToggleFly: () => void;
  onToggleTouchUI: () => void;
  onPointerLockChange: (locked: boolean) => void;
}

/**
 * Unified Desktop (Pointer Lock + WASD + Mouse/Wheel + Hotkeys) and Mobile/Touch Input Manager.
 */
export class InputManager {
  public readonly touch: TouchControls;

  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: InputCallbacks;
  private readonly keys = new Set<string>();

  private pointerLocked = false;
  private touchMode = false;
  private mouseMineHeld = false;
  private lastSpaceTapMs = 0;
  private selectedSlot = 0;

  // Fallback drag-to-look on desktop when pointer lock isn't active (e.g., headless preview/iframe)
  private dragLooking = false;
  private dragLastX = 0;
  private dragLastY = 0;

  constructor(
    canvas: HTMLCanvasElement,
    hudContainer: HTMLElement,
    initialTouchMode: boolean,
    callbacks: InputCallbacks,
  ) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.touchMode = initialTouchMode;

    this.touch = new TouchControls(hudContainer, {
      onLookDelta: (dx, dy) => this.callbacks.onLookDelta(dx, dy),
      onTapPlace: () => this.callbacks.onPlaceBlock(),
      onToggleFly: () => this.callbacks.onToggleFly(),
    });
    this.touch.setVisible(initialTouchMode);

    this.bindDesktopEvents();
  }

  public get isPointerLocked(): boolean {
    return this.pointerLocked;
  }

  public get isTouchMode(): boolean {
    return this.touchMode;
  }

  public setTouchMode(enabled: boolean): void {
    this.touchMode = enabled;
    this.touch.setVisible(enabled);
  }

  public setSelectedSlot(slot: number): void {
    this.selectedSlot = ((slot % HOTBAR_BLOCKS.length) + HOTBAR_BLOCKS.length) % HOTBAR_BLOCKS.length;
  }

  public requestPointerLock(): void {
    if (this.touchMode) return;
    if (typeof this.canvas.requestPointerLock === 'function') {
      try {
        const res = this.canvas.requestPointerLock() as unknown as Promise<void> | undefined;
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            // Pointer lock may be unavailable in embedded frames; drag-look remains active
          });
        }
      } catch {
        // Gracefully fall back to drag-to-look
      }
    }
  }

  public getMoveInput(): PlayerMoveInput {
    let forward = 0;
    let strafe = 0;

    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) forward += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) forward -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) strafe += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) strafe -= 1;

    forward = clamp(forward + this.touch.moveForward, -1, 1);
    strafe = clamp(strafe + this.touch.moveStrafe, -1, 1);

    const autoSprintRim = this.touch.moveForward > 0.88;

    return {
      forward,
      strafe,
      jump: this.keys.has('Space') || this.touch.jumpHeld,
      crouch: this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.touch.sneakToggled,
      sprint:
        this.keys.has('ControlLeft') ||
        this.keys.has('KeyR') ||
        this.touch.sprintToggled ||
        autoSprintRim,
    };
  }

  public isMiningHeld(): boolean {
    return this.mouseMineHeld || this.touch.mineHeld || this.touch.longPressMining;
  }

  private bindDesktopEvents(): void {
    document.addEventListener('pointerlockchange', () => {
      this.pointerLocked = document.pointerLockElement === this.canvas;
      if (!this.pointerLocked) {
        this.mouseMineHeld = false;
      }
      this.callbacks.onPointerLockChange(this.pointerLocked);
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'F3') {
        e.preventDefault();
        this.callbacks.onToggleDebug();
        return;
      }
      if (e.repeat) return;

      if (e.code === 'Space') {
        const now = performance.now();
        if (now - this.lastSpaceTapMs < 290) {
          this.callbacks.onToggleFly();
          this.lastSpaceTapMs = 0;
        } else {
          this.lastSpaceTapMs = now;
        }
      } else if (e.code === 'KeyF') {
        this.callbacks.onToggleFly();
      } else if (e.code === 'KeyT') {
        this.callbacks.onCycleLighting();
      } else if (e.code === 'KeyQ') {
        this.callbacks.onCycleQuality();
      } else if (e.code === 'KeyM') {
        this.callbacks.onToggleTouchUI();
      } else if (e.code === 'KeyE') {
        this.callbacks.onPlaceBlock();
      } else if (e.code.startsWith('Digit')) {
        const digit = Number(e.code.slice(5));
        if (digit >= 1 && digit <= HOTBAR_BLOCKS.length) {
          this.selectedSlot = digit - 1;
          this.callbacks.onSelectSlot(this.selectedSlot);
        }
      }

      this.keys.add(e.code);
    });

    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.mouseMineHeld = false;
      this.dragLooking = false;
    });

    window.addEventListener('mousemove', (e) => {
      if (this.pointerLocked) {
        this.callbacks.onLookDelta(e.movementX * 0.0023, e.movementY * 0.0023);
      } else if (this.dragLooking) {
        const dx = e.clientX - this.dragLastX;
        const dy = e.clientY - this.dragLastY;
        this.dragLastX = e.clientX;
        this.dragLastY = e.clientY;
        this.callbacks.onLookDelta(dx * 0.0042, dy * 0.0042);
      }
    });

    this.canvas.addEventListener('mousedown', (e) => {
      if (this.touchMode) return;
      if (this.pointerLocked) {
        if (e.button === 0) {
          this.mouseMineHeld = true;
        } else if (e.button === 2) {
          this.callbacks.onPlaceBlock();
        }
      } else {
        if (e.button === 0) {
          this.dragLooking = true;
          this.dragLastX = e.clientX;
          this.dragLastY = e.clientY;
        } else if (e.button === 2) {
          this.callbacks.onPlaceBlock();
        }
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (e.button === 0) {
        this.mouseMineHeld = false;
        this.dragLooking = false;
      }
    });

    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
    });

    window.addEventListener(
      'wheel',
      (e) => {
        if (Math.abs(e.deltaY) < 4) return;
        const dir = e.deltaY > 0 ? 1 : -1;
        this.selectedSlot =
          (this.selectedSlot + dir + HOTBAR_BLOCKS.length) % HOTBAR_BLOCKS.length;
        this.callbacks.onSelectSlot(this.selectedSlot);
      },
      { passive: true },
    );
  }
}
