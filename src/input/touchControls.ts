import { clamp } from '../core/math';

export interface TouchInputCallbacks {
  onLookDelta: (dx: number, dy: number) => void;
  onTapPlace: () => void;
  onToggleFly: () => void;
}

/**
 * Responsive mobile/tablet touch control layer:
 * - Floating left virtual movement joystick with auto-sprint rim
 * - Multi-touch swipe-to-look viewport zone
 * - Quick tap to place block / stationary long-press to mine block
 * - Dedicated Jump, Mine, Place, Sneak, Sprint, and Fly action buttons
 */
export class TouchControls {
  public readonly root: HTMLDivElement;

  public moveForward = 0;
  public moveStrafe = 0;
  public jumpHeld = false;
  public mineHeld = false;
  public sneakToggled = false;
  public sprintToggled = false;
  public longPressMining = false;

  private readonly lookZone: HTMLDivElement;
  private readonly joyZone: HTMLDivElement;
  private readonly joyKnob: HTMLDivElement;
  private readonly callbacks: TouchInputCallbacks;

  private joyTouchId: number | null = null;
  private joyOriginX = 0;
  private joyOriginY = 0;
  private joyMaxRadius = 42;

  private lookTouchId: number | null = null;
  private lookLastX = 0;
  private lookLastY = 0;
  private lookStartX = 0;
  private lookStartY = 0;
  private lookStartTime = 0;
  private lookMoved = false;
  private longPressTimer: number | null = null;

  private flyBtn!: HTMLButtonElement;
  private sneakBtn!: HTMLButtonElement;
  private sprintBtn!: HTMLButtonElement;

  constructor(container: HTMLElement, callbacks: TouchInputCallbacks) {
    this.callbacks = callbacks;

    this.root = document.createElement('div');
    this.root.className = 'touch-layer';

    this.lookZone = document.createElement('div');
    this.lookZone.className = 'touch-look-zone';
    this.root.appendChild(this.lookZone);

    this.joyZone = document.createElement('div');
    this.joyZone.className = 'joystick-zone';
    this.joyKnob = document.createElement('div');
    this.joyKnob.className = 'joystick-knob';
    this.joyZone.appendChild(this.joyKnob);
    this.root.appendChild(this.joyZone);

    const actions = document.createElement('div');
    actions.className = 'touch-actions';

    const mineBtn = this.makeHoldButton('MINE', 'danger', (down) => {
      this.mineHeld = down;
    });
    const placeBtn = this.makeTapButton('PLACE', 'primary', () => {
      this.callbacks.onTapPlace();
    });
    const jumpBtn = this.makeHoldButton('JUMP', 'primary', (down) => {
      this.jumpHeld = down;
    });
    this.sneakBtn = this.makeToggleButton('SNEAK', () => {
      this.sneakToggled = !this.sneakToggled;
      this.sneakBtn.classList.toggle('toggled', this.sneakToggled);
    });
    this.sprintBtn = this.makeToggleButton('SPRINT', () => {
      this.sprintToggled = !this.sprintToggled;
      this.sprintBtn.classList.toggle('toggled', this.sprintToggled);
    });
    this.flyBtn = this.makeToggleButton('FLY', () => {
      this.callbacks.onToggleFly();
    });

    actions.append(mineBtn, placeBtn, jumpBtn, this.sneakBtn, this.sprintBtn, this.flyBtn);
    this.root.appendChild(actions);
    container.appendChild(this.root);

    this.bindJoystickEvents();
    this.bindLookZoneEvents();
  }

  public setVisible(visible: boolean): void {
    this.root.classList.toggle('visible', visible);
    if (!visible) {
      this.resetAll();
    }
  }

  public setFlyActive(active: boolean): void {
    this.flyBtn.classList.toggle('toggled', active);
  }

  public resetAll(): void {
    this.moveForward = 0;
    this.moveStrafe = 0;
    this.jumpHeld = false;
    this.mineHeld = false;
    this.longPressMining = false;
    this.joyTouchId = null;
    this.lookTouchId = null;
    this.clearLongPressTimer();
    this.joyKnob.style.transform = 'translate(0px, 0px)';
  }

  private makeHoldButton(
    label: string,
    extraClass: string,
    onChange: (down: boolean) => void,
  ): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `touch-btn ${extraClass}`;
    btn.textContent = label;

    const down = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      btn.classList.add('pressed');
      onChange(true);
    };
    const up = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      btn.classList.remove('pressed');
      onChange(false);
    };

    btn.addEventListener('pointerdown', down);
    btn.addEventListener('pointerup', up);
    btn.addEventListener('pointercancel', up);
    btn.addEventListener('pointerleave', up);
    return btn;
  }

  private makeTapButton(label: string, extraClass: string, onTap: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `touch-btn ${extraClass}`;
    btn.textContent = label;

    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      btn.classList.add('pressed');
      onTap();
    });
    const release = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      btn.classList.remove('pressed');
    };
    btn.addEventListener('pointerup', release);
    btn.addEventListener('pointercancel', release);
    btn.addEventListener('pointerleave', release);
    return btn;
  }

  private makeToggleButton(label: string, onToggle: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'touch-btn';
    btn.textContent = label;
    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      onToggle();
    });
    return btn;
  }

  private bindJoystickEvents(): void {
    this.joyZone.addEventListener(
      'touchstart',
      (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (this.joyTouchId !== null) return;
        const touch = e.changedTouches[0];
        if (!touch) return;
        const rect = this.joyZone.getBoundingClientRect();
        this.joyTouchId = touch.identifier;
        this.joyOriginX = rect.left + rect.width * 0.5;
        this.joyOriginY = rect.top + rect.height * 0.5;
        this.joyMaxRadius = Math.max(30, rect.width * 0.36);
        this.updateJoystick(touch.clientX, touch.clientY);
      },
      { passive: false },
    );

    this.joyZone.addEventListener(
      'touchmove',
      (e) => {
        if (this.joyTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          const t = e.changedTouches[i];
          if (t.identifier === this.joyTouchId) {
            e.preventDefault();
            this.updateJoystick(t.clientX, t.clientY);
            break;
          }
        }
      },
      { passive: false },
    );

    const endJoy = (e: TouchEvent) => {
      if (this.joyTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        if (e.changedTouches[i].identifier === this.joyTouchId) {
          this.joyTouchId = null;
          this.moveForward = 0;
          this.moveStrafe = 0;
          this.joyKnob.style.transform = 'translate(0px, 0px)';
          break;
        }
      }
    };

    this.joyZone.addEventListener('touchend', endJoy, { passive: true });
    this.joyZone.addEventListener('touchcancel', endJoy, { passive: true });
  }

  private updateJoystick(clientX: number, clientY: number): void {
    const dx = clientX - this.joyOriginX;
    const dy = clientY - this.joyOriginY;
    const dist = Math.hypot(dx, dy);
    const maxR = this.joyMaxRadius;
    const clampedDist = Math.min(dist, maxR);
    const scale = dist > 1e-4 ? clampedDist / dist : 0;
    const kx = dx * scale;
    const ky = dy * scale;

    this.joyKnob.style.transform = `translate(${kx.toFixed(1)}px, ${ky.toFixed(1)}px)`;

    const normX = kx / maxR;
    const normY = -ky / maxR;
    const deadzone = 0.14;
    const mag = Math.hypot(normX, normY);
    if (mag < deadzone) {
      this.moveForward = 0;
      this.moveStrafe = 0;
    } else {
      const remapped = (mag - deadzone) / (1 - deadzone);
      this.moveStrafe = clamp((normX / mag) * remapped, -1, 1);
      this.moveForward = clamp((normY / mag) * remapped, -1, 1);
    }
  }

  private bindLookZoneEvents(): void {
    this.lookZone.addEventListener(
      'touchstart',
      (e) => {
        e.preventDefault();
        if (this.lookTouchId !== null) return;
        const t = e.changedTouches[0];
        if (!t) return;
        this.lookTouchId = t.identifier;
        this.lookLastX = t.clientX;
        this.lookLastY = t.clientY;
        this.lookStartX = t.clientX;
        this.lookStartY = t.clientY;
        this.lookStartTime = performance.now();
        this.lookMoved = false;
        this.longPressMining = false;

        this.clearLongPressTimer();
        this.longPressTimer = window.setTimeout(() => {
          if (this.lookTouchId !== null && !this.lookMoved) {
            this.longPressMining = true;
          }
        }, 250);
      },
      { passive: false },
    );

    this.lookZone.addEventListener(
      'touchmove',
      (e) => {
        if (this.lookTouchId === null) return;
        for (let i = 0; i < e.changedTouches.length; i++) {
          const t = e.changedTouches[i];
          if (t.identifier === this.lookTouchId) {
            e.preventDefault();
            const dx = t.clientX - this.lookLastX;
            const dy = t.clientY - this.lookLastY;
            this.lookLastX = t.clientX;
            this.lookLastY = t.clientY;

            if (Math.hypot(t.clientX - this.lookStartX, t.clientY - this.lookStartY) > 10) {
              this.lookMoved = true;
              this.longPressMining = false;
              this.clearLongPressTimer();
            }

            // Smooth swipe-to-look camera sensitivity
            this.callbacks.onLookDelta(dx * 0.0052, dy * 0.0046);
            break;
          }
        }
      },
      { passive: false },
    );

    const endLook = (e: TouchEvent) => {
      if (this.lookTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        if (e.changedTouches[i].identifier === this.lookTouchId) {
          const elapsed = performance.now() - this.lookStartTime;
          const wasQuickTap = !this.lookMoved && !this.longPressMining && elapsed < 230;
          this.lookTouchId = null;
          this.longPressMining = false;
          this.clearLongPressTimer();
          if (wasQuickTap) {
            this.callbacks.onTapPlace();
          }
          break;
        }
      }
    };

    this.lookZone.addEventListener('touchend', endLook, { passive: true });
    this.lookZone.addEventListener('touchcancel', endLook, { passive: true });
  }

  private clearLongPressTimer(): void {
    if (this.longPressTimer !== null) {
      window.clearTimeout(this.longPressTimer);
      this.longPressTimer = null;
    }
  }
}
