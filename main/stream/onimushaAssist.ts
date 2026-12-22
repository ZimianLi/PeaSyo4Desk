export type AssistButtonName =
  | "l1"
  | "r1"
  | "circle"
  | "cross"
  | "square"
  | "triangle";

export type AssistTriggerKind = "pink" | "blue";

export type AssistFrameFormat = "NV12" | "I420" | "I010" | "P010";

export interface OnimushaAssistConfig {
  enabled: boolean;
  autoKakei: boolean;
  autoDodge: boolean;
  kakeiButton: AssistButtonName;
  dodgeButton: AssistButtonName;
  pinkDelayMs: number;
  blueDelayMs: number;
  pulseMs: number;
  cooldownMs: number;
  sensitivity: number;
  rttCompensation: boolean;
}

export interface AssistDetectionResult {
  triggered: AssistTriggerKind | null;
  pinkCount: number;
  blueCount: number;
  pinkDelta: number;
  blueDelta: number;
  processUs: number;
}

export interface OnimushaAssistStatus {
  enabled: boolean;
  pinkCount: number;
  blueCount: number;
  pinkDelta: number;
  blueDelta: number;
  pinkBaseline: number;
  blueBaseline: number;
  pinkTriggers: number;
  blueTriggers: number;
  lastTriggerKind: AssistTriggerKind | null;
  lastTriggerAtMs: number;
  lastScheduledDelayMs: number;
  lastRttMs: number;
  lastProcessUs: number;
  avgProcessUs: number;
  overlayButtonsMask: number;
  framesProcessed: number;
}

export interface AssistTriggerPayload {
  kind?: unknown;
  forceTest?: unknown;
  button?: unknown;
  pinkCount?: unknown;
  blueCount?: unknown;
  pinkDelta?: unknown;
  blueDelta?: unknown;
  processUs?: unknown;
}

export const ASSIST_BUTTON_MASKS: Record<AssistButtonName, number> = {
  cross: 1 << 0,
  circle: 1 << 1,
  square: 1 << 2,
  triangle: 1 << 3,
  l1: 1 << 8,
  r1: 1 << 9,
};

export const VALID_ASSIST_BUTTONS: AssistButtonName[] = [
  "l1",
  "r1",
  "circle",
  "cross",
  "square",
  "triangle",
];

export const DEFAULT_ONIMUSHA_ASSIST_CONFIG: OnimushaAssistConfig = {
  enabled: false,
  autoKakei: true,
  autoDodge: true,
  kakeiButton: "l1",
  dodgeButton: "circle",
  pinkDelayMs: 80,
  blueDelayMs: 80,
  pulseMs: 55,
  cooldownMs: 500,
  sensitivity: 1.0,
  rttCompensation: true,
};

const clampNumber = (value: unknown, min: number, max: number, fallback: number): number => {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  return Math.max(min, Math.min(max, num));
};

const normalizeButtonName = (
  value: unknown,
  fallback: AssistButtonName
): AssistButtonName => {
  const normalized = String(value || "")
    .trim()
    .toLowerCase();
  if (normalized === "moon") return "circle";
  if (normalized === "box") return "square";
  if (normalized === "pyramid") return "triangle";
  if (VALID_ASSIST_BUTTONS.includes(normalized as AssistButtonName)) {
    return normalized as AssistButtonName;
  }
  return fallback;
};

export const normalizeOnimushaAssistConfig = (raw: unknown): OnimushaAssistConfig => {
  const src = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  return {
    enabled: Boolean(src.enabled),
    autoKakei: src.autoKakei === undefined ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.autoKakei : Boolean(src.autoKakei),
    autoDodge: src.autoDodge === undefined ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.autoDodge : Boolean(src.autoDodge),
    kakeiButton: normalizeButtonName(src.kakeiButton, DEFAULT_ONIMUSHA_ASSIST_CONFIG.kakeiButton),
    dodgeButton: normalizeButtonName(src.dodgeButton, DEFAULT_ONIMUSHA_ASSIST_CONFIG.dodgeButton),
    pinkDelayMs: Math.round(clampNumber(src.pinkDelayMs, 0, 300, DEFAULT_ONIMUSHA_ASSIST_CONFIG.pinkDelayMs)),
    blueDelayMs: Math.round(clampNumber(src.blueDelayMs, 0, 300, DEFAULT_ONIMUSHA_ASSIST_CONFIG.blueDelayMs)),
    pulseMs: Math.round(clampNumber(src.pulseMs, 25, 150, DEFAULT_ONIMUSHA_ASSIST_CONFIG.pulseMs)),
    cooldownMs: Math.round(clampNumber(src.cooldownMs, 150, 1500, DEFAULT_ONIMUSHA_ASSIST_CONFIG.cooldownMs)),
    sensitivity: Math.round(clampNumber(src.sensitivity, 0.5, 2.0, DEFAULT_ONIMUSHA_ASSIST_CONFIG.sensitivity) * 10) / 10,
    rttCompensation:
      src.rttCompensation === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.rttCompensation
        : Boolean(src.rttCompensation),
  };
};

// Target ~56 x 34 grid inside center combat ROI (x: [15%, 85%], y: [10%, 84%])
const GRID_COLS = 56;
const GRID_ROWS = 34;
const ROI_X_START_RATIO = 0.15;
const ROI_X_END_RATIO = 0.85;
const ROI_Y_START_RATIO = 0.1;
const ROI_Y_END_RATIO = 0.84;
const BASELINE_EMA_ALPHA = 0.08;

const nowHighResUs = (): number => {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now() * 1000;
  }
  return Date.now() * 1000;
};

const isPinkPixel = (y: number, u: number, v: number): boolean => {
  return (
    y >= 100 &&
    u >= 131 &&
    v >= 136 &&
    u - 128 + (v - 128) >= 16 &&
    v >= u - 2
  );
};

const isBluePixel = (y: number, u: number, v: number): boolean => {
  return y >= 105 && u >= 146 && v <= 118 && u - 128 + (128 - v) >= 28;
};

export interface DetectorMetrics {
  pinkCount: number;
  blueCount: number;
  pinkDelta: number;
  blueDelta: number;
  pinkBaseline: number;
  blueBaseline: number;
  lastProcessUs: number;
  avgProcessUs: number;
  framesProcessed: number;
}

export class OnimushaColorDetector {
  private config: OnimushaAssistConfig;
  private pinkBaseline = 0;
  private blueBaseline = 0;
  private baselineInitialized = false;
  private pinkConsecutive = 0;
  private blueConsecutive = 0;
  private lastPinkTriggerAtMs = -1e9;
  private lastBlueTriggerAtMs = -1e9;

  private lastPinkCount = 0;
  private lastBlueCount = 0;
  private lastPinkDelta = 0;
  private lastBlueDelta = 0;
  private lastProcessUs = 0;
  private avgProcessUs = 0;
  private framesProcessed = 0;

  constructor(config?: Partial<OnimushaAssistConfig>) {
    this.config = normalizeOnimushaAssistConfig(config);
  }

  setConfig(config: OnimushaAssistConfig): void {
    this.config = config;
  }

  reset(): void {
    this.pinkBaseline = 0;
    this.blueBaseline = 0;
    this.baselineInitialized = false;
    this.pinkConsecutive = 0;
    this.blueConsecutive = 0;
    this.lastPinkTriggerAtMs = -1e9;
    this.lastBlueTriggerAtMs = -1e9;
    this.lastPinkCount = 0;
    this.lastBlueCount = 0;
    this.lastPinkDelta = 0;
    this.lastBlueDelta = 0;
    this.lastProcessUs = 0;
    this.avgProcessUs = 0;
    this.framesProcessed = 0;
  }

  getMetrics(): DetectorMetrics {
    return {
      pinkCount: this.lastPinkCount,
      blueCount: this.lastBlueCount,
      pinkDelta: Math.round(this.lastPinkDelta * 10) / 10,
      blueDelta: Math.round(this.lastBlueDelta * 10) / 10,
      pinkBaseline: Math.round(this.pinkBaseline * 10) / 10,
      blueBaseline: Math.round(this.blueBaseline * 10) / 10,
      lastProcessUs: Math.round(this.lastProcessUs),
      avgProcessUs: Math.round(this.avgProcessUs),
      framesProcessed: this.framesProcessed,
    };
  }

  private evaluateCounts(
    pinkCount: number,
    blueCount: number,
    nowMs: number,
    startUs: number
  ): AssistDetectionResult {
    const sens = this.config.sensitivity || 1.0;
    const pinkMinCount = Math.round(18 / sens);
    const pinkMinDelta = Math.round(14 / sens);
    const pinkBurstCount = Math.round(45 / sens);

    const blueMinCount = Math.round(22 / sens);
    const blueMinDelta = Math.round(18 / sens);
    const blueBurstCount = Math.round(55 / sens);

    if (!this.baselineInitialized) {
      this.pinkBaseline = pinkCount;
      this.blueBaseline = blueCount;
      this.baselineInitialized = true;
      const processUs = Math.max(0, nowHighResUs() - startUs);
      this.lastPinkCount = pinkCount;
      this.lastBlueCount = blueCount;
      this.lastPinkDelta = 0;
      this.lastBlueDelta = 0;
      this.lastProcessUs = processUs;
      this.framesProcessed += 1;
      this.avgProcessUs = processUs;
      return {
        triggered: null,
        pinkCount,
        blueCount,
        pinkDelta: 0,
        blueDelta: 0,
        processUs,
      };
    }

    const pinkDelta = Math.max(0, pinkCount - this.pinkBaseline);
    const blueDelta = Math.max(0, blueCount - this.blueBaseline);

    // Update EMA baseline only on calm frames so flashes do not contaminate baseline.
    if (pinkCount < pinkMinCount * 0.5) {
      this.pinkBaseline =
        this.pinkBaseline * (1 - BASELINE_EMA_ALPHA) + pinkCount * BASELINE_EMA_ALPHA;
    }
    if (blueCount < blueMinCount * 0.5) {
      this.blueBaseline =
        this.blueBaseline * (1 - BASELINE_EMA_ALPHA) + blueCount * BASELINE_EMA_ALPHA;
    }

    const pinkActive = pinkCount >= pinkMinCount && pinkDelta >= pinkMinDelta;
    const blueActive = blueCount >= blueMinCount && blueDelta >= blueMinDelta;

    this.pinkConsecutive = pinkActive ? this.pinkConsecutive + 1 : 0;
    this.blueConsecutive = blueActive ? this.blueConsecutive + 1 : 0;

    const pinkBurst = pinkCount >= pinkBurstCount && pinkDelta >= pinkMinDelta * 2;
    const blueBurst = blueCount >= blueBurstCount && blueDelta >= blueMinDelta * 2;

    const pinkCooldownOk = nowMs - this.lastPinkTriggerAtMs >= this.config.cooldownMs;
    const blueCooldownOk = nowMs - this.lastBlueTriggerAtMs >= this.config.cooldownMs;

    const pinkReady =
      this.config.autoKakei &&
      pinkCooldownOk &&
      (this.pinkConsecutive >= 2 || pinkBurst);
    const blueReady =
      this.config.autoDodge &&
      blueCooldownOk &&
      (this.blueConsecutive >= 2 || blueBurst);

    let triggered: AssistTriggerKind | null = null;
    if (pinkReady && blueReady) {
      const pinkScore = pinkDelta / Math.max(1, pinkMinDelta);
      const blueScore = blueDelta / Math.max(1, blueMinDelta);
      triggered = pinkScore >= blueScore ? "pink" : "blue";
    } else if (pinkReady) {
      triggered = "pink";
    } else if (blueReady) {
      triggered = "blue";
    }

    if (triggered === "pink") {
      this.lastPinkTriggerAtMs = nowMs;
      this.pinkConsecutive = 0;
    } else if (triggered === "blue") {
      this.lastBlueTriggerAtMs = nowMs;
      this.blueConsecutive = 0;
    }

    const processUs = Math.max(0, nowHighResUs() - startUs);
    this.lastPinkCount = pinkCount;
    this.lastBlueCount = blueCount;
    this.lastPinkDelta = pinkDelta;
    this.lastBlueDelta = blueDelta;
    this.lastProcessUs = processUs;
    this.framesProcessed += 1;
    this.avgProcessUs =
      this.framesProcessed === 1
        ? processUs
        : this.avgProcessUs * 0.9 + processUs * 0.1;

    return {
      triggered,
      pinkCount,
      blueCount,
      pinkDelta,
      blueDelta,
      processUs,
    };
  }

  processRawYuvFrame(
    frame: Uint8Array,
    width: number,
    height: number,
    format: AssistFrameFormat,
    nowMs = Date.now()
  ): AssistDetectionResult {
    const startUs = nowHighResUs();
    if (!frame || width < 8 || height < 8) {
      return {
        triggered: null,
        pinkCount: 0,
        blueCount: 0,
        pinkDelta: 0,
        blueDelta: 0,
        processUs: 0,
      };
    }

    const is10Bit = format === "I010" || format === "P010";
    const planePixels = width * height;
    const minBytes = is10Bit
      ? planePixels * 3
      : Math.floor((planePixels * 3) / 2);
    if (frame.byteLength < minBytes) {
      return {
        triggered: null,
        pinkCount: 0,
        blueCount: 0,
        pinkDelta: 0,
        blueDelta: 0,
        processUs: 0,
      };
    }

    const x0 = Math.floor(width * ROI_X_START_RATIO);
    const x1 = Math.ceil(width * ROI_X_END_RATIO);
    const y0 = Math.floor(height * ROI_Y_START_RATIO);
    const y1 = Math.ceil(height * ROI_Y_END_RATIO);

    const stepX = Math.max(1, (x1 - x0) / GRID_COLS);
    const stepY = Math.max(1, (y1 - y0) / GRID_ROWS);
    const chromaWidth = width >> 1;
    const uPlaneOffset = planePixels;
    const vPlaneOffset = planePixels + (chromaWidth * (height >> 1));

    let pinkCount = 0;
    let blueCount = 0;

    if (!is10Bit) {
      const isNv12 = format === "NV12";
      for (let r = 0; r < GRID_ROWS; r += 1) {
        const yIdx = Math.min(height - 1, Math.floor(y0 + r * stepY));
        const yRow = yIdx * width;
        const uvRow = yIdx >> 1;
        for (let c = 0; c < GRID_COLS; c += 1) {
          const xIdx = Math.min(width - 1, Math.floor(x0 + c * stepX));
          const Y = frame[yRow + xIdx];
          if (Y < 100) {
            continue;
          }
          let U: number;
          let V: number;
          if (isNv12) {
            const uvIdx = uPlaneOffset + uvRow * width + (xIdx & ~1);
            U = frame[uvIdx];
            V = frame[uvIdx + 1];
          } else {
            const chromaIdx = uvRow * chromaWidth + (xIdx >> 1);
            U = frame[uPlaneOffset + chromaIdx];
            V = frame[vPlaneOffset + chromaIdx];
          }
          if (isPinkPixel(Y, U, V)) {
            pinkCount += 1;
          } else if (isBluePixel(Y, U, V)) {
            blueCount += 1;
          }
        }
      }
    } else {
      const isP010 = format === "P010";
      const shiftBits = isP010 ? 8 : 2;
      const uPlaneByteOffset = planePixels * 2;
      const vPlaneByteOffset = uPlaneByteOffset + chromaWidth * (height >> 1) * 2;
      for (let r = 0; r < GRID_ROWS; r += 1) {
        const yIdx = Math.min(height - 1, Math.floor(y0 + r * stepY));
        const yRow = yIdx * width * 2;
        const uvRow = yIdx >> 1;
        for (let c = 0; c < GRID_COLS; c += 1) {
          const xIdx = Math.min(width - 1, Math.floor(x0 + c * stepX));
          const yByte = yRow + xIdx * 2;
          const Y = (frame[yByte] | (frame[yByte + 1] << 8)) >> shiftBits;
          if (Y < 100) {
            continue;
          }
          let U: number;
          let V: number;
          if (isP010) {
            const uvByte = uPlaneByteOffset + (uvRow * width + (xIdx & ~1)) * 2;
            U = (frame[uvByte] | (frame[uvByte + 1] << 8)) >> shiftBits;
            V = (frame[uvByte + 2] | (frame[uvByte + 3] << 8)) >> shiftBits;
          } else {
            const chromaByte = (uvRow * chromaWidth + (xIdx >> 1)) * 2;
            const uOff = uPlaneByteOffset + chromaByte;
            const vOff = vPlaneByteOffset + chromaByte;
            U = (frame[uOff] | (frame[uOff + 1] << 8)) >> shiftBits;
            V = (frame[vOff] | (frame[vOff + 1] << 8)) >> shiftBits;
          }
          if (isPinkPixel(Y, U, V)) {
            pinkCount += 1;
          } else if (isBluePixel(Y, U, V)) {
            blueCount += 1;
          }
        }
      }
    }

    return this.evaluateCounts(pinkCount, blueCount, nowMs, startUs);
  }

  processRgbaFrame(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    nowMs = Date.now()
  ): AssistDetectionResult {
    const startUs = nowHighResUs();
    if (!rgba || width < 8 || height < 8 || rgba.byteLength < width * height * 4) {
      return {
        triggered: null,
        pinkCount: 0,
        blueCount: 0,
        pinkDelta: 0,
        blueDelta: 0,
        processUs: 0,
      };
    }

    const x0 = Math.floor(width * ROI_X_START_RATIO);
    const x1 = Math.ceil(width * ROI_X_END_RATIO);
    const y0 = Math.floor(height * ROI_Y_START_RATIO);
    const y1 = Math.ceil(height * ROI_Y_END_RATIO);

    const stepX = Math.max(1, (x1 - x0) / GRID_COLS);
    const stepY = Math.max(1, (y1 - y0) / GRID_ROWS);

    let pinkCount = 0;
    let blueCount = 0;

    for (let r = 0; r < GRID_ROWS; r += 1) {
      const yIdx = Math.min(height - 1, Math.floor(y0 + r * stepY));
      const rowOffset = yIdx * width;
      for (let c = 0; c < GRID_COLS; c += 1) {
        const xIdx = Math.min(width - 1, Math.floor(x0 + c * stepX));
        const px = (rowOffset + xIdx) * 4;
        const R = rgba[px];
        const G = rgba[px + 1];
        const B = rgba[px + 2];

        // BT.709 TV-range conversion matching NV12 output from FFmpeg/PS5
        const Y = Math.round(16 + 0.183 * R + 0.614 * G + 0.062 * B);
        if (Y < 100) {
          continue;
        }
        const U = Math.round(128 - 0.101 * R - 0.339 * G + 0.439 * B);
        const V = Math.round(128 + 0.439 * R - 0.399 * G - 0.04 * B);

        if (isPinkPixel(Y, U, V)) {
          pinkCount += 1;
        } else if (isBluePixel(Y, U, V)) {
          blueCount += 1;
        }
      }
    }

    return this.evaluateCounts(pinkCount, blueCount, nowMs, startUs);
  }
}

export interface OnimushaAssistControllerOptions {
  onOverlayChange: (reason: string) => void;
  getRttMs?: () => number;
  onLog?: (message: string) => void;
}

export class OnimushaAssistController {
  private config: OnimushaAssistConfig = { ...DEFAULT_ONIMUSHA_ASSIST_CONFIG };
  private detector = new OnimushaColorDetector(this.config);
  private onOverlayChange: (reason: string) => void;
  private getRttMs: () => number;
  private onLog?: (message: string) => void;

  private activeButtons = new Map<number, number>();
  private delayTimers = new Set<ReturnType<typeof setTimeout>>();
  private releaseTimers = new Map<number, ReturnType<typeof setTimeout>>();

  private pinkTriggers = 0;
  private blueTriggers = 0;
  private lastTriggerKind: AssistTriggerKind | null = null;
  private lastTriggerAtMs = 0;
  private lastScheduledDelayMs = 0;
  private lastRttMs = 0;
  private lastExternalPinkTriggerAtMs = -1e9;
  private lastExternalBlueTriggerAtMs = -1e9;

  private externalPinkCount = 0;
  private externalBlueCount = 0;
  private externalPinkDelta = 0;
  private externalBlueDelta = 0;
  private externalProcessUs = 0;
  private hasExternalMetrics = false;

  constructor(options: OnimushaAssistControllerOptions) {
    this.onOverlayChange = options.onOverlayChange;
    this.getRttMs = options.getRttMs || (() => 0);
    this.onLog = options.onLog;
  }

  isEnabled(): boolean {
    return this.config.enabled;
  }

  getConfig(): OnimushaAssistConfig {
    return { ...this.config };
  }

  setConfig(raw: unknown): OnimushaAssistConfig {
    const next = normalizeOnimushaAssistConfig(raw);
    const wasEnabled = this.config.enabled;
    this.config = next;
    this.detector.setConfig(next);
    if (!next.enabled && wasEnabled) {
      this.clearTimersAndOverlay("onimusha-assist:disabled");
    }
    return this.getConfig();
  }

  getOverlayButtonsMask(): number {
    let mask = 0;
    for (const buttonMask of this.activeButtons.keys()) {
      mask |= buttonMask;
    }
    return mask >>> 0;
  }

  getStatus(): OnimushaAssistStatus {
    const metrics = this.detector.getMetrics();
    const useExternal = this.hasExternalMetrics && metrics.framesProcessed === 0;
    return {
      enabled: this.config.enabled,
      pinkCount: useExternal ? this.externalPinkCount : metrics.pinkCount,
      blueCount: useExternal ? this.externalBlueCount : metrics.blueCount,
      pinkDelta: useExternal ? this.externalPinkDelta : metrics.pinkDelta,
      blueDelta: useExternal ? this.externalBlueDelta : metrics.blueDelta,
      pinkBaseline: metrics.pinkBaseline,
      blueBaseline: metrics.blueBaseline,
      pinkTriggers: this.pinkTriggers,
      blueTriggers: this.blueTriggers,
      lastTriggerKind: this.lastTriggerKind,
      lastTriggerAtMs: this.lastTriggerAtMs,
      lastScheduledDelayMs: this.lastScheduledDelayMs,
      lastRttMs: Math.round(this.lastRttMs * 10) / 10,
      lastProcessUs: useExternal ? this.externalProcessUs : metrics.lastProcessUs,
      avgProcessUs: useExternal ? this.externalProcessUs : metrics.avgProcessUs,
      overlayButtonsMask: this.getOverlayButtonsMask(),
      framesProcessed: metrics.framesProcessed,
    };
  }

  private clearTimersAndOverlay(reason: string): void {
    for (const timer of this.delayTimers) {
      clearTimeout(timer);
    }
    this.delayTimers.clear();

    for (const timer of this.releaseTimers.values()) {
      clearTimeout(timer);
    }
    this.releaseTimers.clear();

    const hadActive = this.activeButtons.size > 0;
    this.activeButtons.clear();
    if (hadActive) {
      this.onOverlayChange(reason);
    }
  }

  reset(clearStats = false): void {
    this.clearTimersAndOverlay("onimusha-assist:reset");
    this.detector.reset();
    this.lastExternalPinkTriggerAtMs = -1e9;
    this.lastExternalBlueTriggerAtMs = -1e9;
    this.hasExternalMetrics = false;
    this.externalPinkCount = 0;
    this.externalBlueCount = 0;
    this.externalPinkDelta = 0;
    this.externalBlueDelta = 0;
    this.externalProcessUs = 0;
    if (clearStats) {
      this.pinkTriggers = 0;
      this.blueTriggers = 0;
      this.lastTriggerKind = null;
      this.lastTriggerAtMs = 0;
      this.lastScheduledDelayMs = 0;
      this.lastRttMs = 0;
    }
  }

  private emitPulse(buttonName: AssistButtonName, reason: string): void {
    const mask = ASSIST_BUTTON_MASKS[buttonName];
    if (!mask) {
      return;
    }

    const existingRelease = this.releaseTimers.get(mask);
    if (existingRelease) {
      clearTimeout(existingRelease);
    }

    this.activeButtons.set(mask, Date.now());
    this.onOverlayChange(`${reason}:down`);

    const releaseTimer = setTimeout(() => {
      this.releaseTimers.delete(mask);
      this.activeButtons.delete(mask);
      this.onOverlayChange(`${reason}:up`);
    }, this.config.pulseMs);
    this.releaseTimers.set(mask, releaseTimer);
  }

  private scheduleKind(kind: AssistTriggerKind, nowMs: number, source: string): void {
    const baseDelayMs =
      kind === "pink" ? this.config.pinkDelayMs : this.config.blueDelayMs;
    const rawRtt = Number(this.getRttMs());
    const rttMs = Number.isFinite(rawRtt) && rawRtt > 0 ? rawRtt : 0;
    const effectiveDelayMs = this.config.rttCompensation
      ? Math.max(0, baseDelayMs - Math.round(rttMs / 2))
      : baseDelayMs;
    const buttonName =
      kind === "pink" ? this.config.kakeiButton : this.config.dodgeButton;

    if (kind === "pink") {
      this.pinkTriggers += 1;
    } else {
      this.blueTriggers += 1;
    }
    this.lastTriggerKind = kind;
    this.lastTriggerAtMs = nowMs;
    this.lastScheduledDelayMs = effectiveDelayMs;
    this.lastRttMs = rttMs;

    this.onLog?.(
      `trigger=${kind} source=${source} button=${buttonName} delay=${effectiveDelayMs}ms (base=${baseDelayMs}ms rtt=${rttMs.toFixed(1)}ms) pulse=${this.config.pulseMs}ms`
    );

    if (effectiveDelayMs <= 0) {
      this.emitPulse(buttonName, `onimusha-assist:${kind}`);
      return;
    }

    const delayTimer = setTimeout(() => {
      this.delayTimers.delete(delayTimer);
      if (!this.config.enabled) {
        return;
      }
      this.emitPulse(buttonName, `onimusha-assist:${kind}`);
    }, effectiveDelayMs);
    this.delayTimers.add(delayTimer);
  }

  processDecodedFrame(
    frame: Uint8Array,
    width: number,
    height: number,
    format: AssistFrameFormat,
    nowMs = Date.now()
  ): AssistDetectionResult | null {
    if (!this.config.enabled) {
      return null;
    }
    if (!this.config.autoKakei && !this.config.autoDodge) {
      return null;
    }

    const result = this.detector.processRawYuvFrame(frame, width, height, format, nowMs);
    if (result.triggered) {
      this.scheduleKind(result.triggered, nowMs, format);
    }
    return result;
  }

  triggerExternal(payload: AssistTriggerPayload, nowMs = Date.now()): boolean {
    if (!payload || typeof payload !== "object") {
      return false;
    }

    if (payload.forceTest) {
      const requestedButton = payload.button
        ? normalizeButtonName(payload.button, this.config.kakeiButton)
        : payload.kind === "blue"
          ? this.config.dodgeButton
          : this.config.kakeiButton;
      this.onLog?.(
        `manual-test button=${requestedButton} pulse=${this.config.pulseMs}ms`
      );
      this.emitPulse(requestedButton, "onimusha-assist:test");
      return true;
    }

    if (Number.isFinite(Number(payload.pinkCount))) {
      this.externalPinkCount = Number(payload.pinkCount);
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.blueCount))) {
      this.externalBlueCount = Number(payload.blueCount);
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.pinkDelta))) {
      this.externalPinkDelta = Number(payload.pinkDelta);
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.blueDelta))) {
      this.externalBlueDelta = Number(payload.blueDelta);
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.processUs))) {
      this.externalProcessUs = Number(payload.processUs);
      this.hasExternalMetrics = true;
    }

    const kind = payload.kind === "pink" || payload.kind === "blue" ? payload.kind : null;
    if (!kind || !this.config.enabled) {
      return false;
    }
    if (kind === "pink" && !this.config.autoKakei) {
      return false;
    }
    if (kind === "blue" && !this.config.autoDodge) {
      return false;
    }

    const lastAt =
      kind === "pink"
        ? this.lastExternalPinkTriggerAtMs
        : this.lastExternalBlueTriggerAtMs;
    if (nowMs - lastAt < this.config.cooldownMs) {
      return false;
    }
    if (kind === "pink") {
      this.lastExternalPinkTriggerAtMs = nowMs;
    } else {
      this.lastExternalBlueTriggerAtMs = nowMs;
    }

    this.scheduleKind(kind, nowMs, "webcodec");
    return true;
  }
}
