export type AssistButtonName =
  | "l1"
  | "r1"
  | "circle"
  | "cross"
  | "square"
  | "triangle";

export type AssistTriggerKind = "pink" | "blue";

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

export interface AssistDetectionResult {
  triggered: AssistTriggerKind | null;
  pinkCount: number;
  blueCount: number;
  pinkDelta: number;
  blueDelta: number;
  processUs: number;
}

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

const SAMPLE_WIDTH = 160;
const SAMPLE_HEIGHT = 90;
const GRID_COLS = 56;
const GRID_ROWS = 34;
const ROI_X_START_RATIO = 0.15;
const ROI_X_END_RATIO = 0.85;
const ROI_Y_START_RATIO = 0.1;
const ROI_Y_END_RATIO = 0.84;
const BASELINE_EMA_ALPHA = 0.08;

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

export class OnimushaRgbaDetector {
  private config: OnimushaAssistConfig;
  private pinkBaseline = 0;
  private blueBaseline = 0;
  private baselineInitialized = false;
  private pinkConsecutive = 0;
  private blueConsecutive = 0;
  private lastPinkTriggerAtMs = -1e9;
  private lastBlueTriggerAtMs = -1e9;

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
  }

  processRgbaFrame(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    nowMs = Date.now()
  ): AssistDetectionResult {
    const startUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;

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
      const endUs =
        typeof performance !== "undefined" && typeof performance.now === "function"
          ? performance.now() * 1000
          : Date.now() * 1000;
      return {
        triggered: null,
        pinkCount,
        blueCount,
        pinkDelta: 0,
        blueDelta: 0,
        processUs: Math.max(0, endUs - startUs),
      };
    }

    const pinkDelta = Math.max(0, pinkCount - this.pinkBaseline);
    const blueDelta = Math.max(0, blueCount - this.blueBaseline);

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

    const endUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;

    return {
      triggered,
      pinkCount,
      blueCount,
      pinkDelta,
      blueDelta,
      processUs: Math.max(0, endUs - startUs),
    };
  }
}

export class WebCodecsVideoFrameSampler {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private detector: OnimushaRgbaDetector;

  constructor(config?: Partial<OnimushaAssistConfig>) {
    this.detector = new OnimushaRgbaDetector(config);
  }

  setConfig(config: OnimushaAssistConfig): void {
    this.detector.setConfig(config);
  }

  reset(): void {
    this.detector.reset();
  }

  private ensureContext(): CanvasRenderingContext2D | null {
    if (this.ctx) {
      return this.ctx;
    }
    if (typeof document === "undefined") {
      return null;
    }
    const canvas = document.createElement("canvas");
    canvas.width = SAMPLE_WIDTH;
    canvas.height = SAMPLE_HEIGHT;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      return null;
    }
    this.canvas = canvas;
    this.ctx = ctx;
    return ctx;
  }

  sampleVideoFrame(frame: VideoFrame, nowMs = Date.now()): AssistDetectionResult | null {
    const ctx = this.ensureContext();
    if (!ctx) {
      return null;
    }
    try {
      ctx.drawImage(frame, 0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT);
      const imageData = ctx.getImageData(0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT);
      return this.detector.processRgbaFrame(
        imageData.data,
        SAMPLE_WIDTH,
        SAMPLE_HEIGHT,
        nowMs
      );
    } catch {
      return null;
    }
  }

  dispose(): void {
    this.ctx = null;
    this.canvas = null;
    this.detector.reset();
  }
}
