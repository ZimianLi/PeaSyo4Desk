import {
  GanryuKakeiModel,
  type GanryuModelManifest,
} from "./onimushaModel";

export type AssistButtonName =
  | "l1"
  | "r1"
  | "circle"
  | "cross"
  | "square"
  | "triangle";

export type AssistAction = "kakei" | "issen" | "dodge";

export interface OnimushaAssistConfig {
  enabled: boolean;
  autoKakei: boolean;
  kakeiButton: AssistButtonName;
  autoIssen: boolean;
  issenButton: AssistButtonName;
  issenExtraDelayMs: number;
  autoBlueDodge: boolean;
  dodgeButton: AssistButtonName;
  threshold: number;
  triggerDelayMs: number;
  pulseMs: number;
  cooldownMs: number;
  yieldOnPlayerAttack: boolean;
  rttCompensation: boolean;
}

export interface OnimushaAssistStatus {
  enabled: boolean;
  modelLoaded: boolean;
  modelName: string;
  modelError: string | null;
  lastProb: number;
  peakProb: number;
  lastBrightPink: number;
  lastBrightBlue: number;
  lastAction: AssistAction | null;
  triggers: number;
  kakeiTriggers: number;
  issenTriggers: number;
  dodgeTriggers: number;
  lastTriggerAtMs: number;
  lastScheduledDelayMs: number;
  lastRttMs: number;
  lastInferUs: number;
  avgInferUs: number;
  overlayButtonsMask: number;
  framesEvaluated: number;
  yielding: boolean;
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
  kakeiButton: "l1",
  autoIssen: false,
  issenButton: "square",
  issenExtraDelayMs: 0,
  autoBlueDodge: false,
  dodgeButton: "circle",
  threshold: 0.75,
  triggerDelayMs: 0,
  pulseMs: 60,
  cooldownMs: 450,
  yieldOnPlayerAttack: true,
  rttCompensation: true,
};

const clampNumber = (
  value: unknown,
  min: number,
  max: number,
  fallback: number
): number => {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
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
    autoKakei:
      src.autoKakei === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.autoKakei
        : Boolean(src.autoKakei),
    kakeiButton: normalizeButtonName(
      src.kakeiButton,
      DEFAULT_ONIMUSHA_ASSIST_CONFIG.kakeiButton
    ),
    autoIssen:
      src.autoIssen === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.autoIssen
        : Boolean(src.autoIssen),
    issenButton: normalizeButtonName(
      src.issenButton,
      DEFAULT_ONIMUSHA_ASSIST_CONFIG.issenButton
    ),
    issenExtraDelayMs: Math.round(
      clampNumber(
        src.issenExtraDelayMs,
        0,
        150,
        DEFAULT_ONIMUSHA_ASSIST_CONFIG.issenExtraDelayMs
      )
    ),
    autoBlueDodge:
      src.autoBlueDodge === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.autoBlueDodge
        : Boolean(src.autoBlueDodge),
    dodgeButton: normalizeButtonName(
      src.dodgeButton,
      DEFAULT_ONIMUSHA_ASSIST_CONFIG.dodgeButton
    ),
    threshold:
      Math.round(
        clampNumber(src.threshold, 0.35, 0.95, DEFAULT_ONIMUSHA_ASSIST_CONFIG.threshold) *
          100
      ) / 100,
    triggerDelayMs: Math.round(
      clampNumber(
        src.triggerDelayMs,
        0,
        200,
        DEFAULT_ONIMUSHA_ASSIST_CONFIG.triggerDelayMs
      )
    ),
    pulseMs: Math.round(
      clampNumber(src.pulseMs, 25, 150, DEFAULT_ONIMUSHA_ASSIST_CONFIG.pulseMs)
    ),
    cooldownMs: Math.round(
      clampNumber(src.cooldownMs, 200, 1200, DEFAULT_ONIMUSHA_ASSIST_CONFIG.cooldownMs)
    ),
    yieldOnPlayerAttack:
      src.yieldOnPlayerAttack === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.yieldOnPlayerAttack
        : Boolean(src.yieldOnPlayerAttack),
    rttCompensation:
      src.rttCompensation === undefined
        ? DEFAULT_ONIMUSHA_ASSIST_CONFIG.rttCompensation
        : Boolean(src.rttCompensation),
  };
};

const SAMPLE_W = 80;
const SAMPLE_H = 45;

export class WebCodecsModelSampler {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private model: GanryuKakeiModel | null = null;
  private loading = false;
  private modelError: string | null = null;
  private lastTriggerAtMs = -1e9;
  private config: OnimushaAssistConfig;

  constructor(config?: Partial<OnimushaAssistConfig>) {
    this.config = normalizeOnimushaAssistConfig(config);
  }

  setConfig(config: OnimushaAssistConfig): void {
    this.config = config;
  }

  isLoaded(): boolean {
    return this.model !== null;
  }

  getError(): string | null {
    return this.modelError;
  }

  async ensureLoaded(): Promise<boolean> {
    if (this.model) return true;
    if (this.loading) return false;
    this.loading = true;
    try {
      const manifestRes = await fetch("/models/ganryu_kakei/model.json");
      if (!manifestRes.ok) {
        throw new Error(`HTTP ${manifestRes.status} loading model.json`);
      }
      const manifest = (await manifestRes.json()) as GanryuModelManifest;
      const weightsRes = await fetch(
        `/models/ganryu_kakei/${manifest.weightsFile || "model.bin"}`
      );
      if (!weightsRes.ok) {
        throw new Error(`HTTP ${weightsRes.status} loading model.bin`);
      }
      const binBuf = await weightsRes.arrayBuffer();
      this.model = new GanryuKakeiModel(manifest, binBuf, 0);
      this.modelError = null;
      return true;
    } catch (err) {
      this.modelError = err instanceof Error ? err.message : String(err);
      return false;
    } finally {
      this.loading = false;
    }
  }

  reset(): void {
    this.model?.resetHistory();
    this.lastTriggerAtMs = -1e9;
  }

  private ensureContext(): CanvasRenderingContext2D | null {
    if (this.ctx) return this.ctx;
    if (typeof document === "undefined") return null;
    const canvas = document.createElement("canvas");
    canvas.width = SAMPLE_W;
    canvas.height = SAMPLE_H;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    this.canvas = canvas;
    this.ctx = ctx;
    return ctx;
  }

  sampleVideoFrame(
    frame: VideoFrame,
    nowMs = Date.now()
  ): {
    triggered: boolean;
    prob: number;
    inferUs: number;
    brightPink: number;
    brightBlue: number;
  } | null {
    if (!this.model) return null;
    const ctx = this.ensureContext();
    if (!ctx) return null;
    try {
      ctx.drawImage(frame, 0, 0, SAMPLE_W, SAMPLE_H);
      const imageData = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
      const out = this.model.ingestRgbaFrame(
        imageData.data,
        SAMPLE_W,
        SAMPLE_H,
        nowMs
      );
      if (!out) return null;
      const anyEnabled =
        this.config.autoKakei || this.config.autoIssen || this.config.autoBlueDodge;
      const cooldownOk = nowMs - this.lastTriggerAtMs >= this.config.cooldownMs;
      const triggered = anyEnabled && out.prob >= this.config.threshold && cooldownOk;
      if (triggered) {
        this.lastTriggerAtMs = nowMs;
      }
      return {
        triggered,
        prob: out.prob,
        inferUs: out.inferUs,
        brightPink: out.brightPink,
        brightBlue: out.brightBlue,
      };
    } catch {
      return null;
    }
  }

  dispose(): void {
    this.ctx = null;
    this.canvas = null;
    this.model = null;
  }
}
