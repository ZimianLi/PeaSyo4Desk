import fs from "node:fs";
import path from "node:path";
import {
  GanryuKakeiModel,
  type GanryuModelManifest,
  type YuvFrameFormat,
} from "./onimushaModel.ts";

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

export interface AssistTriggerPayload {
  triggered?: unknown;
  forceTest?: unknown;
  button?: unknown;
  action?: unknown;
  prob?: unknown;
  inferUs?: unknown;
  brightPink?: unknown;
  brightBlue?: unknown;
  modelLoaded?: unknown;
  modelError?: unknown;
}

export const PINK_GATE_THRESHOLD = 8;
export const BLUE_GATE_THRESHOLD = 18;

export const ASSIST_BUTTON_MASKS: Record<AssistButtonName, number> = {
  cross: 1 << 0,
  circle: 1 << 1,
  square: 1 << 2,
  triangle: 1 << 3,
  l1: 1 << 8,
  r1: 1 << 9,
};

// Player manual attack / dodge buttons that suppress auto-assist briefly
const PLAYER_YIELD_BUTTONS =
  ASSIST_BUTTON_MASKS.square |
  ASSIST_BUTTON_MASKS.triangle |
  ASSIST_BUTTON_MASKS.circle;
const PLAYER_YIELD_DURATION_MS = 180;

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

export function chooseAssistAction(
  config: OnimushaAssistConfig,
  brightPink: number,
  brightBlue: number
): { action: AssistAction; button: AssistButtonName; extraDelayMs: number } | null {
  if (config.autoBlueDodge && brightBlue >= BLUE_GATE_THRESHOLD) {
    return { action: "dodge", button: config.dodgeButton, extraDelayMs: 0 };
  }
  if (config.autoIssen && brightPink < PINK_GATE_THRESHOLD) {
    return {
      action: "issen",
      button: config.issenButton,
      extraDelayMs: config.issenExtraDelayMs,
    };
  }
  if (config.autoKakei || (config.autoIssen && brightPink >= PINK_GATE_THRESHOLD)) {
    return { action: "kakei", button: config.kakeiButton, extraDelayMs: 0 };
  }
  return null;
}

export function resolveGanryuModelDir(customDir?: string): string | null {
  const candidates: string[] = [];
  if (customDir) candidates.push(customDir);
  const resPath = (process as { resourcesPath?: string }).resourcesPath;
  if (resPath) {
    candidates.push(path.join(resPath, "models", "ganryu_kakei"));
  }
  candidates.push(path.join(process.cwd(), "renderer", "public", "models", "ganryu_kakei"));
  candidates.push(path.join(process.cwd(), "app", "models", "ganryu_kakei"));
  for (const dir of candidates) {
    if (
      fs.existsSync(path.join(dir, "model.json")) &&
      fs.existsSync(path.join(dir, "model.bin"))
    ) {
      return dir;
    }
  }
  return null;
}

export function loadGanryuModelFromDisk(customDir?: string): GanryuKakeiModel {
  const dir = resolveGanryuModelDir(customDir);
  if (!dir) {
    throw new Error("GanryuKakeiNet model files not found");
  }
  const manifestRaw = fs.readFileSync(path.join(dir, "model.json"), "utf-8");
  const manifest = JSON.parse(manifestRaw) as GanryuModelManifest;
  const binBuf = fs.readFileSync(path.join(dir, manifest.weightsFile || "model.bin"));
  const aligned = new Uint8Array(binBuf.byteLength);
  aligned.set(binBuf);
  return new GanryuKakeiModel(manifest, aligned.buffer, 0);
}

export interface OnimushaAssistControllerOptions {
  onOverlayChange: (reason: string) => void;
  getRttMs?: () => number;
  onLog?: (message: string) => void;
  modelDir?: string;
}

export class OnimushaAssistController {
  private config: OnimushaAssistConfig = { ...DEFAULT_ONIMUSHA_ASSIST_CONFIG };
  private onOverlayChange: (reason: string) => void;
  private getRttMs: () => number;
  private onLog?: (message: string) => void;
  private modelDir?: string;

  private model: GanryuKakeiModel | null = null;
  private modelAttempted = false;
  private modelError: string | null = null;

  private activeButtons = new Map<number, number>();
  private delayTimers = new Set<ReturnType<typeof setTimeout>>();
  private releaseTimers = new Map<number, ReturnType<typeof setTimeout>>();

  private lastProb = 0;
  private peakProb = 0;
  private lastBrightPink = 0;
  private lastBrightBlue = 0;
  private lastAction: AssistAction | null = null;
  private triggers = 0;
  private kakeiTriggers = 0;
  private issenTriggers = 0;
  private dodgeTriggers = 0;
  private lastTriggerAtMs = -1e9;
  private lastScheduledDelayMs = 0;
  private lastRttMs = 0;
  private lastInferUs = 0;
  private avgInferUs = 0;
  private framesEvaluated = 0;
  private yieldUntilMs = 0;

  private externalModelLoaded = false;
  private externalModelError: string | null = null;
  private hasExternalMetrics = false;

  constructor(options: OnimushaAssistControllerOptions) {
    this.onOverlayChange = options.onOverlayChange;
    this.getRttMs = options.getRttMs || (() => 0);
    this.onLog = options.onLog;
    this.modelDir = options.modelDir;
  }

  ensureModelLoaded(): GanryuKakeiModel | null {
    if (this.model) return this.model;
    if (this.modelAttempted) return null;
    this.modelAttempted = true;
    try {
      this.model = loadGanryuModelFromDisk(this.modelDir);
      this.modelError = null;
      this.onLog?.(
        `loaded ${this.model.manifest.name} v${this.model.manifest.version} (${this.model.manifest.params ?? "?"} params)`
      );
      return this.model;
    } catch (err) {
      this.modelError = err instanceof Error ? err.message : String(err);
      this.onLog?.(`model load failed: ${this.modelError}`);
      return null;
    }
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
    if (next.enabled && !this.model && !this.hasExternalMetrics) {
      this.ensureModelLoaded();
    }
    if (!next.enabled && wasEnabled) {
      this.clearTimersAndOverlay("onimusha-assist:disabled");
      this.model?.resetHistory();
    }
    return this.getConfig();
  }

  observePlayerButtons(buttonsMask: number, nowMs = Date.now()): void {
    if (!this.config.yieldOnPlayerAttack) return;
    if ((buttonsMask & PLAYER_YIELD_BUTTONS) !== 0) {
      this.yieldUntilMs = nowMs + PLAYER_YIELD_DURATION_MS;
    }
  }

  getOverlayButtonsMask(): number {
    let mask = 0;
    for (const buttonMask of this.activeButtons.keys()) {
      mask |= buttonMask;
    }
    return mask >>> 0;
  }

  getStatus(nowMs = Date.now()): OnimushaAssistStatus {
    const useExt = this.hasExternalMetrics && this.framesEvaluated === 0;
    return {
      enabled: this.config.enabled,
      modelLoaded: useExt ? this.externalModelLoaded : this.model !== null,
      modelName: this.model?.manifest.name || "GanryuKakeiNet",
      modelError: useExt ? this.externalModelError : this.modelError,
      lastProb: Math.round(this.lastProb * 1000) / 1000,
      peakProb: Math.round(this.peakProb * 1000) / 1000,
      lastBrightPink: this.lastBrightPink,
      lastBrightBlue: this.lastBrightBlue,
      lastAction: this.lastAction,
      triggers: this.triggers,
      kakeiTriggers: this.kakeiTriggers,
      issenTriggers: this.issenTriggers,
      dodgeTriggers: this.dodgeTriggers,
      lastTriggerAtMs: this.lastTriggerAtMs > 0 ? this.lastTriggerAtMs : 0,
      lastScheduledDelayMs: this.lastScheduledDelayMs,
      lastRttMs: Math.round(this.lastRttMs * 10) / 10,
      lastInferUs: Math.round(this.lastInferUs),
      avgInferUs: Math.round(this.avgInferUs),
      overlayButtonsMask: this.getOverlayButtonsMask(),
      framesEvaluated: this.framesEvaluated,
      yielding: this.config.yieldOnPlayerAttack && nowMs < this.yieldUntilMs,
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
    this.model?.resetHistory();
    this.lastTriggerAtMs = -1e9;
    this.yieldUntilMs = 0;
    this.peakProb = 0;
    this.lastProb = 0;
    this.lastBrightPink = 0;
    this.lastBrightBlue = 0;
    this.hasExternalMetrics = false;
    this.externalModelLoaded = false;
    this.externalModelError = null;
    if (clearStats) {
      this.triggers = 0;
      this.kakeiTriggers = 0;
      this.issenTriggers = 0;
      this.dodgeTriggers = 0;
      this.lastAction = null;
      this.lastScheduledDelayMs = 0;
      this.lastRttMs = 0;
      this.framesEvaluated = 0;
      this.avgInferUs = 0;
      this.lastInferUs = 0;
    }
  }

  private emitPulse(buttonName: AssistButtonName, reason: string): void {
    const mask = ASSIST_BUTTON_MASKS[buttonName];
    if (!mask) return;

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

  private scheduleAction(
    action: AssistAction,
    buttonName: AssistButtonName,
    extraDelayMs: number,
    nowMs: number,
    source: string,
    prob: number
  ): void {
    const rawRtt = Number(this.getRttMs());
    const rttMs = Number.isFinite(rawRtt) && rawRtt > 0 ? rawRtt : 0;
    const baseDelayMs = this.config.triggerDelayMs + extraDelayMs;
    const effectiveDelayMs = this.config.rttCompensation
      ? Math.max(0, baseDelayMs - Math.round(rttMs / 2))
      : baseDelayMs;

    this.triggers += 1;
    if (action === "kakei") this.kakeiTriggers += 1;
    else if (action === "issen") this.issenTriggers += 1;
    else this.dodgeTriggers += 1;

    this.lastAction = action;
    this.lastTriggerAtMs = nowMs;
    this.lastScheduledDelayMs = effectiveDelayMs;
    this.lastRttMs = rttMs;

    this.onLog?.(
      `${action} source=${source} prob=${prob.toFixed(3)} pink=${this.lastBrightPink} blue=${this.lastBrightBlue} button=${buttonName} delay=${effectiveDelayMs}ms (base=${baseDelayMs}ms rtt=${rttMs.toFixed(1)}ms) pulse=${this.config.pulseMs}ms`
    );

    if (effectiveDelayMs <= 0) {
      this.emitPulse(buttonName, `onimusha-assist:${action}`);
      return;
    }

    const delayTimer = setTimeout(() => {
      this.delayTimers.delete(delayTimer);
      if (!this.config.enabled) return;
      this.emitPulse(buttonName, `onimusha-assist:${action}`);
    }, effectiveDelayMs);
    this.delayTimers.add(delayTimer);
  }

  processDecodedFrame(
    frame: Uint8Array,
    width: number,
    height: number,
    format: YuvFrameFormat,
    nowMs = Date.now()
  ): {
    prob: number;
    triggered: boolean;
    action: AssistAction | null;
    brightPink: number;
    brightBlue: number;
    inferUs: number;
  } | null {
    if (
      !this.config.enabled ||
      (!this.config.autoKakei && !this.config.autoIssen && !this.config.autoBlueDodge)
    ) {
      return null;
    }
    const model = this.ensureModelLoaded();
    if (!model) return null;

    const out = model.ingestYuvFrame(frame, width, height, format, nowMs);
    if (!out) return null;

    this.lastProb = out.prob;
    this.lastBrightPink = out.brightPink;
    this.lastBrightBlue = out.brightBlue;
    if (out.prob > this.peakProb) this.peakProb = out.prob;
    else this.peakProb = this.peakProb * 0.96 + out.prob * 0.04;
    this.lastInferUs = out.inferUs;
    this.framesEvaluated += 1;
    this.avgInferUs =
      this.framesEvaluated === 1
        ? out.inferUs
        : this.avgInferUs * 0.9 + out.inferUs * 0.1;

    const isYielding = this.config.yieldOnPlayerAttack && nowMs < this.yieldUntilMs;
    const cooldownOk = nowMs - this.lastTriggerAtMs >= this.config.cooldownMs;
    if (out.prob >= this.config.threshold && !isYielding && cooldownOk) {
      const choice = chooseAssistAction(this.config, out.brightPink, out.brightBlue);
      if (choice) {
        this.scheduleAction(
          choice.action,
          choice.button,
          choice.extraDelayMs,
          nowMs,
          format,
          out.prob
        );
        return {
          prob: out.prob,
          triggered: true,
          action: choice.action,
          brightPink: out.brightPink,
          brightBlue: out.brightBlue,
          inferUs: out.inferUs,
        };
      }
    }

    return {
      prob: out.prob,
      triggered: false,
      action: null,
      brightPink: out.brightPink,
      brightBlue: out.brightBlue,
      inferUs: out.inferUs,
    };
  }

  triggerExternal(payload: AssistTriggerPayload, nowMs = Date.now()): boolean {
    if (!payload || typeof payload !== "object") return false;

    if (payload.forceTest) {
      const requestedButton = payload.button
        ? normalizeButtonName(payload.button, this.config.kakeiButton)
        : this.config.kakeiButton;
      this.onLog?.(
        `manual-test button=${requestedButton} pulse=${this.config.pulseMs}ms`
      );
      this.emitPulse(requestedButton, "onimusha-assist:test");
      return true;
    }

    if (payload.modelLoaded !== undefined) {
      this.externalModelLoaded = Boolean(payload.modelLoaded);
      this.hasExternalMetrics = true;
    }
    if (payload.modelError !== undefined) {
      this.externalModelError = payload.modelError ? String(payload.modelError) : null;
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.prob))) {
      const prob = Number(payload.prob);
      this.lastProb = prob;
      if (prob > this.peakProb) this.peakProb = prob;
      else this.peakProb = this.peakProb * 0.95 + prob * 0.05;
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.brightPink))) {
      this.lastBrightPink = Math.round(Number(payload.brightPink));
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.brightBlue))) {
      this.lastBrightBlue = Math.round(Number(payload.brightBlue));
      this.hasExternalMetrics = true;
    }
    if (Number.isFinite(Number(payload.inferUs))) {
      const iu = Number(payload.inferUs);
      this.lastInferUs = iu;
      this.avgInferUs = this.avgInferUs === 0 ? iu : this.avgInferUs * 0.9 + iu * 0.1;
      this.hasExternalMetrics = true;
    }

    if (!payload.triggered || !this.config.enabled) {
      return false;
    }
    const isYielding = this.config.yieldOnPlayerAttack && nowMs < this.yieldUntilMs;
    const cooldownOk = nowMs - this.lastTriggerAtMs >= this.config.cooldownMs;
    if (isYielding || !cooldownOk) {
      return false;
    }

    const choice = chooseAssistAction(
      this.config,
      this.lastBrightPink,
      this.lastBrightBlue
    );
    if (!choice) {
      return false;
    }

    this.scheduleAction(
      choice.action,
      choice.button,
      choice.extraDelayMs,
      nowMs,
      "webcodec",
      this.lastProb
    );
    return true;
  }
}
