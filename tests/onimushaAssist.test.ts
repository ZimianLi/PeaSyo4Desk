import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import {
  ASSIST_BUTTON_MASKS,
  BLUE_GATE_THRESHOLD,
  DEFAULT_ONIMUSHA_ASSIST_CONFIG,
  OnimushaAssistController,
  PINK_GATE_THRESHOLD,
  chooseAssistAction,
  loadGanryuModelFromDisk,
  normalizeOnimushaAssistConfig,
  resolveGanryuModelDir,
} from "../main/stream/onimushaAssist.ts";
import { GanryuKakeiModel, type GanryuModelManifest } from "../main/stream/onimushaModel.ts";

const FFMPEG_PATH = "D:\\Program Files\\ffmpeg-7.1.1-essentials_build\\bin\\ffmpeg.exe";
const VIDEO_VAL =
  "C:\\Users\\elex\\.gemini\\antigravity\\brain\\bfbc288b-885a-438c-b45c-ec7a7b2a767a\\scratch\\ganryu_train\\videos\\v4_z71R.mp4";
const DATASET_PATH =
  "C:\\Users\\elex\\.gemini\\antigravity\\brain\\bfbc288b-885a-438c-b45c-ec7a7b2a767a\\scratch\\ganryu_train\\dataset_ganryu.npz";
const MODEL_DIR = path.resolve(
  "E:\\Github\\PeaSyo4Desk\\renderer\\public\\models\\ganryu_kakei"
);

test("PyTorch <-> TypeScript numerical parity on exported reference tensor", () => {
  const dir = resolveGanryuModelDir(MODEL_DIR);
  assert.ok(dir, `model dir missing: ${MODEL_DIR}`);
  const model = loadGanryuModelFromDisk(dir);
  const manifest = model.manifest as GanryuModelManifest;
  assert.ok(manifest.parityRefFile, "parityRefFile missing in model.json");
  assert.equal(typeof manifest.parityExpectedProb, "number");

  const refBuf = fs.readFileSync(path.join(dir, manifest.parityRefFile));
  const aligned = new Uint8Array(refBuf.byteLength);
  aligned.set(refBuf);
  const refTensor = new Float32Array(aligned.buffer, 0, 10 * 45 * 80);

  const tsProb = model.inferTensor(refTensor);
  const diff = Math.abs(tsProb - manifest.parityExpectedProb!);
  console.log(
    `Parity check: PyTorch=${manifest.parityExpectedProb!.toFixed(6)} TS=${tsProb.toFixed(6)} diff=${diff.toExponential(2)}`
  );
  assert.ok(diff < 1e-4, `Expected parity diff < 1e-4, got ${diff}`);
});

test("NV12, I420, and RGBA input ingestion produce consistent probabilities", () => {
  const modelDir = resolveGanryuModelDir(MODEL_DIR)!;
  const w = 160;
  const h = 90;

  const makeNv12 = (yVal: number): Uint8Array => {
    const b = new Uint8Array((w * h * 3) / 2);
    b.fill(yVal, 0, w * h);
    b.fill(128, w * h);
    return b;
  };
  const makeI420 = (yVal: number): Uint8Array => {
    const b = new Uint8Array((w * h * 3) / 2);
    b.fill(yVal, 0, w * h);
    b.fill(128, w * h);
    return b;
  };
  const makeRgba = (yVal: number): Uint8Array => {
    const rgb = Math.max(0, Math.min(255, Math.round(1.164 * (yVal - 16))));
    const b = new Uint8Array(w * h * 4);
    for (let i = 0; i < b.length; i += 4) {
      b[i] = rgb;
      b[i + 1] = rgb;
      b[i + 2] = rgb;
      b[i + 3] = 255;
    }
    return b;
  };

  const mNv12 = loadGanryuModelFromDisk(modelDir);
  const mI420 = loadGanryuModelFromDisk(modelDir);
  const mRgba = loadGanryuModelFromDisk(modelDir);

  let pNv12 = -1;
  let pI420 = -1;
  let pRgba = -1;
  const seq = [40, 55, 70, 95];
  for (let i = 0; i < seq.length; i += 1) {
    const t = i * 70;
    const r1 = mNv12.ingestYuvFrame(makeNv12(seq[i]), w, h, "NV12", t);
    const r2 = mI420.ingestYuvFrame(makeI420(seq[i]), w, h, "I420", t);
    const r3 = mRgba.ingestRgbaFrame(makeRgba(seq[i]), w, h, t);
    if (r1) pNv12 = r1.prob;
    if (r2) pI420 = r2.prob;
    if (r3) pRgba = r3.prob;
  }

  assert.ok(pNv12 >= 0 && pNv12 <= 1);
  assert.ok(Math.abs(pNv12 - pI420) < 1e-6, `NV12 vs I420 mismatch: ${pNv12} vs ${pI420}`);
  assert.ok(Math.abs(pNv12 - pRgba) < 0.05, `NV12 vs RGBA mismatch: ${pNv12} vs ${pRgba}`);
});

test("Player-attack yield, RTT/2 delay, manual test button, and clean release", async () => {
  const transitions: number[] = [];
  const ctrl = new OnimushaAssistController({
    onOverlayChange: () => {
      transitions.push(ctrl.getOverlayButtonsMask());
    },
    getRttMs: () => 40,
    modelDir: MODEL_DIR,
  });

  ctrl.setConfig({
    ...DEFAULT_ONIMUSHA_ASSIST_CONFIG,
    enabled: true,
    triggerDelayMs: 50,
    pulseMs: 40,
    yieldOnPlayerAttack: true,
    rttCompensation: true,
  });
  assert.equal(ctrl.getStatus().modelLoaded, true, "model should load on enable");

  // Manual attack suppresses external auto-kakei trigger during 180ms yield window
  ctrl.observePlayerButtons(ASSIST_BUTTON_MASKS.square, 1000);
  assert.equal(ctrl.triggerExternal({ triggered: true, prob: 0.9 }, 1050), false);

  // After yield window -> fires L1 with RTT/2 compensation (50 - 20 = 30ms)
  assert.equal(ctrl.triggerExternal({ triggered: true, prob: 0.9 }, 1250), true);
  assert.equal(ctrl.getStatus().lastScheduledDelayMs, 30);
  await new Promise((r) => setTimeout(r, 110));
  assert.ok(transitions.includes(ASSIST_BUTTON_MASKS.l1), "should emit L1");
  assert.equal(ctrl.getOverlayButtonsMask(), 0, "should release L1");

  // Manual test button bypasses enabled=false
  ctrl.setConfig({ ...DEFAULT_ONIMUSHA_ASSIST_CONFIG, enabled: false });
  assert.equal(ctrl.triggerExternal({ forceTest: true, button: "r1" }), true);
  assert.equal(ctrl.getOverlayButtonsMask(), ASSIST_BUTTON_MASKS.r1);
  ctrl.reset();
  assert.equal(ctrl.getOverlayButtonsMask(), 0);
});

test("Action routing: autoIssen skips pink attacks, AI-gated blue dodge fires only when triggered", async () => {
  const cfg = normalizeOnimushaAssistConfig({
    enabled: true,
    autoKakei: true,
    kakeiButton: "l1",
    autoIssen: true,
    issenButton: "square",
    issenExtraDelayMs: 20,
    autoBlueDodge: true,
    dodgeButton: "circle",
  });

  // Normal non-pink, non-blue attack -> Issen (square) with extra delay
  assert.deepEqual(chooseAssistAction(cfg, 0, 0), {
    action: "issen",
    button: "square",
    extraDelayMs: 20,
  });

  // Pink attack -> MUST fall back to Kakei (L1), never Issen!
  assert.deepEqual(chooseAssistAction(cfg, PINK_GATE_THRESHOLD + 7, 0), {
    action: "kakei",
    button: "l1",
    extraDelayMs: 0,
  });

  // Even when autoKakei=false, autoIssen still routes pink attacks to Kakei
  const issenOnlyCfg = { ...cfg, autoKakei: false };
  assert.deepEqual(chooseAssistAction(issenOnlyCfg, PINK_GATE_THRESHOLD, 0), {
    action: "kakei",
    button: "l1",
    extraDelayMs: 0,
  });

  // Strong blue flash in upper enemy zone -> Dodge (circle)
  assert.deepEqual(chooseAssistAction(cfg, 0, BLUE_GATE_THRESHOLD + 4), {
    action: "dodge",
    button: "circle",
    extraDelayMs: 0,
  });

  // Controller ignores calm blue floor when AI did NOT confirm attack (triggered=false)
  const seen: number[] = [];
  const ctrl = new OnimushaAssistController({
    onOverlayChange: () => seen.push(ctrl.getOverlayButtonsMask()),
    modelDir: MODEL_DIR,
  });
  ctrl.setConfig({ ...cfg, pulseMs: 25, triggerDelayMs: 0, rttCompensation: false, cooldownMs: 200 });
  assert.equal(
    ctrl.triggerExternal({ triggered: false, prob: 0.25, brightBlue: 30 }, 1000),
    false
  );
  assert.equal(ctrl.getStatus().dodgeTriggers, 0);

  // Triggered + brightBlue -> circle
  assert.equal(
    ctrl.triggerExternal({ triggered: true, prob: 0.9, brightPink: 0, brightBlue: 24 }, 1000),
    true
  );
  assert.equal(ctrl.getOverlayButtonsMask(), ASSIST_BUTTON_MASKS.circle);
  assert.equal(ctrl.getStatus().dodgeTriggers, 1);

  // Triggered + brightPink -> L1
  assert.equal(
    ctrl.triggerExternal({ triggered: true, prob: 0.9, brightPink: 15, brightBlue: 0 }, 1300),
    true
  );
  assert.equal(ctrl.getStatus().kakeiTriggers, 1);

  // Triggered + normal -> square (with 20ms issenExtraDelayMs)
  assert.equal(
    ctrl.triggerExternal({ triggered: true, prob: 0.9, brightPink: 1, brightBlue: 0 }, 1600),
    true
  );
  assert.equal(ctrl.getStatus().issenTriggers, 1);
  assert.equal(ctrl.getStatus().lastScheduledDelayMs, 20);
  await new Promise((r) => setTimeout(r, 80));
  assert.ok(seen.includes(ASSIST_BUTTON_MASKS.square), "should have pulsed square for Issen");
  ctrl.reset();
  assert.equal(ctrl.getOverlayButtonsMask(), 0);
});

const hasValVideo = fs.existsSync(FFMPEG_PATH) && fs.existsSync(VIDEO_VAL) && fs.existsSync(DATASET_PATH);

test(
  "Inference speed benchmark on held-out real vanilla video v4_z71R",
  { skip: !hasValVideo },
  () => {
    const model = loadGanryuModelFromDisk(MODEL_DIR);
    const w = 320;
    const h = 180;
    // Decode 30 seconds of active combat (t=30s..60s) at 60fps equivalent (30fps source)
    const res = spawnSync(
      FFMPEG_PATH,
      [
        "-v",
        "error",
        "-ss",
        "30",
        "-t",
        "30",
        "-i",
        VIDEO_VAL,
        "-vf",
        `scale=${w}:${h}`,
        "-pix_fmt",
        "nv12",
        "-f",
        "rawvideo",
        "pipe:1",
      ],
      { maxBuffer: 128 * 1024 * 1024 }
    );
    assert.equal(res.status, 0);
    const frameSize = (w * h * 3) / 2;
    const nFrames = Math.floor(res.stdout.length / frameSize);
    assert.ok(nFrames > 100);

    let totalUs = 0;
    let evalCount = 0;
    let maxProb = 0;
    let hitsOverThr = 0;
    const thr = model.manifest.recommendedThreshold ?? 0.65;

    for (let i = 0; i < nFrames; i += 1) {
      const frame = res.stdout.subarray(i * frameSize, (i + 1) * frameSize);
      const out = model.ingestYuvFrame(frame, w, h, "NV12", i * 33.333);
      if (out) {
        totalUs += out.inferUs;
        evalCount += 1;
        if (out.prob > maxProb) maxProb = out.prob;
        if (out.prob >= thr) hitsOverThr += 1;
      }
    }

    const avgMs = totalUs / Math.max(1, evalCount) / 1000;
    console.log(
      `v4_z71R 30s benchmark: evalCount=${evalCount} avgInfer=${avgMs.toFixed(3)}ms maxProb=${maxProb.toFixed(3)} overThr(${thr})=${hitsOverThr}`
    );
    assert.ok(avgMs < 2.5, `Expected avg inference < 2.5ms, got ${avgMs.toFixed(3)}ms`);
  }
);
