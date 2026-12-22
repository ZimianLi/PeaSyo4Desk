import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import test from "node:test";
import {
  ASSIST_BUTTON_MASKS,
  DEFAULT_ONIMUSHA_ASSIST_CONFIG,
  OnimushaAssistController,
  OnimushaColorDetector,
  normalizeOnimushaAssistConfig,
  type AssistFrameFormat,
} from "../main/stream/onimushaAssist.ts";
import { OnimushaRgbaDetector } from "../renderer/lib/onimushaAssist.ts";

const FFMPEG_PATH = "D:\\Program Files\\ffmpeg-7.1.1-essentials_build\\bin\\ffmpeg.exe";
const VIDEO_BENKEI =
  "C:\\Users\\elex\\.gemini\\antigravity\\brain\\bfbc288b-885a-438c-b45c-ec7a7b2a767a\\scratch\\bili\\benkei.mp4";
const VIDEO_GANRYU =
  "C:\\Users\\elex\\.gemini\\antigravity\\brain\\bfbc288b-885a-438c-b45c-ec7a7b2a767a\\scratch\\bili\\ganryu.mp4";
const VIDEO_YOSHITSUNE = "E:\\Github\\onimusha-auto-issen\\2026-10-27.11-05-25.mp4";

function makeSolidNv12(
  width: number,
  height: number,
  yVal: number,
  uVal: number,
  vVal: number,
  patch?: { x0: number; y0: number; x1: number; y1: number; y: number; u: number; v: number }
): Uint8Array {
  const buf = new Uint8Array(Math.floor((width * height * 3) / 2));
  buf.fill(yVal, 0, width * height);
  for (let i = width * height; i < buf.length; i += 2) {
    buf[i] = uVal;
    buf[i + 1] = vVal;
  }
  if (patch) {
    for (let y = patch.y0; y < patch.y1; y += 1) {
      for (let x = patch.x0; x < patch.x1; x += 1) {
        buf[y * width + x] = patch.y;
        const uvIdx = width * height + (y >> 1) * width + (x & ~1);
        buf[uvIdx] = patch.u;
        buf[uvIdx + 1] = patch.v;
      }
    }
  }
  return buf;
}

function makeSolidI420(
  width: number,
  height: number,
  yVal: number,
  uVal: number,
  vVal: number,
  patch?: { x0: number; y0: number; x1: number; y1: number; y: number; u: number; v: number }
): Uint8Array {
  const ySize = width * height;
  const cWidth = width >> 1;
  const cSize = cWidth * (height >> 1);
  const buf = new Uint8Array(ySize + cSize * 2);
  buf.fill(yVal, 0, ySize);
  buf.fill(uVal, ySize, ySize + cSize);
  buf.fill(vVal, ySize + cSize);
  if (patch) {
    for (let y = patch.y0; y < patch.y1; y += 1) {
      for (let x = patch.x0; x < patch.x1; x += 1) {
        buf[y * width + x] = patch.y;
        const ci = (y >> 1) * cWidth + (x >> 1);
        buf[ySize + ci] = patch.u;
        buf[ySize + cSize + ci] = patch.v;
      }
    }
  }
  return buf;
}

function makeSolidI010(
  width: number,
  height: number,
  yVal8: number,
  uVal8: number,
  vVal8: number,
  patch?: { x0: number; y0: number; x1: number; y1: number; y: number; u: number; v: number }
): Uint8Array {
  const ySize = width * height;
  const cWidth = width >> 1;
  const cSize = cWidth * (height >> 1);
  const buf = new Uint8Array((ySize + cSize * 2) * 2);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < ySize; i += 1) {
    dv.setUint16(i * 2, yVal8 << 2, true);
  }
  for (let i = 0; i < cSize; i += 1) {
    dv.setUint16((ySize + i) * 2, uVal8 << 2, true);
    dv.setUint16((ySize + cSize + i) * 2, vVal8 << 2, true);
  }
  if (patch) {
    for (let y = patch.y0; y < patch.y1; y += 1) {
      for (let x = patch.x0; x < patch.x1; x += 1) {
        dv.setUint16((y * width + x) * 2, patch.y << 2, true);
        const ci = (y >> 1) * cWidth + (x >> 1);
        dv.setUint16((ySize + ci) * 2, patch.u << 2, true);
        dv.setUint16((ySize + cSize + ci) * 2, patch.v << 2, true);
      }
    }
  }
  return buf;
}

function yuvToRgba(y: number, u: number, v: number): [number, number, number] {
  const c = y - 16;
  const d = u - 128;
  const e = v - 128;
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n)));
  return [
    clamp(1.164 * c + 1.793 * e),
    clamp(1.164 * c - 0.213 * d - 0.533 * e),
    clamp(1.164 * c + 2.112 * d),
  ];
}

function makeSolidRgba(
  width: number,
  height: number,
  yVal: number,
  uVal: number,
  vVal: number,
  patch?: { x0: number; y0: number; x1: number; y1: number; y: number; u: number; v: number }
): Uint8Array {
  const buf = new Uint8Array(width * height * 4);
  const [br, bg, bb] = yuvToRgba(yVal, uVal, vVal);
  for (let i = 0; i < buf.length; i += 4) {
    buf[i] = br;
    buf[i + 1] = bg;
    buf[i + 2] = bb;
    buf[i + 3] = 255;
  }
  if (patch) {
    const [pr, pg, pb] = yuvToRgba(patch.y, patch.u, patch.v);
    for (let y = patch.y0; y < patch.y1; y += 1) {
      for (let x = patch.x0; x < patch.x1; x += 1) {
        const px = (y * width + x) * 4;
        buf[px] = pr;
        buf[px + 1] = pg;
        buf[px + 2] = pb;
        buf[px + 3] = 255;
      }
    }
  }
  return buf;
}

function decodeClipToFrames(
  videoPath: string,
  startSec: number,
  durationSec: number,
  width = 320,
  height = 180
): Buffer[] {
  const res = spawnSync(
    FFMPEG_PATH,
    [
      "-v",
      "error",
      "-ss",
      String(startSec),
      "-t",
      String(durationSec),
      "-i",
      videoPath,
      "-vf",
      `scale=${width}:${height}`,
      "-pix_fmt",
      "nv12",
      "-f",
      "rawvideo",
      "pipe:1",
    ],
    { maxBuffer: 64 * 1024 * 1024 }
  );
  assert.equal(res.status, 0, `ffmpeg failed: ${res.stderr?.toString() || ""}`);
  const frameSize = Math.floor((width * height * 3) / 2);
  const total = Math.floor(res.stdout.length / frameSize);
  const frames: Buffer[] = [];
  for (let i = 0; i < total; i += 1) {
    frames.push(res.stdout.subarray(i * frameSize, (i + 1) * frameSize));
  }
  return frames;
}

test("NV12, I420, I010, and RGBA parity for pink and blue patches", () => {
  const w = 160;
  const h = 90;
  const pinkPatch = { x0: 60, y0: 30, x1: 88, y1: 54, y: 150, u: 138, v: 146 };
  const bluePatch = { x0: 60, y0: 30, x1: 88, y1: 54, y: 145, u: 154, v: 100 };

  const formats: Array<{ name: AssistFrameFormat; make: typeof makeSolidNv12 }> = [
    { name: "NV12", make: makeSolidNv12 },
    { name: "I420", make: makeSolidI420 },
    { name: "I010", make: makeSolidI010 },
  ];

  const counts: number[] = [];
  for (const fmt of formats) {
    const det = new OnimushaColorDetector({ enabled: true });
    det.processRawYuvFrame(fmt.make(w, h, 40, 128, 128), w, h, fmt.name, 0);
    const p = det.processRawYuvFrame(fmt.make(w, h, 40, 128, 128, pinkPatch), w, h, fmt.name, 16);
    assert.ok(p.pinkCount >= 18, `${fmt.name} should count pink patch, got ${p.pinkCount}`);
    counts.push(p.pinkCount);
    det.reset();
    det.processRawYuvFrame(fmt.make(w, h, 40, 128, 128), w, h, fmt.name, 0);
    const b = det.processRawYuvFrame(fmt.make(w, h, 40, 128, 128, bluePatch), w, h, fmt.name, 16);
    assert.ok(b.blueCount >= 22, `${fmt.name} should count blue patch, got ${b.blueCount}`);
  }
  assert.equal(counts[0], counts[1], "NV12 and I420 counts should match exactly");
  assert.equal(counts[0], counts[2], "NV12 and I010 counts should match exactly");

  const rgbaDet = new OnimushaRgbaDetector(normalizeOnimushaAssistConfig({ enabled: true }));
  rgbaDet.processRgbaFrame(makeSolidRgba(w, h, 40, 128, 128), w, h, 0);
  const rp = rgbaDet.processRgbaFrame(makeSolidRgba(w, h, 40, 128, 128, pinkPatch), w, h, 16);
  assert.equal(rp.pinkCount, counts[0], "RGBA renderer detector should match NV12 count");
  rgbaDet.reset();
  rgbaDet.processRgbaFrame(makeSolidRgba(w, h, 40, 128, 128), w, h, 0);
  const rb = rgbaDet.processRgbaFrame(makeSolidRgba(w, h, 40, 128, 128, bluePatch), w, h, 16);
  assert.ok(rb.blueCount >= 22, `RGBA detector should count blue patch, got ${rb.blueCount}`);
});

test("EMA baseline, 2-frame confirmation, burst trigger, cooldown, and sensitivity", () => {
  const w = 160;
  const h = 90;
  const det = new OnimushaColorDetector({ enabled: true, cooldownMs: 500, sensitivity: 1.0 });

  // Warm baseline with calm dark frames
  const calm = makeSolidNv12(w, h, 40, 128, 128);
  for (let i = 0; i < 5; i += 1) {
    assert.equal(det.processRawYuvFrame(calm, w, h, "NV12", i * 16).triggered, null);
  }

  // Single moderate pink frame (below burst) should NOT trigger yet
  const modPink = makeSolidNv12(w, h, 40, 128, 128, {
    x0: 60,
    y0: 30,
    x1: 72,
    y1: 40,
    y: 150,
    u: 138,
    v: 146,
  });
  const r1 = det.processRawYuvFrame(modPink, w, h, "NV12", 100);
  assert.ok(r1.pinkCount >= 18 && r1.pinkCount < 45, `expected moderate pink count, got ${r1.pinkCount}`);
  assert.equal(r1.triggered, null, "1 moderate frame must not trigger");

  // Second consecutive moderate frame triggers pink
  const r2 = det.processRawYuvFrame(modPink, w, h, "NV12", 116);
  assert.equal(r2.triggered, "pink", "2 consecutive moderate frames must trigger pink");

  // Within cooldown -> suppressed
  const r3 = det.processRawYuvFrame(modPink, w, h, "NV12", 300);
  assert.equal(r3.triggered, null, "must respect cooldown");

  // Huge sudden burst triggers on 1 frame after cooldown
  const burstPink = makeSolidNv12(w, h, 40, 128, 128, {
    x0: 45,
    y0: 25,
    x1: 95,
    y1: 60,
    y: 150,
    u: 138,
    v: 146,
  });
  const r4 = det.processRawYuvFrame(burstPink, w, h, "NV12", 700);
  assert.equal(r4.triggered, "pink", "burst frame must trigger immediately after cooldown");

  // Static subtle tint below half threshold raises baseline cleanly
  det.reset();
  const staticLowPink = makeSolidNv12(w, h, 40, 128, 128, {
    x0: 60,
    y0: 30,
    x1: 68,
    y1: 36,
    y: 150,
    u: 138,
    v: 146,
  });
  for (let i = 0; i < 40; i += 1) {
    assert.equal(det.processRawYuvFrame(staticLowPink, w, h, "NV12", i * 16).triggered, null);
  }
  assert.ok(det.getMetrics().pinkBaseline > 0);
});

test("Controller pulse scheduling, RTT/2 compensation, manual test, and clean release", async () => {
  const transitions: number[] = [];
  const ctrl = new OnimushaAssistController({
    onOverlayChange: () => {
      transitions.push(ctrl.getOverlayButtonsMask());
    },
    getRttMs: () => 40,
  });

  ctrl.setConfig({
    ...DEFAULT_ONIMUSHA_ASSIST_CONFIG,
    enabled: true,
    pinkDelayMs: 50,
    pulseMs: 40,
    rttCompensation: true,
  });

  assert.equal(ctrl.triggerExternal({ kind: "pink" }, 1000), true);
  assert.equal(ctrl.getStatus().lastScheduledDelayMs, 30, "50ms - 40/2ms = 30ms");
  assert.equal(ctrl.getOverlayButtonsMask(), 0);

  await new Promise((r) => setTimeout(r, 110));
  assert.ok(transitions.includes(ASSIST_BUTTON_MASKS.l1), "must press L1 during pulse");
  assert.equal(ctrl.getOverlayButtonsMask(), 0, "must release L1 after pulse");

  // Manual test bypasses enabled=false
  ctrl.setConfig({ ...DEFAULT_ONIMUSHA_ASSIST_CONFIG, enabled: false, pulseMs: 30 });
  assert.equal(ctrl.triggerExternal({ forceTest: true, button: "circle" }), true);
  assert.equal(ctrl.getOverlayButtonsMask(), ASSIST_BUTTON_MASKS.circle);
  ctrl.reset();
  assert.equal(ctrl.getOverlayButtonsMask(), 0, "reset must clear overlay immediately");
});

const hasRealFootage =
  fs.existsSync(FFMPEG_PATH) &&
  fs.existsSync(VIDEO_BENKEI) &&
  fs.existsSync(VIDEO_GANRYU) &&
  fs.existsSync(VIDEO_YOSHITSUNE);

test(
  "Real Boss footage regression: pink/blue true positives and normal-combat zero false positives",
  { skip: !hasRealFootage },
  () => {
    const runClip = (
      file: string,
      ss: number,
      dur: number
    ): { pink: number; blue: number; avgUs: number; maxPink: number; maxBlue: number } => {
      const w = 320;
      const h = 180;
      const frames = decodeClipToFrames(file, ss, dur, w, h);
      assert.ok(frames.length > 5, `expected decoded frames for ${file}`);
      const det = new OnimushaColorDetector({ enabled: true, sensitivity: 1.0, cooldownMs: 500 });
      let pink = 0;
      let blue = 0;
      let maxPink = 0;
      let maxBlue = 0;
      for (let i = 0; i < frames.length; i += 1) {
        const res = det.processRawYuvFrame(frames[i], w, h, "NV12", i * 33);
        if (res.triggered === "pink") pink += 1;
        if (res.triggered === "blue") blue += 1;
        if (res.pinkCount > maxPink) maxPink = res.pinkCount;
        if (res.blueCount > maxBlue) maxBlue = res.blueCount;
      }
      return { pink, blue, avgUs: det.getMetrics().avgProcessUs, maxPink, maxBlue };
    };

    const benkeiPink = runClip(VIDEO_BENKEI, 22.4, 1.2);
    const benkeiBlue = runClip(VIDEO_BENKEI, 4.6, 1.0);
    const benkeiNormal = runClip(VIDEO_BENKEI, 5.6, 0.9);
    const yoshiFireWhite = runClip(VIDEO_YOSHITSUNE, 59.0, 0.8);
    const ganryuTentacle = runClip(VIDEO_GANRYU, 13.45, 1.6);

    console.log("benkeiPink:", benkeiPink);
    console.log("benkeiBlue:", benkeiBlue);
    console.log("benkeiNormal:", benkeiNormal);
    console.log("yoshiFireWhite:", yoshiFireWhite);
    console.log("ganryuTentacle:", ganryuTentacle);

    assert.equal(benkeiPink.pink, 1, "benkei pink attack must trigger pink once");
    assert.equal(benkeiPink.blue, 0, "benkei pink attack must not trigger blue");
    assert.equal(benkeiBlue.blue, 1, "benkei blue flash must trigger blue once");
    assert.equal(benkeiBlue.pink, 0, "benkei blue flash must not trigger pink");

    assert.equal(benkeiNormal.pink, 0, "benkei normal slam must not trigger pink");
    assert.equal(benkeiNormal.blue, 0, "benkei normal slam must not trigger blue");
    assert.equal(yoshiFireWhite.pink, 0, "yoshitsune red flame/white flash must not trigger pink");
    assert.equal(yoshiFireWhite.blue, 0, "yoshitsune red flame/white flash must not trigger blue");
    assert.equal(ganryuTentacle.pink, 0, "ganryu tentacles must not trigger pink");
    assert.equal(ganryuTentacle.blue, 0, "ganryu tentacles must not trigger blue");

    const avgMs =
      Math.max(
        benkeiPink.avgUs,
        benkeiBlue.avgUs,
        benkeiNormal.avgUs,
        yoshiFireWhite.avgUs,
        ganryuTentacle.avgUs
      ) / 1000;
    assert.ok(avgMs < 1.0, `expected < 1.0 ms/frame, got ${avgMs.toFixed(3)} ms`);
  }
);
