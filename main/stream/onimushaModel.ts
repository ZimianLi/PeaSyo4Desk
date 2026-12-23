export interface ModelLayerSpec {
  name: string;
  kind: "conv3x3" | "dwconv3x3" | "pwconv1x1" | "linear_relu" | "linear_sigmoid";
  inCh: number;
  outCh: number;
  stride: number;
  wOffset: number;
  wLen: number;
  bOffset: number;
  bLen: number;
}

export interface GanryuModelManifest {
  name: string;
  version: string;
  inputWidth: number;
  inputHeight: number;
  inputChannels: number;
  temporalStepMs: number;
  totalFloats: number;
  weightsFile: string;
  parityRefFile?: string;
  parityExpectedProb?: number;
  recommendedThreshold?: number;
  recommendedConfirmFrames?: number;
  validationVideo?: string;
  validationAuroc?: number;
  validationRecall?: number;
  validationPrecision?: number;
  validationFpPerMin?: number;
  validationF1?: number;
  params?: number;
  layers: ModelLayerSpec[];
}

export type YuvFrameFormat = "NV12" | "I420" | "I010" | "P010";

const MODEL_W = 80;
const MODEL_H = 45;
const PLANE_SIZE = MODEL_W * MODEL_H; // 3600
const HISTORY_LEN = 4;
const INV_128 = 1.0 / 128.0;

function makeRadialMap(h: number, w: number): Float32Array {
  const map = new Float32Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const ny = h > 1 ? y / (h - 1) : 0;
    const dy = (ny - 0.68) / 0.35;
    for (let x = 0; x < w; x += 1) {
      const nx = w > 1 ? x / (w - 1) : 0;
      const dx = (nx - 0.5) / 0.35;
      map[y * w + x] = Math.exp(-(dx * dx + dy * dy));
    }
  }
  return map;
}

function conv3x3Stride2Relu(
  input: Float32Array,
  inCh: number,
  inH: number,
  inW: number,
  weight: Float32Array,
  bias: Float32Array,
  outCh: number,
  output: Float32Array
): void {
  const outH = (inH + 1) >> 1;
  const outW = (inW + 1) >> 1;
  const inHW = inH * inW;
  const outHW = outH * outW;

  for (let oc = 0; oc < outCh; oc += 1) {
    const b = bias[oc];
    const wBaseOc = oc * inCh * 9;
    const oBase = oc * outHW;
    // Initialize output with bias
    output.fill(b, oBase, oBase + outHW);

    for (let ic = 0; ic < inCh; ic += 1) {
      const iBase = ic * inHW;
      const wBase = wBaseOc + ic * 9;
      const w00 = weight[wBase];
      const w01 = weight[wBase + 1];
      const w02 = weight[wBase + 2];
      const w10 = weight[wBase + 3];
      const w11 = weight[wBase + 4];
      const w12 = weight[wBase + 5];
      const w20 = weight[wBase + 6];
      const w21 = weight[wBase + 7];
      const w22 = weight[wBase + 8];

      for (let oy = 0; oy < outH; oy += 1) {
        const iy0 = oy * 2 - 1;
        const rowOff = oBase + oy * outW;
        const isInteriorY = iy0 >= 0 && iy0 + 2 < inH;
        if (isInteriorY) {
          const r0 = iBase + iy0 * inW;
          const r1 = r0 + inW;
          const r2 = r1 + inW;
          // Border ox = 0
          let ix0 = -1;
          output[rowOff] +=
            input[r0] * w01 +
            input[r0 + 1] * w02 +
            input[r1] * w11 +
            input[r1 + 1] * w12 +
            input[r2] * w21 +
            input[r2 + 1] * w22;
          // Interior ox = 1..outW-2 (branch-free unrolled 9-tap!)
          for (let ox = 1; ox < outW - 1; ox += 1) {
            ix0 = ox * 2 - 1;
            output[rowOff + ox] +=
              input[r0 + ix0] * w00 +
              input[r0 + ix0 + 1] * w01 +
              input[r0 + ix0 + 2] * w02 +
              input[r1 + ix0] * w10 +
              input[r1 + ix0 + 1] * w11 +
              input[r1 + ix0 + 2] * w12 +
              input[r2 + ix0] * w20 +
              input[r2 + ix0 + 1] * w21 +
              input[r2 + ix0 + 2] * w22;
          }
          // Border ox = outW - 1
          const lastOx = outW - 1;
          const lix0 = lastOx * 2 - 1;
          let sum =
            input[r0 + lix0] * w00 +
            input[r0 + lix0 + 1] * w01 +
            input[r1 + lix0] * w10 +
            input[r1 + lix0 + 1] * w11 +
            input[r2 + lix0] * w20 +
            input[r2 + lix0 + 1] * w21;
          if (lix0 + 2 < inW) {
            sum +=
              input[r0 + lix0 + 2] * w02 +
              input[r1 + lix0 + 2] * w12 +
              input[r2 + lix0 + 2] * w22;
          }
          output[rowOff + lastOx] += sum;
        } else {
          for (let ox = 0; ox < outW; ox += 1) {
            const ix0 = ox * 2 - 1;
            let sum = 0;
            for (let ky = 0; ky < 3; ky += 1) {
              const iy = iy0 + ky;
              if (iy < 0 || iy >= inH) continue;
              const iRow = iBase + iy * inW;
              const wRow = wBase + ky * 3;
              for (let kx = 0; kx < 3; kx += 1) {
                const ix = ix0 + kx;
                if (ix < 0 || ix >= inW) continue;
                sum += input[iRow + ix] * weight[wRow + kx];
              }
            }
            output[rowOff + ox] += sum;
          }
        }
      }
    }

    // Apply ReLU once per output channel
    const end = oBase + outHW;
    for (let i = oBase; i < end; i += 1) {
      if (output[i] < 0) output[i] = 0;
    }
  }
}

function dwConv3x3Relu(
  input: Float32Array,
  ch: number,
  inH: number,
  inW: number,
  stride: number,
  weight: Float32Array,
  bias: Float32Array,
  output: Float32Array
): void {
  const outH = stride === 2 ? (inH + 1) >> 1 : inH;
  const outW = stride === 2 ? (inW + 1) >> 1 : inW;
  const inHW = inH * inW;
  const outHW = outH * outW;

  for (let c = 0; c < ch; c += 1) {
    const b = bias[c];
    const iBase = c * inHW;
    const oBase = c * outHW;
    const wBase = c * 9;
    const w00 = weight[wBase];
    const w01 = weight[wBase + 1];
    const w02 = weight[wBase + 2];
    const w10 = weight[wBase + 3];
    const w11 = weight[wBase + 4];
    const w12 = weight[wBase + 5];
    const w20 = weight[wBase + 6];
    const w21 = weight[wBase + 7];
    const w22 = weight[wBase + 8];

    for (let oy = 0; oy < outH; oy += 1) {
      const iy = oy * stride;
      const ym1 = iy - 1;
      const yp1 = iy + 1;
      const hasTop = ym1 >= 0;
      const hasBot = yp1 < inH;
      const rowTop = iBase + ym1 * inW;
      const rowMid = iBase + iy * inW;
      const rowBot = iBase + yp1 * inW;
      const oRow = oBase + oy * outW;

      for (let ox = 0; ox < outW; ox += 1) {
        const ix = ox * stride;
        const xm1 = ix - 1;
        const xp1 = ix + 1;
        const hasLeft = xm1 >= 0;
        const hasRight = xp1 < inW;
        let sum = b + input[rowMid + ix] * w11;
        if (hasLeft) sum += input[rowMid + xm1] * w10;
        if (hasRight) sum += input[rowMid + xp1] * w12;
        if (hasTop) {
          sum += input[rowTop + ix] * w01;
          if (hasLeft) sum += input[rowTop + xm1] * w00;
          if (hasRight) sum += input[rowTop + xp1] * w02;
        }
        if (hasBot) {
          sum += input[rowBot + ix] * w21;
          if (hasLeft) sum += input[rowBot + xm1] * w20;
          if (hasRight) sum += input[rowBot + xp1] * w22;
        }
        output[oRow + ox] = sum > 0 ? sum : 0;
      }
    }
  }
}

function pwConv1x1Relu(
  input: Float32Array,
  inCh: number,
  h: number,
  w: number,
  weight: Float32Array,
  bias: Float32Array,
  outCh: number,
  output: Float32Array
): void {
  const hw = h * w;
  for (let oc = 0; oc < outCh; oc += 1) {
    const b = bias[oc];
    const wBase = oc * inCh;
    const oBase = oc * hw;
    output.fill(b, oBase, oBase + hw);
    let ic = 0;
    for (; ic + 3 < inCh; ic += 4) {
      const w0 = weight[wBase + ic];
      const w1 = weight[wBase + ic + 1];
      const w2 = weight[wBase + ic + 2];
      const w3 = weight[wBase + ic + 3];
      const i0 = ic * hw;
      const i1 = i0 + hw;
      const i2 = i1 + hw;
      const i3 = i2 + hw;
      for (let p = 0; p < hw; p += 1) {
        output[oBase + p] +=
          input[i0 + p] * w0 +
          input[i1 + p] * w1 +
          input[i2 + p] * w2 +
          input[i3 + p] * w3;
      }
    }
    for (; ic < inCh; ic += 1) {
      const wi = weight[wBase + ic];
      const i0 = ic * hw;
      for (let p = 0; p < hw; p += 1) {
        output[oBase + p] += input[i0 + p] * wi;
      }
    }
    const end = oBase + hw;
    for (let i = oBase; i < end; i += 1) {
      if (output[i] < 0) output[i] = 0;
    }
  }
}

export class GanryuKakeiModel {
  public readonly manifest: GanryuModelManifest;
  private readonly weights: Float32Array;
  private readonly layerW: Float32Array[];
  private readonly layerB: Float32Array[];
  private readonly radialMap: Float32Array;

  // Pre-allocated intermediate buffers (zero per-frame GC)
  private readonly inputBuf = new Float32Array(10 * MODEL_H * MODEL_W);
  private readonly bufStem = new Float32Array(12 * 23 * 40);
  private readonly bufB1Dw = new Float32Array(12 * 12 * 20);
  private readonly bufB1Pw = new Float32Array(24 * 12 * 20);
  private readonly bufB2Dw = new Float32Array(24 * 12 * 20);
  private readonly bufB2Pw = new Float32Array(40 * 12 * 20);
  private readonly bufB3Dw = new Float32Array(40 * 6 * 10);
  private readonly bufB3Pw = new Float32Array(56 * 6 * 10);
  private readonly bufB4Dw = new Float32Array(56 * 3 * 5);
  private readonly bufB4Pw = new Float32Array(64 * 3 * 5);
  private readonly bufPool = new Float32Array(192);
  private readonly bufFc1 = new Float32Array(48);

  // Temporal ring buffer storing 4 frames spaced ~66.67ms apart
  private readonly yHistory: Float32Array[] = [
    new Float32Array(PLANE_SIZE),
    new Float32Array(PLANE_SIZE),
    new Float32Array(PLANE_SIZE),
    new Float32Array(PLANE_SIZE),
  ];
  private readonly uCurrent = new Float32Array(PLANE_SIZE);
  private readonly vCurrent = new Float32Array(PLANE_SIZE);
  private historyCount = 0;
  private lastSampleAtMs = -1e9;
  private prevBrightPink = 0;
  private prevBrightBlue = 0;
  private readonly targetStepMs: number;

  // Stride lookup cache for fast YUV downsampling
  private cachedW = 0;
  private cachedH = 0;
  private xMap = new Int32Array(MODEL_W);
  private yMap = new Int32Array(MODEL_H);

  constructor(manifest: GanryuModelManifest, weightsBuffer: ArrayBufferLike, byteOffset = 0) {
    this.manifest = manifest;
    this.weights = new Float32Array(weightsBuffer, byteOffset, manifest.totalFloats);
    this.layerW = manifest.layers.map((l) =>
      this.weights.subarray(l.wOffset, l.wOffset + l.wLen)
    );
    this.layerB = manifest.layers.map((l) =>
      this.weights.subarray(l.bOffset, l.bOffset + l.bLen)
    );
    this.radialMap = makeRadialMap(MODEL_H, MODEL_W);
    this.targetStepMs = manifest.temporalStepMs || 1000.0 / 15.0;
    // Fill radial channel once (never changes)
    this.inputBuf.set(this.radialMap, 9 * PLANE_SIZE);
  }

  resetHistory(): void {
    this.historyCount = 0;
    this.lastSampleAtMs = -1e9;
    this.prevBrightPink = 0;
    this.prevBrightBlue = 0;
  }

  private computeColorGates(): { brightPink: number; brightBlue: number } {
    const yCur = this.yHistory[3];
    let currPink = 0;
    let currBlue = 0;
    for (let y = 6; y < 33; y += 1) {
      const row = y * MODEL_W;
      const inBlueY = y < 28;
      for (let x = 14; x < 66; x += 1) {
        const idx = row + x;
        const Y = yCur[idx];
        if (Y < 145) continue;
        const U = this.uCurrent[idx];
        const V = this.vCurrent[idx];
        if (U >= 133 && V >= 140 && U - 128 + (V - 128) >= 22 && V >= U - 2) {
          currPink += 1;
        } else if (inBlueY && Y >= 150 && U >= 152 && V <= 114 && U - 128 + (128 - V) >= 38) {
          currBlue += 1;
        }
      }
    }
    const peakPink = currPink > this.prevBrightPink ? currPink : this.prevBrightPink;
    const peakBlue = currBlue > this.prevBrightBlue ? currBlue : this.prevBrightBlue;
    this.prevBrightPink = currPink;
    this.prevBrightBlue = currBlue;
    return { brightPink: peakPink, brightBlue: peakBlue };
  }

  private ensureMaps(width: number, height: number): void {
    if (this.cachedW === width && this.cachedH === height) return;
    this.cachedW = width;
    this.cachedH = height;
    for (let x = 0; x < MODEL_W; x += 1) {
      this.xMap[x] = Math.min(width - 1, Math.floor(((x + 0.5) * width) / MODEL_W));
    }
    for (let y = 0; y < MODEL_H; y += 1) {
      this.yMap[y] = Math.min(height - 1, Math.floor(((y + 0.5) * height) / MODEL_H));
    }
  }

  /** Run raw forward pass on an already-assembled [10, 45, 80] tensor (used for parity testing). */
  inferTensor(input: Float32Array): number {
    conv3x3Stride2Relu(input, 10, 45, 80, this.layerW[0], this.layerB[0], 12, this.bufStem);
    dwConv3x3Relu(this.bufStem, 12, 23, 40, 2, this.layerW[1], this.layerB[1], this.bufB1Dw);
    pwConv1x1Relu(this.bufB1Dw, 12, 12, 20, this.layerW[2], this.layerB[2], 24, this.bufB1Pw);
    dwConv3x3Relu(this.bufB1Pw, 24, 12, 20, 1, this.layerW[3], this.layerB[3], this.bufB2Dw);
    pwConv1x1Relu(this.bufB2Dw, 24, 12, 20, this.layerW[4], this.layerB[4], 40, this.bufB2Pw);
    dwConv3x3Relu(this.bufB2Pw, 40, 12, 20, 2, this.layerW[5], this.layerB[5], this.bufB3Dw);
    pwConv1x1Relu(this.bufB3Dw, 40, 6, 10, this.layerW[6], this.layerB[6], 56, this.bufB3Pw);
    dwConv3x3Relu(this.bufB3Pw, 56, 6, 10, 2, this.layerW[7], this.layerB[7], this.bufB4Dw);
    pwConv1x1Relu(this.bufB4Dw, 56, 3, 5, this.layerW[8], this.layerB[8], 64, this.bufB4Pw);

    // 3-part spatial pool over 3x5=15: top_avg[0:2] (64) + bot_avg[1:3] (64) + glb_max (64) = 192
    const hw = 15;
    for (let c = 0; c < 64; c += 1) {
      const base = c * hw;
      let topSum = 0;
      let botSum = 0;
      let mx = -1e30;
      // Row 0 (indices 0..4)
      for (let p = 0; p < 5; p += 1) {
        const val = this.bufB4Pw[base + p];
        topSum += val;
        if (val > mx) mx = val;
      }
      // Row 1 (indices 5..9) - overlaps both top & bot
      for (let p = 5; p < 10; p += 1) {
        const val = this.bufB4Pw[base + p];
        topSum += val;
        botSum += val;
        if (val > mx) mx = val;
      }
      // Row 2 (indices 10..14)
      for (let p = 10; p < 15; p += 1) {
        const val = this.bufB4Pw[base + p];
        botSum += val;
        if (val > mx) mx = val;
      }
      this.bufPool[c] = topSum * 0.1;
      this.bufPool[64 + c] = botSum * 0.1;
      this.bufPool[128 + c] = mx;
    }

    // FC1 (192 -> 48) + ReLU
    const w1 = this.layerW[9];
    const b1 = this.layerB[9];
    for (let o = 0; o < 48; o += 1) {
      let sum = b1[o];
      const wOff = o * 192;
      for (let i = 0; i < 192; i += 1) {
        sum += this.bufPool[i] * w1[wOff + i];
      }
      this.bufFc1[o] = sum > 0 ? sum : 0;
    }

    // FC2 (48 -> 1) + Sigmoid
    const w2 = this.layerW[10];
    let logit = this.layerB[10][0];
    for (let i = 0; i < 48; i += 1) {
      logit += this.bufFc1[i] * w2[i];
    }
    return 1.0 / (1.0 + Math.exp(-logit));
  }

  private pushHistoryAndInfer(): number | null {
    if (this.historyCount < HISTORY_LEN) {
      return null;
    }
    // yHistory[0] = oldest (t-3), yHistory[3] = newest (t)
    const y0 = this.yHistory[3];
    const y1 = this.yHistory[2];
    const y2 = this.yHistory[1];
    const y3 = this.yHistory[0];
    const u0 = this.uCurrent;
    const v0 = this.vCurrent;
    const inp = this.inputBuf;

    for (let i = 0; i < PLANE_SIZE; i += 1) {
      const a0 = y0[i];
      const a1 = y1[i];
      const a2 = y2[i];
      const a3 = y3[i];
      inp[i] = (a0 - 128.0) * INV_128;
      inp[PLANE_SIZE + i] = (u0[i] - 128.0) * INV_128;
      inp[PLANE_SIZE * 2 + i] = (v0[i] - 128.0) * INV_128;
      inp[PLANE_SIZE * 3 + i] = (a1 - 128.0) * INV_128;
      inp[PLANE_SIZE * 4 + i] = (a2 - 128.0) * INV_128;
      inp[PLANE_SIZE * 5 + i] = (a3 - 128.0) * INV_128;
      inp[PLANE_SIZE * 6 + i] = (a0 - a1) * INV_128;
      inp[PLANE_SIZE * 7 + i] = (a1 - a2) * INV_128;
      inp[PLANE_SIZE * 8 + i] = (a2 - a3) * INV_128;
    }
    return this.inferTensor(inp);
  }

  private rotateHistory(): Float32Array {
    const reused = this.yHistory[0];
    this.yHistory[0] = this.yHistory[1];
    this.yHistory[1] = this.yHistory[2];
    this.yHistory[2] = this.yHistory[3];
    this.yHistory[3] = reused;
    if (this.historyCount < HISTORY_LEN) {
      this.historyCount += 1;
    }
    return reused;
  }

  /**
   * Sample a raw YUV frame into the time-spaced ring buffer.
   * Returns probability [0..1] only when a new ~66.67ms step is evaluated (or null if skipped / warming up).
   */
  ingestYuvFrame(
    frame: Uint8Array,
    width: number,
    height: number,
    format: YuvFrameFormat,
    nowMs: number
  ): { prob: number; inferUs: number; brightPink: number; brightBlue: number } | null {
    // Wait until ~targetStepMs - 4ms has elapsed (cleanly aligns 60fps/30fps streams to 15fps training cadence)
    if (this.historyCount > 0 && nowMs - this.lastSampleAtMs < this.targetStepMs - 4) {
      return null;
    }

    const startUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;

    this.ensureMaps(width, height);
    const dstY = this.rotateHistory();
    const is10Bit = format === "I010" || format === "P010";
    const planePixels = width * height;
    const chromaWidth = width >> 1;

    if (!is10Bit) {
      const isNv12 = format === "NV12";
      const uPlane = planePixels;
      const vPlane = planePixels + chromaWidth * (height >> 1);
      for (let oy = 0; oy < MODEL_H; oy += 1) {
        const sy = this.yMap[oy];
        const yRow = sy * width;
        const uvRow = sy >> 1;
        const outRow = oy * MODEL_W;
        for (let ox = 0; ox < MODEL_W; ox += 1) {
          const sx = this.xMap[ox];
          dstY[outRow + ox] = frame[yRow + sx];
          if (isNv12) {
            const uvIdx = uPlane + uvRow * width + (sx & ~1);
            this.uCurrent[outRow + ox] = frame[uvIdx];
            this.vCurrent[outRow + ox] = frame[uvIdx + 1];
          } else {
            const ci = uvRow * chromaWidth + (sx >> 1);
            this.uCurrent[outRow + ox] = frame[uPlane + ci];
            this.vCurrent[outRow + ox] = frame[vPlane + ci];
          }
        }
      }
    } else {
      const isP010 = format === "P010";
      const shiftBits = isP010 ? 8 : 2;
      const uPlaneByte = planePixels * 2;
      const vPlaneByte = uPlaneByte + chromaWidth * (height >> 1) * 2;
      for (let oy = 0; oy < MODEL_H; oy += 1) {
        const sy = this.yMap[oy];
        const yRow = sy * width * 2;
        const uvRow = sy >> 1;
        const outRow = oy * MODEL_W;
        for (let ox = 0; ox < MODEL_W; ox += 1) {
          const sx = this.xMap[ox];
          const yb = yRow + sx * 2;
          dstY[outRow + ox] = (frame[yb] | (frame[yb + 1] << 8)) >> shiftBits;
          if (isP010) {
            const uvb = uPlaneByte + (uvRow * width + (sx & ~1)) * 2;
            this.uCurrent[outRow + ox] = (frame[uvb] | (frame[uvb + 1] << 8)) >> shiftBits;
            this.vCurrent[outRow + ox] = (frame[uvb + 2] | (frame[uvb + 3] << 8)) >> shiftBits;
          } else {
            const cb = (uvRow * chromaWidth + (sx >> 1)) * 2;
            this.uCurrent[outRow + ox] =
              (frame[uPlaneByte + cb] | (frame[uPlaneByte + cb + 1] << 8)) >> shiftBits;
            this.vCurrent[outRow + ox] =
              (frame[vPlaneByte + cb] | (frame[vPlaneByte + cb + 1] << 8)) >> shiftBits;
          }
        }
      }
    }

    this.lastSampleAtMs = nowMs;
    const gates = this.computeColorGates();
    const prob = this.pushHistoryAndInfer();
    if (prob === null) {
      return null;
    }
    const endUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;
    return {
      prob,
      inferUs: Math.max(0, endUs - startUs),
      brightPink: gates.brightPink,
      brightBlue: gates.brightBlue,
    };
  }

  /**
   * Sample an 80x45 RGBA ImageData buffer directly (used by WebCodecs renderer).
   */
  ingestRgbaFrame(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    nowMs: number
  ): { prob: number; inferUs: number; brightPink: number; brightBlue: number } | null {
    if (this.historyCount > 0 && nowMs - this.lastSampleAtMs < this.targetStepMs - 4) {
      return null;
    }
    const startUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;

    this.ensureMaps(width, height);
    const dstY = this.rotateHistory();
    for (let oy = 0; oy < MODEL_H; oy += 1) {
      const sy = this.yMap[oy];
      const rowOff = sy * width;
      const outRow = oy * MODEL_W;
      for (let ox = 0; ox < MODEL_W; ox += 1) {
        const sx = this.xMap[ox];
        const px = (rowOff + sx) * 4;
        const R = rgba[px];
        const G = rgba[px + 1];
        const B = rgba[px + 2];
        dstY[outRow + ox] = 16 + 0.183 * R + 0.614 * G + 0.062 * B;
        this.uCurrent[outRow + ox] = 128 - 0.101 * R - 0.339 * G + 0.439 * B;
        this.vCurrent[outRow + ox] = 128 + 0.439 * R - 0.399 * G - 0.04 * B;
      }
    }

    this.lastSampleAtMs = nowMs;
    const gates = this.computeColorGates();
    const prob = this.pushHistoryAndInfer();
    if (prob === null) {
      return null;
    }
    const endUs =
      typeof performance !== "undefined" && typeof performance.now === "function"
        ? performance.now() * 1000
        : Date.now() * 1000;
    return {
      prob,
      inferUs: Math.max(0, endUs - startUs),
      brightPink: gates.brightPink,
      brightBlue: gates.brightBlue,
    };
  }
}
