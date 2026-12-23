"""Extract 15fps 80x45 YUV combat sequences and multimodal attack-impact labels
from Sasaki Ganryu (Mutated) Bilibili videos.

Usage:
  python ml/prepare_dataset.py --videos-dir <dir> --out <dataset.npz> --audit <audit.png>
"""

import argparse
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw

FFMPEG_DEFAULT = r"D:\Program Files\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe"
FPS = 15
SR = 48000
SAMPLES_PER_FRAME = SR // FPS  # 3200
W_HUD, H_HUD = 160, 90
W_OUT, H_OUT = 80, 45

VIDEOS = [
    ("v1_Uy4E", "v1_Uy4E.mp4"),
    ("v2_YhHS", "v2_YhHS.mp4"),
    ("v3_hUeV", "v3_hUeV.mp4"),
    ("v4_z71R", "v4_z71R.mp4"),
    ("v5_LjHp", "v5_LjHp.mp4"),
    ("v6_cqYR", "v6_cqYR.mp4"),
]


def decode_nv12_15fps(ffmpeg_path: str, video_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (yuv160 [T, 90, 160, 3] uint8, yuv80 [T, 45, 80, 3] uint8)."""
    cmd = [
        ffmpeg_path,
        "-v", "error",
        "-i", video_path,
        "-vf", f"fps={FPS},scale={W_HUD}:{H_HUD}",
        "-pix_fmt", "nv12",
        "-f", "rawvideo",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    frame_size = W_HUD * H_HUD * 3 // 2
    n_frames = len(res.stdout) // frame_size
    raw = np.frombuffer(res.stdout, dtype=np.uint8, count=n_frames * frame_size).reshape(
        n_frames, H_HUD * 3 // 2, W_HUD
    )
    y = raw[:, :H_HUD, :]
    uv = raw[:, H_HUD:, :].reshape(n_frames, H_HUD // 2, W_HUD // 2, 2)
    u = np.repeat(np.repeat(uv[:, :, :, 0], 2, axis=1), 2, axis=2)
    v = np.repeat(np.repeat(uv[:, :, :, 1], 2, axis=1), 2, axis=2)
    yuv160 = np.stack([y, u, v], axis=-1)

    # Exact 2x2 downsample to 80x45 matching CanvasRenderingContext2D drawImage
    y80 = y.reshape(n_frames, H_OUT, 2, W_OUT, 2).mean(axis=(2, 4)).astype(np.uint8)
    u80 = uv[:, :, :, 0]
    v80 = uv[:, :, :, 1]
    yuv80 = np.stack([y80, u80, v80], axis=-1)
    return yuv160, yuv80


def decode_audio_features(ffmpeg_path: str, video_path: str, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (rms [T], hf_3_12k [T]) aligned with 15fps frames."""
    cmd = [
        ffmpeg_path,
        "-v", "error",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", str(SR),
        "-f", "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or len(res.stdout) < 4:
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)

    audio = np.frombuffer(res.stdout, dtype=np.float32)
    need = n_frames * SAMPLES_PER_FRAME
    if len(audio) < need:
        audio = np.pad(audio, (0, need - len(audio)))
    else:
        audio = audio[:need]
    frames = audio.reshape(n_frames, SAMPLES_PER_FRAME)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12).astype(np.float32)

    # High-frequency metallic clash band (3 kHz - 12 kHz)
    win = np.hanning(SAMPLES_PER_FRAME).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1))
    freqs = np.fft.rfftfreq(SAMPLES_PER_FRAME, d=1.0 / SR)
    band = (freqs >= 3000.0) & (freqs <= 12000.0)
    hf = np.sqrt(np.mean(spec[:, band] ** 2, axis=1) + 1e-12).astype(np.float32)
    return rms, hf


def smooth_bool_mask(mask: np.ndarray, radius_close: int = 20, radius_open: int = 15) -> np.ndarray:
    """1D morphological closing followed by opening."""
    def dilate(m: np.ndarray, r: int) -> np.ndarray:
        out = np.zeros_like(m)
        for i in range(len(m)):
            if m[max(0, i - r):min(len(m), i + r + 1)].any():
                out[i] = True
        return out

    def erode(m: np.ndarray, r: int) -> np.ndarray:
        out = np.zeros_like(m)
        for i in range(len(m)):
            if m[max(0, i - r):min(len(m), i + r + 1)].all():
                out[i] = True
        return out

    closed = erode(dilate(mask, radius_close), radius_close)
    opened = dilate(erode(closed, radius_open), radius_open)
    return opened


def detect_combat_mask(yuv160: np.ndarray) -> np.ndarray:
    """Detect active Boss combat by requiring BOTH top-center Boss HP bar AND bottom-left player HP/HUD."""
    # Boss HP bar: exact y=4..6, x=54..106 in 160x90
    bar = yuv160[:, 3:7, 50:110, :]
    Y = bar[:, :, :, 0].astype(np.int16)
    U = bar[:, :, :, 1].astype(np.int16)
    V = bar[:, :, :, 2].astype(np.int16)
    is_gold = (Y >= 100) & (U <= 116) & (V >= 134)
    is_red = (Y >= 45) & (U <= 126) & (V >= 144)
    boss_hp_ratio = (is_gold | is_red).mean(axis=(1, 2))

    # Bottom-left player HP bar: exact y=83..86, x=8..48 in 160x90
    pbar = yuv160[:, 83:87, 8:48, :]
    pY = pbar[:, :, :, 0].astype(np.int16)
    pU = pbar[:, :, :, 1].astype(np.int16)
    pV = pbar[:, :, :, 2].astype(np.int16)
    player_hp_ratio = ((pY >= 90) & (pU <= 120) & (pV >= 132)).mean(axis=(1, 2))

    mean_y = yuv160[:, 15:75, 25:135, 0].mean(axis=(1, 2))
    raw_mask = (boss_hp_ratio >= 0.08) & (player_hp_ratio >= 0.08) & (mean_y >= 20.0) & (mean_y <= 185.0)
    raw_mask[:min(len(raw_mask), FPS * 3)] = False
    return smooth_bool_mask(raw_mask, radius_close=15, radius_open=12)


def trailing_median(arr: np.ndarray, win: int = 10) -> np.ndarray:
    out = np.empty_like(arr)
    for i in range(len(arr)):
        s = max(0, i - win)
        out[i] = np.median(arr[s:i]) if i > 0 else arr[0]
    return out


def detect_anchors(
    yuv160: np.ndarray,
    hf_energy: np.ndarray,
    combat_mask: np.ndarray,
) -> list[tuple[int, str, float]]:
    """Return list of (frame_idx, cue_type, score) sorted and deduplicated."""
    n = len(yuv160)
    roi = yuv160[:, 12:76, 26:134, :]
    Y = roi[:, :, :, 0].astype(np.int16)
    U = roi[:, :, :, 1].astype(np.int16)
    V = roi[:, :, :, 2].astype(np.int16)

    # Bright clash spark core & warm gold/white sparks
    bright_cnt = (Y >= 205).sum(axis=(1, 2)).astype(np.float32)
    gold_cnt = ((Y >= 165) & (U <= 115) & (V >= 138)).sum(axis=(1, 2)).astype(np.float32)
    mean_y = Y.mean(axis=(1, 2)).astype(np.float32)

    bright_base = trailing_median(bright_cnt, 10)
    gold_base = trailing_median(gold_cnt, 10)
    hf_base = trailing_median(hf_energy, 14) + 1e-6
    mean_y_base = trailing_median(mean_y, 10)

    bright_surge = bright_cnt - bright_base
    gold_surge = gold_cnt - gold_base
    hf_ratio = hf_energy / hf_base

    # Bottom-left player HP bar drop detector (Cue C) - exact y=83..87
    pbar = yuv160[:, 83:87, 8:48, :]
    pY = pbar[:, :, :, 0].astype(np.int16)
    pU = pbar[:, :, :, 1].astype(np.int16)
    pV = pbar[:, :, :, 2].astype(np.int16)
    p_fill = ((pY >= 90) & (pU <= 118) & (pV >= 132)).mean(axis=(1, 2)).astype(np.float32)

    candidates: list[tuple[int, str, float]] = []

    for i in range(6, n - 5):
        if not combat_mask[i]:
            continue
        # Cue A: sharp spark burst + synced metallic audio transient within +-1 frame
        local_hf_max = float(hf_ratio[max(0, i - 1):min(n, i + 2)].max())
        is_spark = (bright_surge[i] >= 35.0 and bright_cnt[i] >= bright_base[i] * 1.45) or (
            gold_surge[i] >= 45.0 and gold_cnt[i] >= gold_base[i] * 1.7
        )
        # Ensure it's a sharp onset, not trailing tail of previous frame
        is_onset = (
            bright_cnt[i] >= bright_cnt[i - 1] * 1.15
            or gold_cnt[i] >= gold_cnt[i - 1] * 1.25
        )
        if is_spark and is_onset and local_hf_max >= 2.0:
            # Skip full-screen whitewash/flash explosions (Issen end-bursts & phase transitions)
            if mean_y[i] - mean_y_base[i] < 30.0:
                score = float(local_hf_max) + float(bright_surge[i] / 100.0) + float(gold_surge[i] / 120.0)
                candidates.append((i, "A", score))
            continue

        # Cue A only (spark burst + metallic audio transient) audited at ~95% precision;
        # Cue C (HP bar drop) had false triggers on no-hit videos during HUD transitions/cutscenes.
        continue

    # Greedy peak-score deduplication with min_gap = 6 steps (0.40s)
    candidates.sort(key=lambda x: x[2], reverse=True)
    selected: list[tuple[int, str, float]] = []
    for idx, cue, score in candidates:
        if all(abs(idx - prev[0]) >= 6 for prev in selected):
            selected.append((idx, cue, score))
    selected.sort(key=lambda x: x[0])
    return selected


def yuv_to_rgb(yuv: np.ndarray) -> np.ndarray:
    y = yuv[:, :, 0].astype(np.float32) - 16.0
    u = yuv[:, :, 1].astype(np.float32) - 128.0
    v = yuv[:, :, 2].astype(np.float32) - 128.0
    r = np.clip(1.164 * y + 1.793 * v, 0, 255)
    g = np.clip(1.164 * y - 0.213 * u - 0.533 * v, 0, 255)
    b = np.clip(1.164 * y + 2.112 * u, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def save_audit_sheet(
    all_samples: list[tuple[str, int, str, np.ndarray, np.ndarray]],
    out_path: str,
) -> None:
    """Save 24 sampled (T-133ms | T_impact) pairs for visual label audit."""
    if not all_samples:
        return
    # Show up to 24 evenly spaced events
    if len(all_samples) > 24:
        idxs = np.linspace(0, len(all_samples) - 1, 24, dtype=int)
        chosen = [all_samples[i] for i in idxs]
    else:
        chosen = all_samples

    cols = 3
    rows = (len(chosen) + cols - 1) // cols
    tw, th = 160, 90
    pad = 4
    header = 16
    cell_w = tw * 2 + pad
    cell_h = th + header + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for i, (vid, k, cue, pre_yuv, imp_yuv) in enumerate(chosen):
        r = i // cols
        c = i % cols
        x0 = pad + c * cell_w
        y0 = pad + r * cell_h
        pre_img = Image.fromarray(yuv_to_rgb(pre_yuv))
        imp_img = Image.fromarray(yuv_to_rgb(imp_yuv))
        canvas.paste(pre_img, (x0, y0 + header))
        canvas.paste(imp_img, (x0 + tw, y0 + header))
        label = f"{vid} {k/FPS:.1f}s [{cue}] pre(-133ms) | impact"
        draw.text((x0 + 2, y0 + 2), label, fill=(255, 230, 80))

    canvas.save(out_path)
    print(f"Saved label audit sheet: {out_path} ({len(chosen)} events)")


def compute_exchange_mask(
    yuv160: np.ndarray,
    hf_energy: np.ndarray,
    combat_mask: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of frames with moderate combat exchange activity (potential unlabeled attacks/parries)."""
    roi = yuv160[:, 12:76, 26:134, :]
    Y = roi[:, :, :, 0].astype(np.int16)
    U = roi[:, :, :, 1].astype(np.int16)
    V = roi[:, :, :, 2].astype(np.int16)

    bright_cnt = (Y >= 205).sum(axis=(1, 2)).astype(np.float32)
    gold_cnt = ((Y >= 165) & (U <= 115) & (V >= 138)).sum(axis=(1, 2)).astype(np.float32)

    bright_base = trailing_median(bright_cnt, 10)
    gold_base = trailing_median(gold_cnt, 10)
    hf_base = trailing_median(hf_energy, 14) + 1e-6

    bright_surge = bright_cnt - bright_base
    gold_surge = gold_cnt - gold_base
    hf_ratio = hf_energy / hf_base

    raw_exchange = combat_mask & (
        (bright_surge >= 12.0) | (gold_surge >= 15.0) | (hf_ratio >= 1.55)
    )
    # Dilate by +-3 frames so unlabeled attack windups and follow-throughs are never forced to 0
    out = np.zeros_like(raw_exchange)
    for i in range(len(raw_exchange)):
        if raw_exchange[max(0, i - 3):min(len(raw_exchange), i + 4)].any():
            out[i] = True
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--ffmpeg", default=FFMPEG_DEFAULT)
    args = parser.parse_args()

    save_dict: dict[str, np.ndarray] = {}
    audit_pool: list[tuple[str, int, str, np.ndarray, np.ndarray]] = []
    total_combat_s = 0.0
    total_anchors = 0
    total_pos = 0
    total_neg = 0
    total_ign = 0

    for vid_name, fname in VIDEOS:
        path = os.path.join(args.videos_dir, fname)
        if not os.path.exists(path):
            print(f"[SKIP] {vid_name}: missing {path}")
            continue
        yuv160, yuv80 = decode_nv12_15fps(args.ffmpeg, path)
        _, hf_energy = decode_audio_features(args.ffmpeg, path, len(yuv160))
        combat = detect_combat_mask(yuv160)
        anchors = detect_anchors(yuv160, hf_energy, combat)
        exchange_mask = compute_exchange_mask(yuv160, hf_energy, combat)

        labels = np.full(len(yuv80), -1, dtype=np.int8)
        labels[combat] = 0
        # Mask ambiguous mid-exchange frames to -1 (ignore) so unlabeled real attacks/soft parries aren't forced to 0
        labels[exchange_mask] = -1
        for k, cue, _score in anchors:
            # Ignore [k-4] and [k..k+3] so sparks/hitstop are never trained as negatives or cheating positives
            for j in range(max(0, k - 4), min(len(labels), k + 4)):
                labels[j] = -1
            # Positive trigger window: [T_impact - 200ms, T_impact - 66ms]
            for j in range(max(0, k - 3), max(0, k)):
                if combat[j]:
                    labels[j] = 1

        # Also ensure first 3 frames after combat start are ignored (need t-3 history)
        for j in range(3, len(labels)):
            if not (combat[j - 3] and combat[j - 2] and combat[j - 1]):
                if labels[j] == 0:
                    labels[j] = -1

        cue_a = sum(1 for _, c, _ in anchors if c == "A")
        cue_c = sum(1 for _, c, _ in anchors if c == "C")
        n_pos = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        n_ign = int((combat & (labels == -1)).sum())
        combat_s = float(combat.sum()) / FPS
        total_combat_s += combat_s
        total_anchors += len(anchors)
        total_pos += n_pos
        total_neg += n_neg
        total_ign += n_ign

        print(
            f"{vid_name}: frames={len(yuv80)} combat={combat_s:.1f}s "
            f"anchors={len(anchors)} (A={cue_a}, C={cue_c}) pos={n_pos} neg={n_neg} ign={n_ign}"
        )

        save_dict[f"{vid_name}_frames"] = yuv80
        save_dict[f"{vid_name}_labels"] = labels
        save_dict[f"{vid_name}_combat"] = combat
        save_dict[f"{vid_name}_anchors"] = np.array([k for k, _, _ in anchors], dtype=np.int32)

        if anchors:
            pick = np.linspace(0, len(anchors) - 1, min(6, len(anchors)), dtype=int)
            for pi in pick:
                k, cue, _ = anchors[pi]
                if k >= 2:
                    audit_pool.append((vid_name, k, cue, yuv160[k - 2], yuv160[k]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **save_dict)
    save_audit_sheet(audit_pool, args.audit)
    print(
        f"DONE: total combat={total_combat_s:.1f}s ({total_combat_s/60:.1f}min) "
        f"anchors={total_anchors} pos={total_pos} neg={total_neg} ign={total_ign} -> {args.out}"
    )


if __name__ == "__main__":
    main()
