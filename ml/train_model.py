"""Train lightweight spatio-temporal CNN (GanryuKakeiNet) on RTX 4060 Ti,
evaluate event-level recall/precision/FP-per-min on held-out vanilla video v4_z71R,
fold BatchNorm, and export compact model.json + model.bin for zero-dependency TS inference.

Usage:
  python ml/train_model.py --dataset <dataset.npz> --export-dir <dir> --onnx <out.onnx>
"""

import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

TRAIN_VIDEOS = ["v1_Uy4E", "v2_YhHS", "v3_hUeV", "v5_LjHp", "v6_cqYR"]
VAL_VIDEO = "v4_z71R"
W, H = 80, 45
FPS = 15.0


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_radial_map(h: int = H, w: int = W) -> np.ndarray:
    """Symmetric radial proximity map centered on protagonist anchor (x=0.50, y=0.68)."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    d2 = ((xs - 0.50) / 0.35) ** 2 + ((ys - 0.68) / 0.35) ** 2
    return np.exp(-d2).astype(np.float32)


RADIAL_MAP = make_radial_map()


def build_sample_tensor(frames_yuv: np.ndarray, idx: int) -> np.ndarray:
    """Build [10, 45, 80] float32 input from frames [idx-3..idx]."""
    f0 = frames_yuv[idx].astype(np.float32)
    y0 = f0[:, :, 0]
    u0 = f0[:, :, 1]
    v0 = f0[:, :, 2]
    y1 = frames_yuv[idx - 1, :, :, 0].astype(np.float32)
    y2 = frames_yuv[idx - 2, :, :, 0].astype(np.float32)
    y3 = frames_yuv[idx - 3, :, :, 0].astype(np.float32)

    out = np.empty((10, H, W), dtype=np.float32)
    out[0] = (y0 - 128.0) / 128.0
    out[1] = (u0 - 128.0) / 128.0
    out[2] = (v0 - 128.0) / 128.0
    out[3] = (y1 - 128.0) / 128.0
    out[4] = (y2 - 128.0) / 128.0
    out[5] = (y3 - 128.0) / 128.0
    out[6] = (y0 - y1) / 128.0
    out[7] = (y1 - y2) / 128.0
    out[8] = (y2 - y3) / 128.0
    out[9] = RADIAL_MAP
    return out


class GanryuDataset(Dataset):
    def __init__(
        self,
        data: dict[str, np.ndarray],
        video_names: list[str],
        augment: bool = False,
    ) -> None:
        self.frames_by_vid: dict[str, np.ndarray] = {}
        self.items: list[tuple[str, int, float]] = []
        self.augment = augment

        for vid in video_names:
            fk = f"{vid}_frames"
            lk = f"{vid}_labels"
            if fk not in data or lk not in data:
                continue
            frames = data[fk]
            labels = data[lk]
            self.frames_by_vid[vid] = frames
            for i in range(3, len(labels)):
                lbl = int(labels[i])
                if lbl == 0 or lbl == 1:
                    self.items.append((vid, i, float(lbl)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        vid, idx, lbl = self.items[index]
        x = build_sample_tensor(self.frames_by_vid[vid], idx)

        if self.augment:
            # Exact horizontal flip (radial map is centered at x=0.50!)
            if random.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])
            # Brightness & contrast jitter on Y channels (0,3,4,5) and scale motion (6,7,8)
            contrast = random.uniform(0.85, 1.15)
            bright = random.uniform(-0.12, 0.12)
            x[0] = np.clip(x[0] * contrast + bright, -1.0, 1.0)
            x[3:6] = np.clip(x[3:6] * contrast + bright, -1.0, 1.0)
            x[6:9] = np.clip(x[6:9] * contrast, -2.0, 2.0)
            # Chroma jitter (U, V) so model ignores exact color tint / white balance
            u_scale = random.uniform(0.82, 1.18)
            v_scale = random.uniform(0.82, 1.18)
            u_shift = random.uniform(-0.06, 0.06)
            v_shift = random.uniform(-0.06, 0.06)
            x[1] = np.clip(x[1] * u_scale + u_shift, -1.0, 1.0)
            x[2] = np.clip(x[2] * v_scale + v_shift, -1.0, 1.0)
            # Random cutout on protagonist lower-center region (suppress outfit overfitting!)
            if random.random() < 0.40:
                ry = random.randint(24, 34)
                rx = random.randint(24, 44)
                rh = random.randint(8, 13)
                rw = random.randint(10, 18)
                x[:9, ry:min(H, ry + rh), rx:min(W, rx + rw)] = 0.0
            # Light Gaussian noise
            if random.random() < 0.35:
                noise = np.random.normal(0.0, 0.02, size=(9, H, W)).astype(np.float32)
                x[:9] += noise

        return torch.from_numpy(x), torch.tensor(lbl, dtype=torch.float32)


class DWSepBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=True)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.dw(x)))
        x = F.relu(self.bn2(self.pw(x)))
        return x


class GanryuKakeiNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(10, 12, kernel_size=3, stride=2, padding=1, bias=True)
        self.stem_bn = nn.BatchNorm2d(12)
        self.b1 = DWSepBlock(12, 24, stride=2)
        self.b2 = DWSepBlock(24, 40, stride=1)
        self.b3 = DWSepBlock(40, 56, stride=2)
        self.b4 = DWSepBlock(56, 64, stride=2)
        # 3-part spatial pool: top_avg[0:2] (64) + bot_avg[1:3] (64) + global_max (64) = 192
        self.fc1 = nn.Linear(192, 48)
        self.drop = nn.Dropout(0.35)
        self.fc2 = nn.Linear(48, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_bn(self.stem(x)))
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        top_avg = x[:, :, 0:2, :].mean(dim=(2, 3))
        bot_avg = x[:, :, 1:3, :].mean(dim=(2, 3))
        glb_max = x.amax(dim=(2, 3))
        feat = torch.cat([top_avg, bot_avg, glb_max], dim=1)
        feat = self.drop(F.relu(self.fc1(feat)))
        return self.fc2(feat).squeeze(-1)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros(w.shape[0])
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = (b - mean) * scale + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def focal_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
    gamma: float = 1.5,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    smoothed = targets * (1.0 - 2.0 * label_smoothing) + label_smoothing
    bce = F.binary_cross_entropy_with_logits(logits, smoothed, reduction="none")
    probs = torch.sigmoid(logits)
    pt = smoothed * probs + (1.0 - smoothed) * (1.0 - probs)
    w = targets * pos_weight + (1.0 - targets) * 1.0
    loss = w * ((1.0 - pt) ** gamma) * bce
    return loss.mean()


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    pos_ranks = ranks[y_true == 1].sum()
    n_p = float(len(pos))
    n_n = float(len(neg))
    return float((pos_ranks - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


@torch.no_grad()
def predict_video(model: nn.Module, frames: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    n = len(frames)
    probs = np.zeros(n, dtype=np.float32)
    batch_size = 128
    idxs = list(range(3, n))
    for s in range(0, len(idxs), batch_size):
        chunk = idxs[s:s + batch_size]
        xs = np.stack([build_sample_tensor(frames, i) for i in chunk], axis=0)
        t = torch.from_numpy(xs).to(device)
        p = torch.sigmoid(model(t)).cpu().numpy()
        for idx, pv in zip(chunk, p):
            probs[idx] = pv
    return probs


def eval_events(
    probs: np.ndarray,
    combat: np.ndarray,
    labels: np.ndarray,
    anchors: np.ndarray,
    threshold: float,
    cooldown_steps: int = 7,
    confirm_frames: int = 1,
) -> dict[str, float]:
    """Event-level evaluation:
    - Event Recall: fraction of verified Cue-A anchors k hit inside [k-5, k].
    - Calm-Scene FP/min: false triggers strictly on clean calm frames (labels == 0),
      excluding ambiguous mid-exchange frames (labels == -1) so unlabeled real attacks aren't penalized.
    """
    triggers: list[int] = []
    consec = 0
    last_trig = -1000
    for i in range(3, len(probs)):
        if not combat[i]:
            consec = 0
            continue
        if probs[i] >= threshold:
            consec += 1
        else:
            consec = 0
        if consec >= confirm_frames and (i - last_trig) >= cooldown_steps:
            triggers.append(i)
            last_trig = i
            consec = 0

    matched_anchors = set()
    tp = 0
    calm_fp = 0
    ambig = 0
    for t in triggers:
        hit = False
        for ai, k in enumerate(anchors):
            if k - 5 <= t <= k:
                hit = True
                matched_anchors.add(ai)
        if hit:
            tp += 1
        elif labels[t] == 0:
            calm_fp += 1
        else:
            ambig += 1

    calm_min = max(1e-6, float((labels == 0).sum()) / FPS / 60.0)
    recall = len(matched_anchors) / max(1, len(anchors))
    calm_precision = tp / max(1, tp + calm_fp)
    calm_fp_per_min = calm_fp / calm_min
    f1 = 2 * recall * calm_precision / max(1e-6, recall + calm_precision)
    return {
        "threshold": threshold,
        "confirm": confirm_frames,
        "triggers": len(triggers),
        "tp": tp,
        "calm_fp": calm_fp,
        "ambig": ambig,
        "matched": len(matched_anchors),
        "total_anchors": len(anchors),
        "recall": recall,
        "precision": calm_precision,
        "fp_per_min": calm_fp_per_min,
        "f1": f1,
    }


def export_model(
    model: GanryuKakeiNet,
    export_dir: str,
    onnx_path: str,
    meta: dict,
    ref_input: np.ndarray,
    ref_prob: float,
) -> None:
    os.makedirs(export_dir, exist_ok=True)
    model.eval().cpu()

    layers = []
    blobs = []
    offset = 0

    def add_blob(arr: np.ndarray) -> tuple[int, int]:
        nonlocal offset
        flat = np.ascontiguousarray(arr.astype(np.float32)).ravel()
        start = offset
        blobs.append(flat)
        offset += flat.size
        return start, flat.size

    def add_conv(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d, kind: str, stride: int, in_ch: int, out_ch: int):
        w, b = fold_conv_bn(conv, bn)
        wo, wl = add_blob(w)
        bo, bl = add_blob(b)
        layers.append({
            "name": name,
            "kind": kind,
            "inCh": in_ch,
            "outCh": out_ch,
            "stride": stride,
            "wOffset": wo,
            "wLen": wl,
            "bOffset": bo,
            "bLen": bl,
        })

    add_conv("stem", model.stem, model.stem_bn, "conv3x3", 2, 10, 12)
    add_conv("b1_dw", model.b1.dw, model.b1.bn1, "dwconv3x3", 2, 12, 12)
    add_conv("b1_pw", model.b1.pw, model.b1.bn2, "pwconv1x1", 1, 12, 24)
    add_conv("b2_dw", model.b2.dw, model.b2.bn1, "dwconv3x3", 1, 24, 24)
    add_conv("b2_pw", model.b2.pw, model.b2.bn2, "pwconv1x1", 1, 24, 40)
    add_conv("b3_dw", model.b3.dw, model.b3.bn1, "dwconv3x3", 2, 40, 40)
    add_conv("b3_pw", model.b3.pw, model.b3.bn2, "pwconv1x1", 1, 40, 56)
    add_conv("b4_dw", model.b4.dw, model.b4.bn1, "dwconv3x3", 2, 56, 56)
    add_conv("b4_pw", model.b4.pw, model.b4.bn2, "pwconv1x1", 1, 56, 64)

    fc1_w = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    fc1_b = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    w1o, w1l = add_blob(fc1_w)
    b1o, b1l = add_blob(fc1_b)
    layers.append({
        "name": "fc1",
        "kind": "linear_relu",
        "inCh": 192,
        "outCh": 48,
        "stride": 1,
        "wOffset": w1o,
        "wLen": w1l,
        "bOffset": b1o,
        "bLen": b1l,
    })

    fc2_w = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    w2o, w2l = add_blob(fc2_w)
    b2o, b2l = add_blob(fc2_b)
    layers.append({
        "name": "fc2",
        "kind": "linear_sigmoid",
        "inCh": 48,
        "outCh": 1,
        "stride": 1,
        "wOffset": w2o,
        "wLen": w2l,
        "bOffset": b2o,
        "bLen": b2l,
    })

    weights = np.concatenate(blobs)
    bin_path = os.path.join(export_dir, "model.bin")
    weights.tofile(bin_path)

    # Save a compact parity check input tensor (also inside model.bin? No, separate tiny JSON ref file)
    ref_tensor = ref_input.astype(np.float32)
    ref_path = os.path.join(export_dir, "parity_ref.bin")
    ref_tensor.tofile(ref_path)

    manifest = {
        "name": "GanryuKakeiNet",
        "version": "1.0.0",
        "inputWidth": W,
        "inputHeight": H,
        "inputChannels": 10,
        "temporalStepMs": 1000.0 / FPS,
        "totalFloats": int(weights.size),
        "weightsFile": "model.bin",
        "parityRefFile": "parity_ref.bin",
        "parityExpectedProb": float(ref_prob),
        "layers": layers,
        **meta,
    }
    json_path = os.path.join(export_dir, "model.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Exported weights: {bin_path} ({os.path.getsize(bin_path)/1024:.1f} KB, {weights.size} floats)")
    print(f"Exported manifest: {json_path}")

    # Also export ONNX for reference sanity
    if onnx_path:
        try:
            dummy = torch.from_numpy(ref_input[None])
            torch.onnx.export(
                model,
                dummy,
                onnx_path,
                input_names=["input"],
                output_names=["logit"],
                opset_version=17,
            )
            print(f"Exported ONNX: {onnx_path} ({os.path.getsize(onnx_path)/1024:.1f} KB)")
        except Exception as exc:
            print(f"ONNX export skipped: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--onnx", default="")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    raw = np.load(args.dataset)
    data = {k: raw[k] for k in raw.files}

    train_ds = GanryuDataset(data, TRAIN_VIDEOS, augment=True)
    val_ds = GanryuDataset(data, [VAL_VIDEO], augment=False)
    pos_train = sum(1 for _, _, l in train_ds.items if l == 1.0)
    neg_train = len(train_ds.items) - pos_train
    pos_val = sum(1 for _, _, l in val_ds.items if l == 1.0)
    neg_val = len(val_ds.items) - pos_val
    print(f"Train samples: {len(train_ds)} (pos={pos_train}, neg={neg_train})", flush=True)
    print(f"Held-out {VAL_VIDEO} clean samples: {len(val_ds)} (pos={pos_val}, neg={neg_val})", flush=True)

    pos_weight = float(min(5.0, max(2.0, neg_train / max(1, pos_train) * 0.65)))
    print(f"Using pos_weight={pos_weight:.2f}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = GanryuKakeiNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GanryuKakeiNet params: {n_params}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    val_frames = data[f"{VAL_VIDEO}_frames"]
    val_labels = data[f"{VAL_VIDEO}_labels"]
    val_combat = data[f"{VAL_VIDEO}_combat"]
    val_anchors = data[f"{VAL_VIDEO}_anchors"]
    val_eval_mask = (val_labels == 0) | (val_labels == 1)

    best_auroc = -1.0
    best_state = None
    best_probs = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(bx)
            loss = focal_bce_loss(logits, by, pos_weight=pos_weight, gamma=1.5, label_smoothing=0.03)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)
        sched.step()
        avg_loss = total_loss / max(1, len(train_ds))

        probs = predict_video(model, val_frames, device)
        auroc = compute_auroc(val_labels[val_eval_mask], probs[val_eval_mask])
        ev = eval_events(probs, val_combat, val_labels, val_anchors, threshold=0.65, confirm_frames=1)
        if epoch == 1 or epoch % 5 == 0 or auroc > best_auroc:
            print(
                f"Epoch {epoch:02d}/{args.epochs} loss={avg_loss:.4f} "
                f"clean_auroc={auroc:.4f} ev@0.65: R={ev['recall']:.2f} "
                f"P_calm={ev['precision']:.2f} CalmFP/m={ev['fp_per_min']:.1f} ambig={ev['ambig']}",
                flush=True,
            )
        if auroc > best_auroc:
            best_auroc = auroc
            best_probs = probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_probs is not None
    model.load_state_dict(best_state)
    model.eval()

    print(f"\n=== Held-Out {VAL_VIDEO} Clean Event Sweep (best clean AUROC={best_auroc:.4f}) ===", flush=True)
    all_evs = []
    for confirm in (1, 2):
        for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
            ev = eval_events(best_probs, val_combat, val_labels, val_anchors, threshold=thr, confirm_frames=confirm)
            all_evs.append(ev)
            print(
                f"  confirm={confirm} thr={thr:.2f} | R={ev['recall']*100:5.1f}% "
                f"P_calm={ev['precision']*100:5.1f}% CalmFP/m={ev['fp_per_min']:4.1f} "
                f"({ev['matched']}/{ev['total_anchors']}, tp={ev['tp']} cfp={ev['calm_fp']} amb={ev['ambig']}) F1={ev['f1']:.3f}",
                flush=True,
            )

    eligible = [e for e in all_evs if e["fp_per_min"] <= 3.0]
    if eligible:
        best_ev = max(eligible, key=lambda e: (e["recall"], e["precision"]))
    else:
        best_ev = max(all_evs, key=lambda e: e["f1"])
    print(f"\nSelected operating point: {best_ev}", flush=True)

    # Build parity reference sample from a positive frame in held-out video
    pos_indices = np.where(val_labels == 1)[0]
    ref_idx = int(pos_indices[len(pos_indices) // 2]) if len(pos_indices) > 0 else 10
    ref_input = build_sample_tensor(val_frames, ref_idx)
    with torch.no_grad():
        ref_prob = float(torch.sigmoid(model(torch.from_numpy(ref_input[None]).to(device))).item())

    meta = {
        "recommendedThreshold": float(best_ev["threshold"]),
        "recommendedConfirmFrames": int(best_ev["confirm"]),
        "validationVideo": VAL_VIDEO,
        "validationAuroc": round(float(best_auroc), 4),
        "validationRecall": round(float(best_ev["recall"]), 4),
        "validationPrecision": round(float(best_ev["precision"]), 4),
        "validationFpPerMin": round(float(best_ev["fp_per_min"]), 2),
        "validationF1": round(float(best_ev["f1"]), 4),
        "trainVideos": TRAIN_VIDEOS,
        "params": int(n_params),
    }
    export_model(model, args.export_dir, args.onnx, meta, ref_input, ref_prob)


if __name__ == "__main__":
    main()
