"""Stream a video through the activity backend (no HTTP) exactly as the server would see it.

Each frame gets a timestamp (video time), optionally with app-like irregular frame rate, and is fed to
MTRSAPTensorRTBackend.infer_stream_frame. Every "ready" prediction is written to a CSV and, if a
reference CSV (bundle scripts/live_pipeline_reference.py output: t_end_s,label,...) is given, compared
with it at the nearest time.

    # in the container, real TensorRT engines + Dockerfile defaults:
    python tests/simulate_activity_stream.py --video raw_trimmed.mp4 --backend trt --fps-mode jitter
    # anywhere, PyTorch stand-ins for the engines (no TensorRT):
    python tests/simulate_activity_stream.py --video raw_trimmed.mp4 --backend pytorch --bundle <bundle>
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "servers", ROOT / "conversion"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import container_inference.backends.mtrsap_trt as mt  # noqa: E402


def patch_pytorch_engines(bundle: Path, device: torch.device) -> None:
    """Replace TensorRT engine loading with the equivalent PyTorch models from the bundle."""
    from models.clip_visual import build_clip_visual
    from MTRSAP_ensemble_to_tensorRT import SoftmaxEnsemble, build_head

    clip_model = build_clip_visual(bundle / "clip_vitb32" / "clip_vitb32_visual_state_dict.pt", device=device)
    heads = sorted((bundle / "mtrsap_cardiac_v2" / "heads").glob("head_seed*.pt"))
    ensemble = SoftmaxEnsemble([build_head(h, 4) for h in heads]).to(device).eval()
    mt.ensure_torch_tensorrt_runtime = lambda: None
    mt.load_trt_engine = lambda engine_path, device: clip_model if "clip" in Path(engine_path).name else ensemble


def main() -> None:
    ck = ROOT / "checkpoints"
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--backend", choices=["trt", "pytorch"], default="trt")
    ap.add_argument("--bundle", type=Path, default=ck / "cardiac_v2")
    ap.add_argument("--clip-engine", type=Path, default=ck / "clip_vitb32_visual_trt.ts")
    ap.add_argument("--activity-engine", type=Path, default=ck / "mtrsap_cardiac_v2_ensemble_trt.ts")
    ap.add_argument("--class-map", type=Path, default=ROOT / "conversion" / "cardiac_v2_class_mapping.json")
    ap.add_argument("--fps-mode", choices=["30", "jitter"], default="30",
                    help="30: every frame at its video time; jitter: drop frames to an irregular 12-30 fps + timing noise")
    ap.add_argument("--reference", type=Path, default=None, help="reference CSV with t_end_s,label")
    ap.add_argument("--out", type=Path, default=Path("simulated_activity.csv"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.backend == "pytorch":
        patch_pytorch_engines(a.bundle, dev)
        # the backend checks that engine files exist; point it at bundle files (loaded as PyTorch above)
        a.clip_engine = a.bundle / "clip_vitb32" / "clip_vitb32_visual_state_dict.pt"
        a.activity_engine = a.bundle / "mtrsap_cardiac_v2" / "heads" / "head_seed0.pt"

    # Same settings as the Dockerfile defaults for cardiac_v2.
    backend = mt.MTRSAPTensorRTBackend(
        engine_path=a.activity_engine, class_map_path=a.class_map, window_size=30, stride=10,
        resize_short_side=224, center_crop_size=224, feature_engine_path=a.clip_engine, device=str(dev),
        feature_type="clip", feature_hz=10.0, model_output="probs", min_features=10, max_gap_seconds=2.0,
    )
    rng = np.random.default_rng(a.seed)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, idx, sent, statuses = [], 0, 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        if a.fps_mode == "jitter":
            if rng.random() < 0.35:          # ~35% of frames never reach the server (app drops)
                continue
            t += rng.normal(0, 0.008)        # send-time noise
        r = backend.infer_stream_frame("sim", frame, frame_id=str(idx), timestamp=f"{t:.6f}")
        sent += 1
        statuses[r.status] = statuses.get(r.status, 0) + 1
        if r.status == "ready":
            rows.append({"t_s": round(t, 3), "label": r.activity.label, "score": round(r.activity.score, 3)})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_s", "label", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"frames read {idx}, sent {sent} ({sent / max(idx / fps, 1e-9):.1f} fps), statuses {statuses}, "
          f"predictions {len(rows)} -> {a.out}")
    if a.reference:
        ref = list(csv.DictReader(open(a.reference)))
        rt = np.array([float(r["t_end_s"]) for r in ref])
        agree = [ref[int(np.abs(rt - row["t_s"]).argmin())]["label"] == row["label"] for row in rows]
        print(f"agreement with reference (nearest second): {np.mean(agree):.1%} over {len(agree)} predictions")


if __name__ == "__main__":
    main()
