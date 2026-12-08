"""Verify the cardiac_v2 activity stack against the bundle's real-data references.

Checks (all must pass before deploying):
  1. server preprocessing (servers/container_inference/clip_preprocess.py) on the reference PNG frames
     == reference/pixel_values.npy
  2. CLIP engine: pixel_values -> embeddings, cosine >= 0.995 vs reference/image_embeds.npy
  3. ensemble engine: reference windows -> probs, close to reference/ensemble_probs.npy, same argmax

    python conversion/verify_cardiac_v2_engines.py                    # TensorRT engines (.ts), in the container
    python conversion/verify_cardiac_v2_engines.py --backend pytorch  # PyTorch models from the bundle (no TRT)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

INFERENCE_ROOT = Path(__file__).resolve().parents[1]
for p in (INFERENCE_ROOT, INFERENCE_ROOT / "servers"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from container_inference.clip_preprocess import clip_preprocess_bgr  # noqa: E402  (the server's own code)
from models.clip_visual import build_clip_visual  # noqa: E402


def as_tensor(out):
    return (out[0] if isinstance(out, (tuple, list)) else out).float()


def main() -> None:
    ck = INFERENCE_ROOT / "checkpoints"
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=ck / "cardiac_v2")
    p.add_argument("--backend", choices=["trt", "pytorch"], default="trt")
    p.add_argument("--clip-engine", type=Path, default=ck / "clip_vitb32_visual_trt.ts")
    p.add_argument("--activity-engine", type=Path, default=ck / "mtrsap_cardiac_v2_ensemble_trt.ts")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ok = True

    ref = a.bundle / "clip_vitb32" / "reference"
    meta = json.load(open(ref / "reference.json"))
    pix_ref = np.load(ref / "pixel_values.npy")
    pix = np.stack([clip_preprocess_bgr(cv2.imread(str(ref / f))) for f in meta["png_files"]])
    d = float(np.abs(pix - pix_ref).max())
    print(f"[1] server preprocessing vs reference: max abs diff {d:.2e}  {'OK' if d < 2e-2 else 'FAIL'}")
    ok &= d < 2e-2

    if a.backend == "trt":
        from container_inference.trt_runtime import ensure_torch_tensorrt_runtime, load_trt_engine
        ensure_torch_tensorrt_runtime()
        clip_m = load_trt_engine(a.clip_engine, dev)
        act_m = load_trt_engine(a.activity_engine, dev)
    else:
        sys.path.insert(0, str(INFERENCE_ROOT / "conversion"))
        from MTRSAP_ensemble_to_tensorRT import SoftmaxEnsemble, build_head
        clip_m = build_clip_visual(a.bundle / "clip_vitb32" / "clip_vitb32_visual_state_dict.pt", device=dev)
        heads = sorted((a.bundle / "mtrsap_cardiac_v2" / "heads").glob("head_seed*.pt"))
        act_m = SoftmaxEnsemble([build_head(h, 4) for h in heads]).to(dev).eval()

    emb_ref = np.load(ref / "image_embeds.npy")
    with torch.inference_mode():
        emb = torch.cat([as_tensor(clip_m(torch.from_numpy(x[None]).to(dev))) for x in pix]).cpu().numpy()
    cos = (emb * emb_ref).sum(1) / np.linalg.norm(emb, axis=1) / np.linalg.norm(emb_ref, axis=1)
    print(f"[2] CLIP ({a.backend}) on server-preprocessed frames: min cosine {cos.min():.5f}  {'OK' if cos.min() >= 0.995 else 'FAIL'}")
    ok &= cos.min() >= 0.995

    r = a.bundle / "mtrsap_cardiac_v2" / "reference"
    x, pr = np.load(r / "windows.npy"), np.load(r / "ensemble_probs.npy")
    with torch.inference_mode():
        out = torch.cat([as_tensor(act_m(torch.from_numpy(w[None]).to(dev))) for w in x]).cpu().numpy()
    diff, agree = float(np.abs(out - pr).max()), float((out.argmax(1) == pr.argmax(1)).mean())
    print(f"[3] ensemble ({a.backend}): max abs diff {diff:.2e}, argmax agreement {agree:.0%}  "
          f"{'OK' if diff < 2e-2 and agree == 1.0 else 'FAIL'}")
    ok &= diff < 2e-2 and agree == 1.0
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
