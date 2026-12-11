"""Convert the CLIP ViT-B/32 image encoder (cardiac_v2 activity features) to a TensorRT TorchScript engine.

Run on the deployment machine inside the NGC PyTorch container (see README, "Cardiac v2 activity model"):

    python conversion/CLIP_to_tensorRT.py \
        --weights checkpoints/cardiac_v2/clip_vitb32/clip_vitb32_visual_state_dict.pt \
        --output checkpoints/clip_vitb32_visual_trt.ts --fp16
"""
import argparse
import sys
from pathlib import Path

import torch

INFERENCE_ROOT = Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from models.clip_visual import build_clip_visual


def run_once(module, x):
    out = module(x) if callable(module) else module.module()(x)
    return out[0] if isinstance(out, (tuple, list)) else out


def main() -> None:
    default_weights = INFERENCE_ROOT / "checkpoints" / "cardiac_v2" / "clip_vitb32" / "clip_vitb32_visual_state_dict.pt"
    p = argparse.ArgumentParser(description="CLIP ViT-B/32 image encoder -> TensorRT TorchScript (.ts)")
    p.add_argument("--weights", type=Path, default=default_weights)
    p.add_argument("--output", type=Path, default=INFERENCE_ROOT / "checkpoints" / "clip_vitb32_visual_trt.ts")
    p.add_argument("--fp16", action="store_true", help="Enable FP16 kernels (recommended; checked against FP32 below)")
    p.add_argument("--min-cos", type=float, default=0.995, help="Minimum cosine(PT, TRT) on random inputs")
    args = p.parse_args()

    print(f"[1/4] Building CLIP image encoder from {args.weights}")
    model = build_clip_visual(args.weights, device="cuda")
    x = torch.randn(1, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        pt_out = model(x)
    print(f"  - PT output shape: {tuple(pt_out.shape)}  (expected [1, 512])")

    import torch_tensorrt

    print("[2/4] Tracing + compiling TensorRT engine")
    traced = torch.jit.freeze(torch.jit.trace(model, x, check_trace=False).eval())
    precisions = {torch.float32} | ({torch.float16} if args.fp16 else set())
    trt_module = torch_tensorrt.compile(
        traced, ir="ts", inputs=[torch_tensorrt.Input(shape=(1, 3, 224, 224), dtype=torch.float32)],
        enabled_precisions=precisions,
        # nn.MultiheadAttention traces with int64/float64 constants that TRT can't freeze otherwise
        truncate_long_and_double=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(trt_module, str(args.output))
    print(f"  - Saved: {args.output}")

    print("[3/4] Checking TRT vs PyTorch")
    with torch.inference_mode():
        trt_out = run_once(trt_module, x).float()
    cos = torch.nn.functional.cosine_similarity(pt_out, trt_out).min().item()
    print(f"  - cosine(PT, TRT) = {cos:.6f}, max abs diff = {(pt_out - trt_out).abs().max().item():.4f}")
    print("[4/4] " + ("OK" if cos >= args.min_cos else "[warn] below tolerance - try without --fp16"))
    print("Next: python conversion/verify_cardiac_v2_engines.py (checks against the bundle's real-frame references)")


if __name__ == "__main__":
    main()
