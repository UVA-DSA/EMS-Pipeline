"""Convert the cardiac_v2 MTRSAP heads into ONE TensorRT TorchScript engine (softmax-averaged ensemble).

Input  : features [1, 30, 512]  (30 CLIP features = 3 s at 10 Hz, newest last)
Output : probs    [1, 12]       (mean of the heads' softmax; the server runs with ACTIVITY_MODEL_OUTPUT=probs)

    python conversion/MTRSAP_ensemble_to_tensorRT.py \
        --heads checkpoints/cardiac_v2/mtrsap_cardiac_v2/heads/head_seed0.pt \
                checkpoints/cardiac_v2/mtrsap_cardiac_v2/heads/head_seed1.pt \
                checkpoints/cardiac_v2/mtrsap_cardiac_v2/heads/head_seed2.pt \
        --output checkpoints/mtrsap_cardiac_v2_ensemble_trt.ts
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

INFERENCE_ROOT = Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from conversion.MTRSAP_model_to_tensorRT import infer_model_config, load_state_dict  # noqa: E402
from models.mtrsap_model import TransformerInferenceModel  # noqa: E402


class SoftmaxEnsemble(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        probs = [torch.softmax(h(features), dim=-1) for h in self.heads]
        return torch.stack(probs, dim=0).mean(dim=0)


def build_head(path: Path, nhead: int) -> nn.Module:
    state = load_state_dict(path)
    cfg = infer_model_config(state)
    head = TransformerInferenceModel(
        input_dim=cfg["input_dim"], d_model=cfg["d_model"], output_dim=cfg["output_dim"],
        kernel_size=cfg["kernel_size"], nhead=nhead, num_layers=cfg["num_layers"], dropout=0.1,
        max_len=cfg["max_len"], batch_first=True,
    )
    res = head.load_state_dict(state, strict=False)
    core_missing = [k for k in res.missing_keys if k.split(".")[0] in ("encoder", "transformer", "out")]
    if core_missing:
        raise RuntimeError(f"{path}: missing weights {core_missing[:5]}")
    print(f"  - {path.name}: input_dim={cfg['input_dim']} kernel={cfg['kernel_size']} classes={cfg['output_dim']}")
    return head.eval()


def main() -> None:
    heads_dir = INFERENCE_ROOT / "checkpoints" / "cardiac_v2" / "mtrsap_cardiac_v2" / "heads"
    p = argparse.ArgumentParser(description="cardiac_v2 MTRSAP heads -> one TensorRT TorchScript ensemble (.ts)")
    p.add_argument("--heads", type=Path, nargs="+", default=sorted(heads_dir.glob("head_seed*.pt")))
    p.add_argument("--output", type=Path, default=INFERENCE_ROOT / "checkpoints" / "mtrsap_cardiac_v2_ensemble_trt.ts")
    p.add_argument("--seq-len", type=int, default=30)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--fp16", action="store_true", help="Usually unnecessary: the heads are tiny")
    p.add_argument("--atol", type=float, default=1e-3)
    args = p.parse_args()
    if not args.heads:
        raise SystemExit("No heads found; pass --heads ...")

    print(f"[1/4] Building {len(args.heads)} heads")
    model = SoftmaxEnsemble([build_head(h, args.nhead) for h in args.heads]).cuda().eval()
    feat_dim = model.heads[0].encoder.encoder[0].in_channels
    x = torch.randn(1, args.seq_len, feat_dim, device="cuda").abs()
    with torch.inference_mode():
        pt_out = model(x)
    print(f"  - PT output shape: {tuple(pt_out.shape)}, sums to {pt_out.sum().item():.4f}")

    import torch_tensorrt

    print("[2/4] Tracing + compiling TensorRT engine")
    traced = torch.jit.freeze(torch.jit.trace(model, x, check_trace=False).eval())
    precisions = {torch.float32} | ({torch.float16} if args.fp16 else set())
    trt_module = torch_tensorrt.compile(
        traced, ir="ts", inputs=[torch_tensorrt.Input(shape=(1, args.seq_len, feat_dim), dtype=torch.float32)],
        enabled_precisions=precisions,
        # nn.MultiheadAttention traces with int64/float64 constants that TRT can't freeze otherwise
        truncate_long_and_double=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(trt_module, str(args.output))
    print(f"  - Saved: {args.output}")

    print("[3/4] Checking TRT vs PyTorch")
    with torch.inference_mode():
        out = trt_module(x)
    out = (out[0] if isinstance(out, (tuple, list)) else out).float()
    diff = (pt_out - out).abs().max().item()
    print(f"  - max abs diff = {diff:.2e}, argmax match = {bool((pt_out.argmax(-1) == out.argmax(-1)).all())}")
    print("[4/4] " + ("OK" if diff <= args.atol else "[warn] above tolerance"))
    print("Next: python conversion/verify_cardiac_v2_engines.py")


if __name__ == "__main__":
    main()
