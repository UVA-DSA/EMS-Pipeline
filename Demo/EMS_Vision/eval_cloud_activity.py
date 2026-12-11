"""
Score cloud (Claude) activity recognition on labelled session recordings
(EMS_RECORD=1 runs with a ground_truth.csv, see ~/ems_recordings/README.md).

    python -m EMS_Vision.eval_cloud_activity ~/ems_recordings [runs...] \
        [--backend cloud|hybrid] [--dry-run] [--model claude-opus-5-5] [--effort low] \
        [--frames 3] [--span 2] [--max-calls N] [--budget USD] [--out results.json]

Run with --dry-run first: it makes no API calls and estimates how many calls
and dollars the real run would take (from typical per-call cost and latency).

--backend hybrid asks Claude only while the local model is unsure, exactly as
live (claude_activity.hybrid_needs_cloud), using the local predictions saved
in the recording, i.e. the local model that ran when it was recorded.

Each recording is replayed on its own clock with the live rules of
claude_activity.CloudActivity: a call starts when one is due and none is in
flight, using the clip that ends at that frame; it occupies the next
latency seconds (the real API latency of that call). Runs are replayed in
parallel. This spends real API money: about one call per 1-3 s of recording.

Two scores:
  clip  each reply vs the label at its newest frame (how often Claude is right)
  live  what the HUD would show at each second the local model predicted in
        the recording (the latest reply already received, if its newest frame
        is at most --stale s old; otherwise nothing) vs the label at t - 0.5 s.
        Same seconds and rule as the local model's scores, so the numbers compare.
The label at t - 0.5 s is used because both models' labels describe roughly
the last second.
"""
import argparse
import collections
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from EMS_Vision import claude_activity as ca
from EMS_Vision.replay_recording import gt_at, load_gt


def replay_run(run_dir, make_recognizer, args, budget):
    recognizer = make_recognizer()  # one per run: last_latency_ms / last_error are per instance
    records = [json.loads(line) for line in open(os.path.join(run_dir, "frames.jsonl"))]
    with open(os.path.join(run_dir, "frames.mjpeg"), "rb") as f:
        mjpeg = f.read()
    segments = load_gt(os.path.join(run_dir, "ground_truth.csv"))
    t0 = records[0]["t"]
    buf = ca.FrameBuffer(keep_s=args.span + 1.0)
    history = collections.deque(maxlen=ca.HISTORY_LEN)
    # the local model's predictions as recorded (t, activity dict), for the hybrid gate
    local_preds = [(r["t"], r["act"]["activity"]) for r in records
                   if (r.get("act") or {}).get("status") == "ready" and isinstance(r["act"].get("activity"), dict)]

    def local_at(t):
        best = None
        for tl, a in local_preds:
            if tl > t:
                break
            best = a
        return best

    replies, next_at, busy_until = [], t0 + args.span, float("-inf")
    for r in records:
        t = r["t"]
        off, n = r["jpeg"]
        buf.add(t, mjpeg[off:off + n])
        if t < next_at or t < busy_until or budget.exhausted():
            continue
        if args.backend == "hybrid" and not ca.hybrid_needs_cloud(local_at(t)):
            continue
        if args.max_calls and len(replies) >= args.max_calls:
            break
        if args.dry_run:
            res = {"label": "(dry run)", "action": None, "confidence": 0.0, "evidence": "", "usage": None,
                   "cost_usd": ca.TYPICAL_COST_PER_CALL_USD.get(args.model, 0.005)}
            latency = ca.TYPICAL_LATENCY_S
        else:
            clip = buf.clip(args.frames, args.span)
            res = recognizer.classify(clip, history=[(t - h["frame_t"], h["label"]) for h in history])
            latency = (recognizer.last_latency_ms or 0) / 1000.0
        busy_until = t + latency
        reply = {"frame_t": t - t0, "received": t - t0 + latency, "latency_s": latency,
                 "gt": gt_at(segments, t - t0 - 0.5)}
        if res is not None:
            reply.update({k: res[k] for k in ("label", "action", "confidence", "evidence", "cost_usd", "usage")})
            res["frame_t"] = t
            history.append(res)
            budget.add(res.get("cost_usd") or 0.0)
        else:
            reply["error"] = recognizer.last_error
        replies.append(reply)
        steady = list(history)[-ca.STEADY_REPEATS:]
        steady = (len(steady) == ca.STEADY_REPEATS and len({h["label"] for h in steady}) == 1
                  and all(h["confidence"] >= ca.STEADY_MIN_CONFIDENCE for h in steady))
        next_at = t + (ca.STEADY_INTERVAL_S if steady else args.interval)

    # live: what would be on screen at each second the local model predicted
    live = []
    for r in records:
        act = r.get("act") or {}
        if act.get("status") != "ready" or not isinstance(act.get("activity"), dict):
            continue
        t = r["t"] - t0
        gt = gt_at(segments, t - 0.5)
        if gt is None or (args.max_calls and replies and t > replies[-1]["received"]):
            continue
        shown = None
        for rep in replies:
            if rep["received"] <= t and "label" in rep and t - rep["frame_t"] <= args.stale:
                shown = rep
        local = act["activity"]
        then = local_at(t0 + shown["frame_t"]) if shown else None
        hybrid = ca.choose_activity("hybrid", local, shown, True, then.get("label") if then else None)
        live.append({"t": t, "gt": gt, "cloud": shown["label"] if shown else None,
                     "cloud_conf": shown["confidence"] if shown else None,
                     "local_recorded": local.get("label"),
                     "hybrid": hybrid.get("label") if hybrid else None})
    return {"replies": replies, "live": live, "seconds": records[-1]["t"] - t0}


class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self._lock = cap, 0.0, threading.Lock()

    def add(self, usd):
        with self._lock:
            self.spent += usd

    def exhausted(self):
        return bool(self.cap) and self.spent >= self.cap


def summarize_dry_run(results, args):
    calls = sum(len(r["replies"]) for r in results.values())
    secs = sum(r["seconds"] for r in results.values())
    per_call = ca.TYPICAL_COST_PER_CALL_USD.get(args.model, 0.005)
    print(f"\nDRY RUN (no API calls) | {args.model} | backend {args.backend}")
    print(f"{secs:.0f} s of video -> ~{calls} calls -> ~${calls * per_call:.2f} "
          f"(~${calls * per_call / max(secs, 1) * 180:.2f} per 3 min of video)")


def summarize(results, min_conf):
    clip_ok = clip_n = 0
    live_ok = live_n = 0
    per_class = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()
    lat, cost, calls, errors = [], 0.0, 0, 0
    print(f"\n{'run':18} {'calls':>5} {'clip acc':>9} {'live acc':>9} {'lat p50/p90 (s)':>16} {'cost $':>7}")
    for run, res in results.items():
        reps = res["replies"]
        ok = sum(1 for r in reps if r.get("label") == r["gt"] and r["gt"])
        n = sum(1 for r in reps if r["gt"] and "label" in r)
        lv = res["live"]
        lok = sum(1 for x in lv if x["cloud"] == x["gt"])
        ls = sorted(r["latency_s"] for r in reps)
        c = sum(r.get("cost_usd") or 0 for r in reps)
        print(f"{run:18} {len(reps):5d} {ok / max(n, 1):9.0%} {lok / max(len(lv), 1):9.0%} "
              f"{ls[len(ls) // 2] if ls else 0:7.1f}/{ls[int(len(ls) * .9)] if ls else 0:<7.1f} {c:7.2f}")
        clip_ok, clip_n, live_ok, live_n = clip_ok + ok, clip_n + n, live_ok + lok, live_n + len(lv)
        lat += ls
        cost += c
        calls += len(reps)
        errors += sum(1 for r in reps if "error" in r)
        for r in reps:
            if r["gt"] and "label" in r:
                per_class[r["gt"]][0] += r["label"] == r["gt"]
                per_class[r["gt"]][1] += 1
                if r["label"] != r["gt"]:
                    confusions[(r["gt"], r["label"])] += 1
    lat.sort()
    print(f"{'ALL':18} {calls:5d} {clip_ok / max(clip_n, 1):9.1%} {live_ok / max(live_n, 1):9.1%} "
          f"{lat[len(lat) // 2] if lat else 0:7.1f}/{lat[int(len(lat) * .9)] if lat else 0:<7.1f} {cost:7.2f}"
          f"   errors {errors}")
    print(f"live: {live_ok}/{live_n} seconds;  cost per call ~${cost / max(calls, 1):.4f}")
    secs = sum(r["seconds"] for r in results.values())
    print(f"cost per 3 min of video ~${cost / max(secs, 1) * 180:.2f}")
    lv = [x for r in results.values() for x in r["live"]]
    if lv:
        print(f"live, same seconds: local model (as recorded) {sum(x['local_recorded'] == x['gt'] for x in lv) / len(lv):.1%}"
              f" | hybrid {sum(x['hybrid'] == x['gt'] for x in lv) / len(lv):.1%}"
              f" | cloud only {sum(x['cloud'] == x['gt'] for x in lv) / len(lv):.1%}")
    print("\nclip accuracy per true class:")
    for cls, (ok, n) in sorted(per_class.items(), key=lambda kv: -kv[1][1]):
        print(f"  {cls:22} {ok:3d}/{n:<3d} {ok / n:4.0%}")
    print("\nmost common mistakes (true -> answered):")
    for (g, p), k in confusions.most_common(12):
        print(f"  {g:22} -> {p:22} {k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="a recording folder, or a folder of them (~/ems_recordings)")
    ap.add_argument("runs", nargs="*", help="run folder names under root (default: all with ground_truth.csv)")
    ap.add_argument("--backend", choices=("cloud", "hybrid"), default="cloud",
                    help="hybrid: call only while the recorded local model is unsure")
    ap.add_argument("--dry-run", action="store_true", help="no API calls: estimate calls and cost")
    ap.add_argument("--model", default=ca.DEFAULT_MODEL)
    ap.add_argument("--effort", default=ca.DEFAULT_EFFORT)
    ap.add_argument("--frames", type=int, default=ca.DEFAULT_FRAMES)
    ap.add_argument("--span", type=float, default=ca.DEFAULT_SPAN_S)
    ap.add_argument("--interval", type=float, default=ca.DEFAULT_INTERVAL_S)
    ap.add_argument("--stale", type=float, default=ca.DEFAULT_STALE_S)
    ap.add_argument("--timeout", type=float, default=ca.DEFAULT_TIMEOUT_S)
    ap.add_argument("--max-calls", type=int, default=0, help="per run (0 = no limit); for a quick test")
    ap.add_argument("--budget", type=float, default=15.0, help="stop calling after this many USD (estimated)")
    ap.add_argument("--min-conf", type=float, default=ca.DEFAULT_MIN_CONFIDENCE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", help="write all replies and live labels to this JSON file")
    args = ap.parse_args()

    root = os.path.expanduser(args.root)
    if os.path.exists(os.path.join(root, "frames.jsonl")):
        run_dirs = {os.path.basename(root.rstrip("/")): root}
    else:
        names = args.runs or sorted(d for d in os.listdir(root)
                                    if os.path.exists(os.path.join(root, d, "ground_truth.csv")))
        run_dirs = {n: os.path.join(root, n) for n in names}

    def make_recognizer():
        return ca.ClaudeActivityRecognizer(model=args.model, effort=args.effort, timeout_s=args.timeout)
    budget = Budget(args.budget)
    print(f"{len(run_dirs)} runs | backend {args.backend}{' (DRY RUN)' if args.dry_run else ''} | "
          f"{args.model} effort={args.effort} | {args.frames} frames over "
          f"{args.span:g} s every {args.interval:g} s | budget ${args.budget:g}")
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {name: pool.submit(replay_run, d, make_recognizer, args, budget) for name, d in run_dirs.items()}
        results = {name: f.result() for name, f in futures.items()}
    print(f"done in {time.time() - started:.0f} s")
    if args.dry_run:
        summarize_dry_run(results, args)
        return
    summarize(results, args.min_conf)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
