"""
Run once before launching the dashboard:

    python train.py                 # full run: 100 splits, 50 permutation repeats (a few minutes)
    python train.py --quick         # 20 splits, 10 repeats (for testing)

Writes everything the dashboard needs into ./artifacts.
"""

import argparse
import time

import hf_core as core


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.splits, args.repeats = 20, 10

    df = core.load_data()
    print(f"Loaded {len(df)} patients, death rate {df[core.TARGET].mean():.1%}")

    t0 = time.time()
    last = [-1]

    def progress(frac, msg):
        pct = int(frac * 100)
        if pct != last[0]:
            last[0] = pct
            print(f"\r[{pct:3d}%] {msg:<70}", end="", flush=True)

    art = core.build_artifacts(df, n_splits=args.splits, n_repeats=args.repeats, progress=progress)
    print(f"\nFinished in {time.time() - t0:.0f}s -> {core.ARTIFACT_DIR}")

    summary = core.summarise_results(art["split_results"])
    print(summary.pivot_table(index=["Feature Set", "Model"], columns="Metric", values="Mean")
          [core.METRICS].round(3).to_string())


if __name__ == "__main__":
    main()
