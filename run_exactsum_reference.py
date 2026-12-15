"""Run the diameter-oriented Borassi/ExactSumSweep-style reference on multiple networks.

This wrapper calls ``borassi_exactsum_sweep_singlecc.py`` for each selected edge list,
keeps the per-WCC detail CSVs, and writes one aggregate summary CSV matching the
comparison reported in the manuscript.
"""

from pathlib import Path
import argparse
import time
import pandas as pd

from borassi_exactsum_sweep_singlecc import run_web_stanford_demo

DEFAULT_NETWORKS = [
    "web-NotreDame.txt",
    "web-Stanford.txt",
    "web-Google.txt",
    "twitter.txt",
    "livejournal.txt",
    "pokec.txt",
    "gplus.txt",
    "WikiTalk.txt",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("networks", nargs="*", default=DEFAULT_NETWORKS)
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--singlecc-every", type=int, default=100)
    ap.add_argument("--out-dir", default="exactsum_details")
    ap.add_argument("--summary", default="exactsum_reference_results_new.csv")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for network in args.networks:
        path = Path(network)
        if not path.exists():
            alt = Path("..") / network
            if alt.exists():
                path = alt
            else:
                print(f"[Skip] file not found: {network}")
                continue

        detail_csv = out_dir / f"{path.stem}_wcc_details.csv"
        t0 = time.time()
        diameter, detail = run_web_stanford_demo(
            str(path),
            num_sumsweep=args.sweeps,
            singlecc_every=args.singlecc_every,
            output_csv=str(detail_csv),
        )
        elapsed = (time.time() - t0) / 60.0
        full_bfs = int(detail.loc[detail["Processed"] == True, "Full BFS traversals"].sum())
        rows.append({
            "Network": path.name,
            "Exact Diameter": int(diameter),
            "ESS-style Complete BFS": full_bfs,
            "ESS-style Time (min)": round(elapsed, 4),
            "Detail CSV": str(detail_csv),
        })
        pd.DataFrame(rows).to_csv(args.summary, index=False)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(args.summary, index=False)
        print("\nAggregate ExactSumSweep-style reference summary")
        print(df.to_string(index=False))
        print(f"Saved: {Path(args.summary).resolve()}")


if __name__ == "__main__":
    main()
