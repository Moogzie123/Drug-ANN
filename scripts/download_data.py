#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hgtsde.data.hetionet import HetionetDataset
from hgtsde.data.repodb import RepoDBDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess RepoDB/Hetionet.")
    parser.add_argument("--dataset", choices=["repodb", "hetionet"], required=True)
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    args = parser.parse_args()

    raw_dir = ROOT / args.raw_dir
    processed_dir = ROOT / args.processed_dir
    if args.dataset == "repodb":
        ds = RepoDBDataset(raw_dir=raw_dir, processed_dir=processed_dir)
    else:
        ds = HetionetDataset(raw_dir=raw_dir, processed_dir=processed_dir)
    data = ds.process()
    print(f"Saved {args.dataset} as HeteroData with metadata: {data.metadata()}")


if __name__ == "__main__":
    main()
