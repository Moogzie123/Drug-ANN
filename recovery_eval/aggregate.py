from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable

import numpy as np


ARCHIVED_VALUES: Dict[str, Dict[str, float]] = {
    "hgt_only": {
        "AUROC": 0.7184,
        "AUPRC": 0.071,
        "MRR": 0.0742,
        "Hits@10": 0.1845,
    },
    "hgt_sde_full": {
        "AUROC": 0.7315,
        "AUPRC": 0.1245,
        "MRR": 0.075,
        "Hits@1": 0.0298,
        "Hits@5": 0.1012,
        "Hits@10": 0.1786,
        "ECE": 0.0191,
    },
}

LOWER_IS_BETTER = {"ECE"}


def iter_result_files(root: Path) -> Iterable[Path]:
    yield from sorted(root.glob("results/*.json"))
    yield from sorted(p for p in root.glob("*.json") if p.name.endswith("_metrics.json"))


def archived_position(values: list[float], archived: float, metric: str) -> dict:
    arr = np.array(values, dtype=float)
    if metric in LOWER_IS_BETTER:
        percentile = float((arr >= archived).mean() * 100)
        rank = int((arr < archived).sum() + 1)
        order = "lower_is_better"
    else:
        percentile = float((arr <= archived).mean() * 100)
        rank = int((arr > archived).sum() + 1)
        order = "higher_is_better"
    return {
        "archived_value": archived,
        "archived_percentile": round(percentile, 2),
        "archived_rank_if_inserted": rank,
        "rank_order": order,
    }


def aggregate(root: Path) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in iter_result_files(root):
        with path.open() as f:
            result = json.load(f)
        if "metrics" in result and "model_name" in result:
            grouped[result["model_name"]].append(result)

    report = {"schema_version": 1, "root": str(root), "models": {}}
    for model_name, results in sorted(grouped.items()):
        metric_names = sorted({name for result in results for name in result.get("metrics", {})})
        model_report = {
            "completed_seeds": sorted({result.get("seed") for result in results}),
            "num_completed_seeds": len({result.get("seed") for result in results}),
            "metrics": {},
        }
        for metric in metric_names:
            values = [float(result["metrics"][metric]) for result in results if metric in result.get("metrics", {})]
            if not values:
                continue
            item = {
                "mean": round(float(np.mean(values)), 6),
                "std": round(float(np.std(values)), 6),
                "min": round(float(np.min(values)), 6),
                "max": round(float(np.max(values)), 6),
            }
            archived = ARCHIVED_VALUES.get(model_name, {}).get(metric)
            if archived is not None:
                item.update(archived_position(values, archived, metric))
            else:
                item["archived_value"] = None
            model_report["metrics"][metric] = item
        report["models"][model_name] = model_report
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate completed historical recovery evaluation JSONs.")
    parser.add_argument("--input-dir", default="recovery_outputs")
    parser.add_argument("--output", default="", help="Optional JSON report path.")
    args = parser.parse_args(argv)
    report = aggregate(Path(args.input_dir))
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
