#!/usr/bin/env python3
"""Run RankFA on one of the datasets included with the repository."""

from __future__ import annotations

import argparse
from pathlib import Path

from rankfa import DATASET_KEYS, RankFA, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_KEYS, required=True)
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.dataset, args.data_root)
    model = RankFA.fit(dataset.judgments)
    scores = model.score(dataset.judgments)

    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    model.weight_table().to_csv(output_dir / "judge_weights.csv", index=False)

    id_columns = [
        column
        for column in ("row_id", "group_id", "response")
        if column in dataset.frame.columns
    ]
    score_frame = dataset.frame.loc[:, id_columns].copy()
    score_frame["rankfa_score"] = scores
    score_frame.to_csv(output_dir / "aggregate_scores.csv", index=False)

    print(f"Dataset: {dataset.name}")
    print(f"Observations: {len(dataset.frame)}")
    print(f"Judges: {len(dataset.judge_columns)}")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
