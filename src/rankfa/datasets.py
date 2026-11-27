"""Dataset loading utilities for RankFA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


DATASET_FILES = {
    "asset": "ASSET.csv",
    "civilcomments": "CivilComments.csv",
    "instrusum": "Instrusum.csv",
    "mtbench": "MT-Bench.csv",
    "llmbar_natural": "LLMBar-Natural.csv",
    "llmbar_adversarial": "LLMBar-Adversarial.csv",
    "judgebench": "JudgeBench.csv",
}

DATASET_NAMES = {
    "asset": "ASSET",
    "civilcomments": "CivilComments",
    "instrusum": "Instrusum",
    "mtbench": "MT-Bench",
    "llmbar_natural": "LLMBar-Natural",
    "llmbar_adversarial": "LLMBar-Adversarial",
    "judgebench": "JudgeBench",
}

DATASET_KEYS = tuple(DATASET_FILES)

_NON_JUDGE_COLUMNS = {
    "row_id",
    "group_id",
    "gold",
    "response",
    "pair_label",
}


@dataclass(frozen=True)
class RankFADataset:
    """A dataset and its judge-output matrix."""

    key: str
    name: str
    frame: pd.DataFrame
    judge_columns: tuple[str, ...]

    @property
    def judgments(self) -> pd.DataFrame:
        """Return the observation-by-judge matrix used by RankFA."""
        return self.frame.loc[:, self.judge_columns].copy()


def load_dataset(
    key: str,
    root: str | Path = "datasets",
) -> RankFADataset:
    """Load one of the datasets included with RankFA."""
    if key not in DATASET_FILES:
        raise ValueError(f"unknown dataset {key!r}; choose from {DATASET_KEYS}")

    path = Path(root) / DATASET_FILES[key]
    frame = pd.read_csv(path)
    judge_columns = tuple(
        column for column in frame.columns if column not in _NON_JUDGE_COLUMNS
    )

    if len(judge_columns) < 2:
        raise RuntimeError(f"{path} does not contain at least two judge columns")
    if frame.loc[:, judge_columns].isna().any().any():
        raise RuntimeError(f"{path} contains missing judge outputs")

    return RankFADataset(
        key=key,
        name=DATASET_NAMES[key],
        frame=frame,
        judge_columns=judge_columns,
    )
