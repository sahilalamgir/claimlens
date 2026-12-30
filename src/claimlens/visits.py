# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false
# pyright: reportMissingTypeStubs=false, reportArgumentType=false
# (scikit-learn, datasets and matplotlib ship incomplete type hints)
import random
import re
from dataclasses import dataclass
from typing import Any, cast

import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer

HEADER = re.compile(r"^.*?Visit Type:\s*(.*?)\s*Provider Specialty:[^\n]*\n", re.S)
NEXT_VISIT = re.compile(r"\n\s*Visit \d+\s+[-–—]")
CLASSES = [
    "Physical Therapy",
    "Pain Management",
    "Radiology",
    "Orthopedic Surgery",
    "Primary Care",
    "Occupational Medicine",
    "Neurology",
    "Emergency Department",
]


@dataclass
class Split:
    texts: list[str]
    x: torch.Tensor
    y: torch.Tensor


def load_rows() -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    dataset = load_dataset("Wisedocs/mlcr-dataset", "cases_summaries", split="train")
    for row in cast("list[dict[str, str]]", dataset):
        header = HEADER.match(row["summary_text"])
        if header is None:
            continue
        visit_type = " ".join(header[1].split())
        name = re.split(r"\s+[-–—]\s+|:|\(", visit_type)[0].strip()
        if name in CLASSES:
            body = NEXT_VISIT.split(row["summary_text"][header.end() :])[0]
            rows.append((row["case_uuid"], body, CLASSES.index(name)))
    return rows


def load_splits(seed: int = 1) -> tuple[Split, Split, Split]:
    rows = load_rows()
    cases = sorted({case for case, _, _ in rows})
    random.Random(seed).shuffle(cases)
    groups = [cases[:-5], cases[-5:-3], cases[-3:]]
    vectorizer = TfidfVectorizer(max_features=5000, sublinear_tf=True)
    splits: list[Split] = []
    for i, group in enumerate(groups):
        texts = [body for case, body, _ in rows if case in group]
        labels = [label for case, _, label in rows if case in group]
        matrix: Any = vectorizer.fit_transform(texts) if i == 0 else vectorizer.transform(texts)
        x = torch.tensor(matrix.toarray(), dtype=torch.float32)
        splits.append(Split(texts, x, torch.tensor(labels)))
    return splits[0], splits[1], splits[2]
