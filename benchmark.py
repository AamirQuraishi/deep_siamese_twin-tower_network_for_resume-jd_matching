"""Evaluate all valid human rankings. No trained parameters or class labels."""
import ast
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import ndcg_score
from ranking import cosine, bm25, tokens

REV = "7ee8f043c6e31ee94cb67f5e60b069901b533adf"


def extract(path):
    with ZipFile(path) as file:
        tree = ElementTree.fromstring(file.read("word/document.xml"))
    text = " ".join(t.text or "" for t in tree.iter() if t.tag.endswith("}t"))
    if not tokens(text):
        raise ValueError("Empty CV")
    return text


def relevance(order):
    if sorted(order) != [1, 2, 3, 4, 5]:
        raise ValueError("Not a permutation")
    return 4 - np.argsort(order)


def evaluate(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
    if git("rev-parse", "HEAD") != REV or git("status", "--porcelain"):
        raise ValueError("Use a clean checkout of " + REV)
    with (root / "5_vacancies.csv").open() as f:
        jobs = [r["job_description"] for r in csv.DictReader(f)]
    raw = next(root.glob("annotations*.txt")).read_text()
    tree = ast.parse(raw[raw.index("ANNOTATOR_1_RANKINGS"):])
    labels = [ast.literal_eval(node.value) for node in tree.body]
    assert len(jobs) == 5 and len(labels) == 2 and all(len(a) == 30 for a in labels)
    excluded, queries, truth, agreement = [], [], [], []
    for i, (a, b) in enumerate(zip(*labels), 1):
        try:
            gains = (relevance(a) + relevance(b)) / 2
        except ValueError:
            excluded.append(i)
            continue
        agreement.append(a[0] == b[0])
        truth.append(gains)
        queries.append(extract(root / "CV" / f"{i}.docx"))
    y = np.stack(truth)
    report = dict(revision=REV, excluded_invalid_orders=excluded, queries=len(y),
                  unique_texts=len({tuple(tokens(q)) for q in queries}),
                  annotator_top1_agreements=sum(agreement), jobs=len(jobs))
    for name, method in [("tied", lambda q, docs: np.zeros(len(docs))),
                         ("tfidf", cosine), ("bm25", bm25)]:
        scores, elapsed = [], []
        for query in queries:
            start = time.perf_counter()
            scores.append(method(query, jobs))
            elapsed.append((time.perf_counter() - start) * 1000)
        scores = np.stack(scores)
        top = scores == scores.max(axis=1, keepdims=True)
        best = y == y.max(axis=1, keepdims=True)
        report[name] = dict(ndcg3=round(ndcg_score(y, scores, k=3), 4),
                            best_at_1=round(float(np.mean((top * best).sum(1) / top.sum(1))), 4),
                            bottom_in_top_tie=int(((y == y.min(1, keepdims=True)) & top).any(1).sum()),
                            median_ms=round(float(np.median(elapsed)), 3))
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
