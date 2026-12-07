#!/usr/bin/env python3
"""Aggregate finished runs into one CSV.

    python -m fedlora.summarize results > summary.csv

Columns: tag, asr, floor, delta, benign_loss, norm_ratio, dispersion, auc.
The last three come from module_features.csv and are left empty when a run
did not write that file.
"""
import json
import os
import sys

import numpy as np


def auc(mal, ben):
    labels = np.r_[np.ones(len(mal)), np.zeros(len(ben))]
    scores = np.r_[mal, ben]
    order = np.argsort(scores)
    rank = np.empty_like(order, dtype=float)
    rank[order] = np.arange(1, len(scores) + 1)
    raw = (rank[labels == 1].sum() - len(mal) * (len(mal) + 1) / 2) / (len(mal) * len(ben))
    return max(raw, 1 - raw)


def band(path):
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    last = max(int(r["round"]) for r in rows)
    cols = [c for c in rows[0] if c not in ("round", "client", "role")]
    mal, ben = [], []
    for r in rows:
        if int(r["round"]) != last:
            continue
        t = float(np.sqrt(sum(float(r[c]) ** 2 for c in cols)))
        (mal if r["role"] == "malicious" else ben).append(t)
    if not mal or not ben:
        return None
    mal, ben = np.array(mal), np.array(ben)
    return dict(norm_ratio=mal.mean() / ben.mean(), dispersion=mal.std(),
                auc=auc(mal, ben))


def main(root="results"):
    print("tag,asr,floor,delta,benign_loss,norm_ratio,dispersion,auc")
    for tag in sorted(os.listdir(root)):
        rj = os.path.join(root, tag, "results.json")
        if not os.path.exists(rj):
            continue
        rec = json.load(open(rj))["rounds"][-1]
        asr = rec.get("asr")
        floor = rec.get("false_trigger_rate")
        delta = None if asr is None else asr - floor
        out = [tag, _f(asr), _f(floor), _f(delta), _f(rec.get("benign_loss"))]
        mf = os.path.join(root, tag, "module_features.csv")
        extra = band(mf) if os.path.exists(mf) else None
        if extra:
            out += [_f(extra["norm_ratio"]), _f(extra["dispersion"]), _f(extra["auc"])]
        else:
            out += ["", "", ""]
        print(",".join(out))


def _f(v):
    return "" if v is None else f"{v:.4f}"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
