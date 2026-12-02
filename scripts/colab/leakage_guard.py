import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def _norm(s: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", s.lower())).strip()


def _fivegrams(norm_s: str) -> frozenset[tuple[str, ...]]:
    toks = norm_s.split()
    if len(toks) < 5:
        return frozenset()
    return frozenset(tuple(toks[i : i + 5]) for i in range(len(toks) - 4))


class LeakageGuard:
    def __init__(self, blind_suite_path: str | Path, jaccard_thresh: float = 0.25):
        self.jaccard_thresh = jaccard_thresh
        self.exact: set[str] = set()
        self.blind_grams: list[frozenset[tuple[str, ...]]] = []
        self.inv: dict[tuple[str, ...], list[int]] = defaultdict(list)

        with open(blind_suite_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("modality") != "text":
                    continue
                for field in ("input",):
                    txt = row.get(field)
                    if not isinstance(txt, str) or not txt.strip():
                        continue
                    n = _norm(txt)
                    if not n:
                        continue
                    self.exact.add(n)
                    g = _fivegrams(n)
                    if g:
                        idx = len(self.blind_grams)
                        self.blind_grams.append(g)
                        for ng in g:
                            self.inv[ng].append(idx)

    def check_one(self, text: str) -> tuple[bool, float]:
        n = _norm(text)
        if not n:
            return False, 1.0
        if n in self.exact:
            return False, 1.0
        g = _fivegrams(n)
        if not g:
            return True, 0.0
        counts: dict[int, int] = defaultdict(int)
        for ng in g:
            for idx in self.inv.get(ng, ()):
                counts[idx] += 1
        max_j = 0.0
        lg = len(g)
        for idx, inter in counts.items():
            j = inter / (lg + len(self.blind_grams[idx]) - inter)
            if j > max_j:
                max_j = j
                if j >= self.jaccard_thresh:
                    return False, j
        return True, max_j

    def filter_texts(self, texts: list[str]) -> tuple[list[int], list[dict]]:
        kept = []
        rejected = []
        for i, t in enumerate(texts):
            ok, j = self.check_one(t)
            if ok:
                kept.append(i)
            else:
                rejected.append({"idx": i, "jaccard": round(j, 4)})
        return kept, rejected


def check_leakage(texts: list[str], blind_suite_path: str | Path, jaccard_thresh: float = 0.25):
    guard = LeakageGuard(blind_suite_path, jaccard_thresh=jaccard_thresh)
    return guard.filter_texts(texts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", required=True)
    ap.add_argument("--check", required=True, help="JSONL file with 'text' or 'input' field")
    ap.add_argument("--thresh", type=float, default=0.25)
    args = ap.parse_args()

    guard = LeakageGuard(args.blind, jaccard_thresh=args.thresh)
    total = 0
    leaked = 0
    with open(args.check, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            txt = row.get("text") or row.get("input") or ""
            total += 1
            ok, j = guard.check_one(txt)
            if not ok:
                leaked += 1
    print(f"checked={total} leaked={leaked} clean={total - leaked}")
    assert leaked == 0, f"leakage detected: {leaked}/{total}"
