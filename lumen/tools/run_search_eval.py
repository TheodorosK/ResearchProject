"""Evaluate Lumen's search (roadmap milestone 4).

    python tools/run_search_eval.py                       # parser slot accuracy, by category
    python tools/run_search_eval.py --library             # + ranking on your library (cases with "expected")
    python tools/run_search_eval.py --library --sweep     # + try other weights and cut-offs

Cases live in tests/evals/search_eval_cases.json. Add "expected": ["IMG_0001.jpg", ...] to a case to
rank it on your own photos; --library runs in-process against LUMEN_HOME (default ~/.lumen), read-only.
Metrics: parser slot accuracy; MRR and NDCG@5 of the expected photos; tier precision (share of
Spot on / Strong results that are expected photos) and recall (share of expected photos that are
Spot on / Strong).
"""
import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CASES = ROOT / "tests" / "evals" / "search_eval_cases.json"


def parser_accuracy(cases):
    from lumen import intent

    per = defaultdict(lambda: [0, 0])
    misses = []
    for c in cases:
        got = intent.parse(c["q"].split(" -")[0])
        for slot, want in c["slots"].items():
            ok = got[slot] == want
            per[c["category"]][0] += ok
            per[c["category"]][1] += 1
            if not ok:
                misses.append((c["q"], slot, got[slot], want))
    return per, misses


def rank_metrics(cases):
    from lumen import search
    import os

    rows = []
    for c in cases:
        if not c.get("expected"):
            continue
        want = {e.lower() for e in c["expected"]}
        hits = search.text_search(c["q"], limit=1000)
        names = {r["id"]: os.path.basename(r["path"]).lower() for r in search.db.q(
            f"SELECT id, path FROM photos WHERE id IN ({','.join(str(h['id']) for h in hits) or '0'})")}
        rel = [names.get(h["id"]) in want for h in hits]
        first = next((k for k, r in enumerate(rel) if r), None)
        dcg = sum(1 / math.log2(k + 2) for k, r in enumerate(rel[:5]) if r)
        ideal = sum(1 / math.log2(k + 2) for k in range(min(5, len(want))))
        strong = [r for h, r in zip(hits, rel) if h["tier"] != "maybe"]
        rows.append({"category": c["category"], "q": c["q"], "mrr": 1 / (first + 1) if first is not None else 0.0,
                     "ndcg5": dcg / ideal if ideal else 0.0,
                     "tier_precision": sum(strong) / len(strong) if strong else None,
                     "tier_recall": sum(strong) / len(want)})
    return rows


def summarise(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    out = {}
    for cat, rs in by.items():
        prec = [r["tier_precision"] for r in rs if r["tier_precision"] is not None]
        out[cat] = {"n": len(rs), "mrr": sum(r["mrr"] for r in rs) / len(rs), "ndcg5": sum(r["ndcg5"] for r in rs) / len(rs),
                    "tier_precision": sum(prec) / len(prec) if prec else None,
                    "tier_recall": sum(r["tier_recall"] for r in rs) / len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--cases", default=str(CASES))
    a = ap.parse_args()
    cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))["cases"]
    per, misses = parser_accuracy(cases)
    print("Parser slot accuracy")
    for cat, (ok, n) in sorted(per.items()):
        print(f"  {cat:24} {ok}/{n}  {ok / n * 100:5.1f}%")
    for q, slot, got, want in misses:
        print(f"    miss: {q!r} {slot}: got {got!r}, want {want!r}")
    if not a.library:
        return
    from lumen import db, embedder, search
    from lumen.vectors import index

    db.init()
    index.load(embedder.get().key)
    rows = rank_metrics(cases)
    if not rows:
        print("\nNo case has 'expected' photos yet: add file names of your photos to rank them.")
        return

    def show(title, s):
        print(f"\n{title}")
        for cat, m in sorted(s.items()):
            tp = "  -  " if m["tier_precision"] is None else f"{m['tier_precision'] * 100:4.0f}%"
            print(f"  {cat:24} n={m['n']:2d}  MRR {m['mrr']:.3f}  NDCG@5 {m['ndcg5']:.3f}  tier precision {tp}  recall {m['tier_recall'] * 100:4.0f}%")

    show("Ranking on your library", summarise(rows))
    if a.sweep:
        print("\nSweep (mean MRR over all cases with expected photos)")
        base = (search.SLOT_WEIGHT, search.FEELING_MIX, search.PROTOTYPE_MIX, search.PART_SPOT_ON)
        results = []
        for sw, fm, pm, ps in itertools.product((0.0, 0.15, 0.3), (0.4, 0.6, 0.8), (0.3, 0.5, 0.7), (1.0, 1.5, 2.0)):
            search.SLOT_WEIGHT, search.FEELING_MIX, search.PROTOTYPE_MIX, search.PART_SPOT_ON = sw, fm, pm, ps
            rs = rank_metrics(cases)
            results.append((sum(r["mrr"] for r in rs) / len(rs), sw, fm, pm, ps))
        search.SLOT_WEIGHT, search.FEELING_MIX, search.PROTOTYPE_MIX, search.PART_SPOT_ON = base
        for mrr, sw, fm, pm, ps in sorted(results, reverse=True)[:8]:
            mark = "  (current)" if (sw, fm, pm, ps) == base else ""
            print(f"  MRR {mrr:.3f}  slot {sw}  feeling mix {fm}  prototype mix {pm}  spot-on part {ps}{mark}")


if __name__ == "__main__":
    main()
