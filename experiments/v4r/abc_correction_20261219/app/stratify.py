"""Descriptive summaries only. Scores do not change admission or stopping."""

from collections import Counter
from pathlib import Path
from .contract import check, read

P = read(Path(__file__).resolve().parents[1] / "inputs/run_protocol.json")


def scores(rows, cases):
    table = {x["case_id"]: x["support_band"] for x in cases}
    check(
        len(rows) == len(table) == len(cases) and set(table) == {r["case_id"] for r in rows},
        "incomplete or duplicate observations",
    )
    totals = Counter(table.values())
    check(
        [totals[k] for k in "ABC"] == [len(rows) * j // 10 for j in (5, 3, 2)], "unexpected layer mix"
    )
    bands = {}
    for k in "ABC":
        group = [r for r in rows if table[r["case_id"]] == k]
        hits = sum(r["hit"] for r in group)
        bands[k] = dict(
            n=len(group),
            hits=hits,
            rate=hits / len(group),
            categories=dict(Counter(r["failure_category"] for r in group)),
        )
    hits = sum(v["hits"] for v in bands.values())
    return dict(
        n=len(rows),
        hits=hits,
        bands=bands,
        stratified=hits / len(rows),
        window=sum(bands[k]["rate"] * (P["area_km_mps"][k] / 960000) for k in "ABC"),
    )
