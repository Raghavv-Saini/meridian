"""37-sample calibration harness.

Usage:
    python code/calibrate.py --mode accountant [--case case_01 ...] [--verbose]
    python code/calibrate.py --mode full        # stub until the Strategist pipeline lands (Task 9)

``--mode accountant`` costs $0: it runs the deterministic Accountant on every
sample request and diffs allocations, unallocated budget, and decision metrics
against ``dataset/sample_output.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from accountant import compute_decision_metrics, solve_allocation  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402

REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
SAMPLE_REQUESTS = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT = DATASET_DIR / "sample_output.csv"

_TOL = 0.011


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= _TOL
    except (TypeError, ValueError):
        return a == b


def load_expected(path: Path = SAMPLE_OUTPUT) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            expected[row["case_id"]] = {
                "allocations": json.loads(row["allocations_json"] or "[]"),
                "unallocated": float(row["unallocated_budget_usd"]),
                "metrics": json.loads(row["decision_metrics_json"] or "[]"),
            }
    return expected


def _alloc_map(allocs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for a in allocs:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        out[key] = out.get(key, 0.0) + float(a["allocation_usd"])
    return out


def diff_case(
    case_id: str, got_alloc: dict[str, Any], got_metrics: list[dict], exp: dict[str, Any]
) -> dict[str, list[str]]:
    diffs: dict[str, list[str]] = {"allocations": [], "unallocated": [], "metrics": []}

    ga, ea = _alloc_map(got_alloc["allocations"]), _alloc_map(exp["allocations"])
    for key in sorted(set(ga) | set(ea)):
        if not _close(ga.get(key), ea.get(key)):
            diffs["allocations"].append(f"{key[0]}@{key[1]}: got={ga.get(key)} expected={ea.get(key)}")
    if not _close(got_alloc["unallocated_budget_usd"], exp["unallocated"]):
        diffs["unallocated"].append(
            f"got={got_alloc['unallocated_budget_usd']} expected={exp['unallocated']}"
        )

    gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in got_metrics}
    em = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in exp["metrics"]}
    for key in sorted(set(em) - set(gm)):
        diffs["metrics"].append(f"{key[0]}@{key[1]}: missing from accountant output")
    for key in sorted(set(gm) - set(em)):
        diffs["metrics"].append(f"{key[0]}@{key[1]}: extra pair not in expected output")
    for key in sorted(set(em) & set(gm)):
        g, e = gm[key], em[key]
        for part, fields in (("primary", ("value", "status")), ("secondary", ("value", "status", "meets_limit"))):
            for f in fields:
                gv, ev = g[part].get(f), e[part].get(f)
                same = _close(gv, ev) if f == "value" else gv == ev
                if not same:
                    diffs["metrics"].append(f"{key[0]}@{key[1]} {part}.{f}: got={gv} expected={ev}")
    return diffs


def run_accountant(case_filter: list[str] | None, verbose: bool) -> int:
    store = EvidenceStore(DATASET_DIR)
    requests = store.load_requests(SAMPLE_REQUESTS)
    expected = load_expected()
    if case_filter:
        requests = [r for r in requests if r["case_id"] in set(case_filter)]

    totals = {"allocations": 0, "unallocated": 0, "metrics": 0, "all": 0}
    failing: list[str] = []
    for req in requests:
        cid = req["case_id"]
        if cid not in expected:
            print(f"{cid}: no expected row, skipped")
            continue
        raw = store.get_case_raw_evidence(req)
        metrics = compute_decision_metrics(req, raw)
        alloc = solve_allocation(req, metrics, raw)
        diffs = diff_case(cid, alloc, metrics, expected[cid])
        ok_all = True
        for part in ("allocations", "unallocated", "metrics"):
            if not diffs[part]:
                totals[part] += 1
            else:
                ok_all = False
        if ok_all:
            totals["all"] += 1
            if verbose:
                print(f"PASS {cid}")
        else:
            failing.append(cid)
            print(f"FAIL {cid} ({req['objective']}, budget={req['budget_usd']:g})")
            for part in ("allocations", "unallocated", "metrics"):
                for line in diffs[part]:
                    print(f"   [{part}] {line}")
            if verbose:
                print(f"   got allocations: {json.dumps(alloc['allocations'])}")
                print(f"   cap notes: {json.dumps(alloc['cap_notes'])}")

    n = len([r for r in requests if r["case_id"] in expected])
    print()
    print(f"allocations match: {totals['allocations']}/{n}")
    print(f"unallocated match: {totals['unallocated']}/{n}")
    print(f"metrics match:     {totals['metrics']}/{n}")
    print(f"FULL CASE MATCH:   {totals['all']}/{n}")
    if failing:
        print("failing cases: " + ", ".join(failing))
    store.close()
    return 0 if totals["all"] == n else 1


def run_full(_case_filter: list[str] | None, _verbose: bool) -> int:
    print(
        "--mode full is a stub: end-to-end Strategist scoring against sample_output.csv "
        "is implemented in Task 9 once code/agent.py exists. Use --mode accountant for "
        "the $0 deterministic calibration."
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["accountant", "full"], default="accountant")
    parser.add_argument("--case", action="append", help="limit to one or more case_ids")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "accountant":
        return run_accountant(args.case, args.verbose)
    return run_full(args.case, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
