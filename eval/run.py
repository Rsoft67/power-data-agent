"""Evaluation on annotated questions: python -m eval.run --set test

The expected figures come from reference SQL queries written by hand, so scoring needs no second model.
"""

import argparse
import json
import math
import time
from pathlib import Path

from agent.core import Result, run, same
from agent.database import Database
from agent.llm import ChatModel, ModelError

HERE = Path(__file__).parent
MAX_VALUES = 6  # an answer listing every figure it has seen is not an answer


def gold(q: dict, db: Database) -> list:
    return db.query(q["gold_sql"])["rows"][0] if "gold_sql" in q else []


def correct(q: dict, r: Result, expected: list) -> bool:
    if q["kind"] == "unanswerable":
        return r.status == "unanswerable"
    if r.status == "unanswerable" or r.status == "no_answer" or len(r.values) > MAX_VALUES:
        return False
    if q["kind"] == "text":
        return any(a.lower() in r.answer.lower() for a in q.get("accept", []) + [str(expected[0])])
    return all(any(same(v, e) or math.isclose(v, e, rel_tol=0.001) for v in r.values) for e in expected)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    a = ap.parse_args()
    db, model, rows = Database(), ChatModel(), []
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    for q in (q for q in questions if q["set"] == a.set):
        start, expected = time.perf_counter(), gold(q, db)
        try:
            r = run(q["question"], model, db)
        except ModelError as e:
            raise SystemExit(f"Stopped at {q['id']}: {e}") from e  # never report a partial score
        ok = correct(q, r, expected)
        rows.append({"id": q["id"], "kind": q["kind"], "question": q["question"], "expected": expected, "correct": ok,
                     "status": r.status, "answer": r.answer, "values": r.values,
                     "seconds": round(time.perf_counter() - start, 1), "steps": r.steps})
        print("ok   " if ok else "WRONG", q["id"], f"[{r.status}]", "expected", expected, "|", r.answer, flush=True)
        if not ok:
            for s in r.steps:
                print("        ", s["tool"], s["arguments"][:400], "->", json.dumps(s["result"])[:200], flush=True)
    kinds = {k: [x["correct"] for x in rows if x["kind"] == k] for k in ("numbers", "text", "unanswerable")}
    confident = [x for x in rows if x["status"] == "answered"]
    result = {
        "model": model.model, "set": a.set, "questions": len(rows), "correct": sum(x["correct"] for x in rows),
        "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()},
        "answers_given_as_verified": len(confident),
        "wrong_among_verified": sum(not x["correct"] for x in confident),
        "model_calls": model.calls, "tokens": model.tokens,
        "median_seconds": sorted(x["seconds"] for x in rows)[len(rows) // 2],
    }
    out = HERE.parent / "reports"
    out.mkdir(exist_ok=True)
    name = f"{a.set}_{model.model.replace(':', '-').replace('/', '-')}.json"
    (out / name).write_text(json.dumps({**result, "details": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("RESULT", json.dumps(result))


if __name__ == "__main__":
    main()
