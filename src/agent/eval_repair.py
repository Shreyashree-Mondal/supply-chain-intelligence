"""Measure first-try vs after-repair results on 100 generated cases.

    python -m src.agent.eval_repair --limit 5     # try a few first
    python -m src.agent.eval_repair               # all 100; rerun to resume
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from src.agent.repair import build_graph, run
from src.agent.verify import Z_95, numbers

OUT = Path("reports/repair_eval.jsonl")


def make_cases(n: int = 100, seed: int = 7) -> list[dict]:
    r, cases = random.Random(seed), []
    for i in range(n):
        d, L, sd = r.randint(20, 200), r.randint(2, 14), r.randint(3, 30)
        S, H, m = r.choice([25, 50, 80, 120]), r.choice([2, 3, 4, 5]), r.randint(200, 2000)
        ss = round(Z_95 * sd * math.sqrt(L), 2)
        kind = i % 4
        if kind == 0:
            q = f"Monthly demand is {m} units, order cost is {S} and holding cost is {H} per unit per year. What is the EOQ?"
            expected = math.sqrt(2 * m * 12 * S / H)
        elif kind == 1:
            q = f"Daily demand std dev is {sd} units and lead time is {L} days. What safety stock is needed for a 95% service level?"
            expected = ss
        elif kind == 2:
            q = f"Average daily demand is {d}, lead time is {L} days, daily demand std dev is {sd}, service level 95%. What is the reorder point?"
            expected = d * L + ss
        else:
            w = r.randint(1, 4)
            ss_w = round(Z_95 * sd * math.sqrt(w * 7), 2)
            q = f"Lead time is {w} weeks, average daily demand is {d}, daily demand std dev is {sd}, service level 95%. What is the reorder point?"
            expected = d * w * 7 + ss_w
        cases.append({"id": i, "question": q, "expected": round(expected, 2)})
    return cases


def correct(answer: str, expected: float) -> bool:
    return any(abs(x - expected) <= 0.51 or x == -(-expected // 1) for x in numbers(answer))


def summarise(rows: list[dict]) -> str:
    n = len(rows)
    pct = lambda k: f"{100 * sum(r[k] for r in rows) / n:.1f}%"
    return (f"cases: {n}\n"
            f"passed rules    first try {pct('first_pass')}  after repair {pct('final_pass')}\n"
            f"correct answer  first try {pct('first_correct')}  after repair {pct('final_correct')}\n"
            f"average retries {sum(r['retries'] for r in rows) / n:.2f}\n"
            f"sent to human   {sum(not r['final_pass'] for r in rows)}")


def evaluate(graph, cases: list[dict], out: Path = OUT) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    done = {r["id"] for r in rows}
    for c in cases:
        if c["id"] in done:
            continue
        for attempt in range(4):
            try:
                s = run(graph, c["question"])
                break
            except Exception as e:  # rate limit or a malformed tool call
                print(f"case {c['id']} error: {str(e)[:150]}")
                time.sleep(20 * (attempt + 1))
        else:
            print(f"case {c['id']} skipped; rerun later")
            continue
        replies = [m for m in s["messages"] if m.type == "ai" and not m.tool_calls]
        row = {**c, "first_pass": not s["history"][0], "final_pass": s["status"] == "passed",
               "first_correct": correct(str(replies[0].content), c["expected"]),
               "final_correct": correct(str(replies[-1].content), c["expected"]),
               "retries": len(s["history"]) - 1, "problems": s["history"]}
        rows.append(row)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"case {c['id']}: {s['status']}, retries {row['retries']}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    from src.agent.agent import assistant, tools  # creates the Groq client; needs GROQ_API_KEY
    rows = evaluate(build_graph(assistant, tools), make_cases()[: args.limit])
    if rows:
        print(summarise(rows))
