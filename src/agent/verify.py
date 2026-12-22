"""Hard rules for one agent run. No LLM and no ground truth: only the question and the agent's own messages.
An empty list means the run passed; otherwise each string is a reason to send back to the agent."""
from __future__ import annotations

import re

Z_95 = 1.65
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _NUM.findall(text)]


def required_tools(question: str) -> list[str]:
    q = question.lower()
    if "reorder point" in q:
        return ["safety_stock", "reorder_point"] if "service level" in q else ["reorder_point"]
    if "eoq" in q or "economic order quantity" in q:
        return ["economic_order_quantity"]
    if "safety stock" in q:
        return ["safety_stock"]
    return []


def tool_runs(messages: list) -> dict:
    """Latest (args, result) for each tool."""
    results = {m.tool_call_id: m.content for m in messages if m.type == "tool"}
    runs = {}
    for m in messages:
        if m.type != "ai":
            continue
        for tc in m.tool_calls:
            try:
                runs[tc["name"]] = (tc["args"], float(results[tc["id"]]))
            except (KeyError, TypeError, ValueError):
                pass
    return runs


def check(question: str, messages: list) -> list[str]:
    runs, problems = tool_runs(messages), []
    for name in required_tools(question):
        if name not in runs:
            problems.append(f"You must call the {name} tool.")

    given = set(numbers(question))
    if "week" in question.lower():
        given |= {n * 7 for n in given}
    if "month" in question.lower():
        given |= {n * 12 for n in given}
    derived = {result for _, result in runs.values()} | {Z_95}

    for name, (args, result) in runs.items():
        if result < 0:
            problems.append(f"{name} returned a negative value; check its inputs.")
        for key, value in args.items():
            if not any(abs(float(value) - g) < 0.01 for g in given | derived):
                problems.append(f"{name}: {key}={value} does not come from the question or a tool result.")

    if "safety_stock" in runs and "95%" in question:
        if abs(float(runs["safety_stock"][0].get("z_score", 0)) - Z_95) > 0.001:
            problems.append(f"Use z_score={Z_95} for a 95% service level.")
    if "safety_stock" in runs and "reorder_point" in runs:
        used = float(runs["reorder_point"][0].get("safety_stock_units", -1))
        if abs(used - runs["safety_stock"][1]) > 0.01:
            problems.append("reorder_point must use the result of the safety_stock tool.")

    month = re.search(r"monthly demand(?: is| of)?\s*(\d[\d,]*)", question, re.I)
    if month and "economic_order_quantity" in runs:
        need = 12 * float(month.group(1).replace(",", ""))
        if abs(float(runs["economic_order_quantity"][0].get("annual_demand", 0)) - need) > 0.01:
            problems.append(f"The question gives monthly demand, so annual_demand must be {need:g}. Call the tool again with it.")
    week = re.search(r"lead time(?: is| of)?\s*(\d+)\s*weeks?", question, re.I)
    if week:
        for name in ("safety_stock", "reorder_point"):
            if name in runs and abs(float(runs[name][0].get("lead_time_days", 0)) - 7 * int(week.group(1))) > 0.01:
                problems.append(f"{name}: the lead time is in weeks, so lead_time_days must be weeks x 7.")

    wanted = required_tools(question)
    if wanted and wanted[-1] in runs:
        final, stated = runs[wanted[-1]][1], numbers(str(messages[-1].content))
        if not any(abs(final - s) <= 1 for s in stated):
            problems.append(f"Your answer must state the {wanted[-1]} result, {final}.")
    return problems
