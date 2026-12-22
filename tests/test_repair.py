"""Verify-and-repair tests with a scripted fake model: no Groq key, no network."""
import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from src.agent.eval_repair import evaluate, make_cases
from src.agent.repair import MAX_REPAIRS, build_graph, run

Q = "Annual demand is 12000, order cost 50, holding cost 2. What is the EOQ?"


@tool
def economic_order_quantity(annual_demand: float, order_cost: float, holding_cost_per_unit: float) -> float:
    """EOQ."""
    return round((2 * annual_demand * order_cost / holding_cost_per_unit) ** 0.5, 2)


def scripted(replies):
    it = iter(replies)
    return lambda state: {"messages": [next(it)]}


def call(i):
    args = {"annual_demand": 12000, "order_cost": 50, "holding_cost_per_unit": 2}
    return AIMessage("", tool_calls=[{"id": i, "name": "economic_order_quantity", "args": args}])


def test_repairs_a_skipped_tool():
    g = build_graph(scripted([AIMessage("About 500."), call("a"), AIMessage("EOQ is 774.6 units.")]),
                    [economic_order_quantity])
    s = run(g, Q)
    assert s["status"] == "passed" and len(s["history"]) == 2


def test_gives_up_after_max_repairs():
    g = build_graph(scripted([AIMessage("About 500.") for _ in range(MAX_REPAIRS + 1)]), [economic_order_quantity])
    s = run(g, Q)
    assert s["status"] == "needs_human" and len(s["history"]) == MAX_REPAIRS + 1


def test_catches_wrong_final_number():
    g = build_graph(scripted([call("a"), AIMessage("EOQ is 500."), AIMessage("EOQ is 774.6.")]),
                    [economic_order_quantity])
    assert run(g, Q)["status"] == "passed"


def test_evaluate_records_first_and_final(tmp_path):
    g = build_graph(scripted([AIMessage("About 500."), call("a"), AIMessage("EOQ is 774.6.")]),
                    [economic_order_quantity])
    rows = evaluate(g, [{"id": 0, "question": Q, "expected": 774.6}], tmp_path / "r.jsonl")
    assert (rows[0]["first_correct"], rows[0]["final_correct"], rows[0]["retries"]) == (False, True, 1)
    assert len(make_cases()) == 100
