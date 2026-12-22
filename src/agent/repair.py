"""Verify-and-repair graph: assistant -> tools -> verify, with up to MAX_REPAIRS retries."""
from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.verify import check

MAX_REPAIRS = 3


class State(MessagesState):
    question: str
    history: list  # problems found on each attempt
    status: str    # "passed", "retry" or "needs_human"


def build_graph(assistant, tools):
    def verify(state: State):
        problems = check(state["question"], state["messages"])
        history = state.get("history", []) + [problems]
        if not problems:
            return {"history": history, "status": "passed"}
        if len(history) > MAX_REPAIRS:
            return {"history": history, "status": "needs_human"}
        feedback = "A check failed. Fix these and answer again:\n- " + "\n- ".join(problems)
        return {"history": history, "status": "retry", "messages": [HumanMessage(feedback)]}

    b = StateGraph(State)
    b.add_node("assistant", assistant)
    b.add_node("tools", ToolNode(tools))
    b.add_node("verify", verify)
    b.add_edge(START, "assistant")
    b.add_conditional_edges("assistant", lambda s: "tools" if s["messages"][-1].tool_calls else "verify")
    b.add_edge("tools", "assistant")
    b.add_conditional_edges("verify", lambda s: "assistant" if s["status"] == "retry" else END)
    return b.compile()


def run(graph, question: str) -> dict:
    return graph.invoke({"messages": [("user", question)], "question": question, "history": []},
                        {"recursion_limit": 40})
