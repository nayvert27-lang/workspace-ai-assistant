"""Сборка графа LangGraph.

guardrail -+-> block
           +-> tool_action
           +-> chat
           +-> retrieve -> grade -+-> generate
                  ^               +-> rewrite (один раз) -> retrieve
                  |               +-> abstain
"""

from langgraph.graph import END, START, StateGraph

from swa.agent.nodes import Nodes
from swa.agent.state import AgentState

MAX_REWRITES = 1


def route_intent(state: AgentState) -> str:
    if state["blocked"]:
        return "block"
    return {"calendar_action": "tool_action", "rag_qa": "retrieve"}.get(state["intent"], "chat")


def route_grade(state: AgentState) -> str:
    if state["hits"]:
        return "generate"
    return "rewrite" if state["rewrites"] < MAX_REWRITES else "abstain"


def build_graph(nodes: Nodes):
    graph = StateGraph(AgentState)
    for name, node in {
        "guardrail": nodes.guard, "block": nodes.block, "tool_action": nodes.act,
        "chat": nodes.chat, "retrieve": nodes.retrieve, "grade": nodes.grade,
        "rewrite": nodes.rewrite, "generate": nodes.generate, "abstain": nodes.abstain,
    }.items():
        graph.add_node(name, node)
    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_intent,
                                ["block", "tool_action", "chat", "retrieve"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route_grade, ["generate", "rewrite", "abstain"])
    graph.add_edge("rewrite", "retrieve")
    for terminal in ("block", "tool_action", "chat", "generate", "abstain"):
        graph.add_edge(terminal, END)
    return graph.compile()
