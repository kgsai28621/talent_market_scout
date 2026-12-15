"""Graph construction check; skipped when optional runtime packages are not installed."""

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_ollama")

from talent_market_scout.config import Settings
from talent_market_scout.graph import build_graph


def test_graph_compiles_with_required_nodes():
    graph = build_graph(Settings(demo_mode=True))
    try:
        node_names = set(graph.get_graph().nodes)
        required = {
            "assess_intake", "clarify_request", "plan_search", "fetch_agent",
            "search_tools", "collect_tool_results", "assess_sufficiency",
            "broaden_search", "prepare_analysis", "analyze_batch", "merge_analysis",
        }
        assert required.issubset(node_names)
    finally:
        client = getattr(graph, "_scout_jobs_client", None)
        if client:
            client.close()
