"""The vector store never throws data away by itself, and the knowledge graph
is read from the file the ingestion worker writes."""
import os
from types import SimpleNamespace

import networkx as nx
import pytest

from app.core.config import settings
from app.services.knowledge_graph_service import KnowledgeGraphService
from app.services.vector_store import EmbeddingModelChanged, VectorStore


@pytest.mark.parametrize("stored,ok", [([[0.0] * 1024], True), ([], True), ([[0.0] * 384], False)])
def test_vectors_of_another_size_are_refused(stored, ok):
    vs = VectorStore(1)
    vs._collection = SimpleNamespace(get=lambda **kw: {"embeddings": stored})
    if ok:
        vs.check_dimension(1024)
    else:
        with pytest.raises(EmbeddingModelChanged, match="Nothing was deleted"):
            vs.check_dimension(1024)


def _write(workspace_id: int, *edges):
    graph = nx.Graph()
    for a, b in edges:
        graph.add_node(a, entity_type="Person", description=f"about {a}")
        graph.add_node(b, entity_type="Place", description=f"about {b}")
        graph.add_edge(a, b, description=f"{a} lives in {b}", weight=2.0)
    folder = settings.BASE_DIR / "data" / "lightrag" / f"kb_{workspace_id}"
    folder.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, folder / "new")
    os.replace(folder / "new", folder / "graph_chunk_entity_relation.graphml")


async def test_the_graph_is_read_per_workspace_and_again_after_a_change(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    one, two = KnowledgeGraphService(1), KnowledgeGraphService(2)
    assert await one.get_entities() == [] and await one.get_relevant_context("anna") == ""

    _write(1, ("Anna", "Paris"))
    _write(2, ("Bert", "Rome"))
    assert {e["name"] for e in await one.get_entities()} == {"Anna", "Paris"}
    assert {e["name"] for e in await two.get_entities()} == {"Bert", "Rome"}
    assert "Anna lives in Paris" in await one.get_relevant_context("where is Anna?")

    _write(1, ("Anna", "Paris"), ("Carl", "Paris"))
    paris = (await one.get_entities())[0]
    assert (paris["name"], paris["degree"], paris["entity_type"]) == ("Paris", 2, "Place")
    assert (await one.get_analytics())["relationship_count"] == 2
    assert [{r["source"], r["target"]} for r in await one.get_relationships("carl")] == [{"Carl", "Paris"}]

    one.delete_project_data()
    assert await one.get_entities() == []


async def test_graph_picture_shows_the_nearest_and_best_connected(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "BASE_DIR", tmp_path)
    _write(1, ("a", "hub"), ("b", "hub"), ("c", "hub"), ("c", "far"), ("far", "farther"))
    kg = KnowledgeGraphService(1)

    async def names(**kw):
        g = await kg.get_graph_data(**kw)
        return {n["id"] for n in g["nodes"]}, g["is_truncated"]

    assert await names() == ({"a", "b", "c", "hub", "far", "farther"}, False)
    assert await names(max_nodes=1) == ({"hub"}, True)
    assert await names(center_entity="far", max_depth=1) == ({"far", "c", "farther"}, False)
    assert await names(center_entity="nobody") == (set(), False)
    (edge,) = (await kg.get_graph_data(center_entity="a", max_depth=1))["edges"]
    assert {edge["source"], edge["target"]} == {"a", "hub"}
    assert (edge["label"], edge["weight"]) == ("a lives in hub", 2.0)
