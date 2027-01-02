"""
Knowledge Graph Service
========================

Per-workspace Knowledge Graph using LightRAG with configurable LLM + embeddings.
File-based storage (NetworkX graph + NanoVectorDB) — no extra Docker services.

Usage:
    kg = KnowledgeGraphService(workspace_id=1)
    await kg.ingest(document_id, "markdown text from document...")
    entities = await kg.get_entities()

LightRAG keeps one folder's data in process-wide memory, so a process can have
one workspace open at a time. Writing therefore opens it, saves and closes it
again, one document at a time. Reading never opens LightRAG: it reads the graph
file, which is replaced in one step, so it also sees what another process (the
ingestion worker) wrote.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np

from app.core.config import settings
from app.services.llm import get_embedding_provider, get_llm_provider
from app.services.llm.types import LLMMessage

logger = logging.getLogger(__name__)

_ID = "document-"  # + id: a document's key in LightRAG
_write_lock = asyncio.Lock()
# graph file -> ((mtime, size), graph); graphs are only read, never changed
_graphs: dict[str, tuple[tuple[int, int], nx.Graph]] = {}


def _load_graph(path: Path) -> nx.Graph:
    try:
        st = path.stat()
    except FileNotFoundError:
        _graphs.pop(str(path), None)
        return nx.Graph()
    version = (st.st_mtime_ns, st.st_size)
    hit = _graphs.get(str(path))
    if hit is None or hit[0] != version:
        if len(_graphs) >= 16:
            _graphs.pop(next(iter(_graphs)), None)
        hit = _graphs[str(path)] = (version, nx.read_graphml(path))
    return hit[1]


def _nodes(graph: nx.Graph) -> list[dict]:
    return [{**data, "id": node} for node, data in graph.nodes(data=True)]


def _edges(graph: nx.Graph) -> list[dict]:
    return [{**data, "source": a, "target": b} for a, b, data in graph.edges(data=True)]


# ---------------------------------------------------------------------------
# Provider-based adapters for LightRAG
# ---------------------------------------------------------------------------

async def _kg_llm_complete(
    prompt: str,
    system_prompt: Optional[str] = None,
    history_messages: Optional[list] = None,
    keyword_extraction: bool = False,
    **kwargs,
) -> str:
    """LightRAG-compatible LLM function using the configured provider."""
    provider = get_llm_provider()

    messages: list[LLMMessage] = []

    if system_prompt:
        messages.append(LLMMessage(role="system", content=system_prompt))

    if history_messages:
        for msg in history_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            messages.append(LLMMessage(role=role, content=content))

    messages.append(LLMMessage(role="user", content=prompt))

    text = await provider.acomplete(messages, temperature=0.0, max_tokens=4096)
    if not text:  # the providers log the reason; without this the graph would have a silent gap
        raise RuntimeError("the language model gave no answer")
    return text


async def _kg_embed(texts: list[str]) -> np.ndarray:
    """LightRAG-compatible embedding function using the configured provider."""
    provider = get_embedding_provider()
    return await provider.embed(texts)


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------

class KnowledgeGraphService:
    """
    Per-workspace Knowledge Graph service backed by LightRAG.

    Storage: file-based (NetworkX for graph, NanoVectorDB for vectors).
    Each knowledge base gets its own working directory.
    """

    def __init__(
        self,
        workspace_id: int,
        kg_language: str | None = None,
        kg_entity_types: list[str] | None = None,
    ):
        self.workspace_id = workspace_id
        self.working_dir = str(
            settings.BASE_DIR / "data" / "lightrag" / f"kb_{workspace_id}"
        )
        # Per-workspace overrides (fallback to global settings)
        self.kg_language = kg_language or settings.SMARTRAG_KG_LANGUAGE
        self.kg_entity_types = kg_entity_types or settings.SMARTRAG_KG_ENTITY_TYPES

    async def _graph(self) -> nx.Graph:
        path = Path(self.working_dir) / "graph_chunk_entity_relation.graphml"
        return await asyncio.to_thread(_load_graph, path)

    async def _open(self):
        """A LightRAG on this workspace's folder. Hold ``_write_lock``, and
        finalize it before the lock is released."""
        from lightrag import LightRAG
        from lightrag.utils import wrap_embedding_func_with_attrs
        from lightrag.kg.shared_storage import initialize_pipeline_status

        # it turns its own progress lines back on when it is imported
        logging.getLogger("lightrag").setLevel(logging.WARNING)

        os.makedirs(self.working_dir, exist_ok=True)

        # Dynamic embedding dimension from the configured provider
        emb_provider = get_embedding_provider()
        embedding_dim = emb_provider.get_dimension()

        dim_marker = Path(self.working_dir) / ".embedding_dim"
        if dim_marker.exists() and (prev_dim := int(dim_marker.read_text().strip())) != embedding_dim:
            raise ValueError(
                f"the KG embedding model changed (dimension {prev_dim} -> {embedding_dim}): "
                "change the setting back, or run: python -m app.reindex")
        dim_marker.write_text(str(embedding_dim))

        @wrap_embedding_func_with_attrs(embedding_dim=embedding_dim, max_token_size=8192)
        async def embedding_func(texts: list[str]) -> np.ndarray:
            return await _kg_embed(texts)

        # Local CPU embedding of many entity descriptions can exceed
        # LightRAG's 60s default; only pass the knob if this version has it.
        import dataclasses
        extra_kwargs = {}
        if "default_embedding_timeout" in {f.name for f in dataclasses.fields(LightRAG)}:
            extra_kwargs["default_embedding_timeout"] = settings.SMARTRAG_KG_EMBEDDING_TIMEOUT

        rag = LightRAG(
            **extra_kwargs,
            working_dir=self.working_dir,
            llm_model_func=_kg_llm_complete,
            embedding_func=embedding_func,
            chunk_token_size=settings.SMARTRAG_KG_CHUNK_TOKEN_SIZE,
            enable_llm_cache=True,
            kv_storage="JsonKVStorage",
            vector_storage="NanoVectorDBStorage",
            graph_storage="NetworkXStorage",
            doc_status_storage="JsonDocStatusStorage",
            addon_params={
                "language": self.kg_language,
                "entity_types": self.kg_entity_types,
            },
        )

        await rag.initialize_storages()
        await initialize_pipeline_status()

        logger.info(
            f"LightRAG initialized for workspace {self.workspace_id} "
            f"(embedding_dim={embedding_dim})"
        )
        return rag

    def _records(self) -> dict:
        try:
            return json.loads((Path(self.working_dir) / "kv_store_doc_status.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    async def document_ids(self) -> set[int]:
        """Documents the graph was made from. Graphs made before documents had
        an id here ("doc-<hash>") need one `python -m app.reindex`."""
        records = await asyncio.to_thread(self._records)
        return {int(key.removeprefix(_ID)) for key in records if key.startswith(_ID)}

    async def remove_documents(self, document_ids: set[int]) -> None:
        """Remove documents, and the facts no other document supports."""
        async with _write_lock:
            records = await asyncio.to_thread(self._records)
            gone = {f"{_ID}{d}" for d in document_ids}
            # "dup-": only a note that a text was already there
            if all(key in gone or key.startswith("dup-") for key in records):
                self.delete_project_data()
                return
            rag = await self._open()
            try:
                for document_id in document_ids:
                    await self._remove(rag, document_id)
            finally:
                await rag.finalize_storages()
        logger.info("Removed document(s) %s from the knowledge graph of workspace %s",
                    sorted(document_ids), self.workspace_id)

    @staticmethod
    async def _remove(rag, document_id: int) -> None:
        # the cache holds the text the facts were taken from
        result = await rag.adelete_by_doc_id(f"{_ID}{document_id}", delete_llm_cache=True)
        if result.status not in ("success", "not_found"):
            raise RuntimeError(f"could not remove document {document_id}: {result.message}")

    async def ingest(self, document_id: int, markdown_content: str) -> None:
        """
        Ingest markdown content into the knowledge graph.
        LightRAG extracts entities and relationships automatically.
        """
        key = f"{_ID}{document_id}"
        if not markdown_content.strip():
            logger.warning(f"Empty content for workspace {self.workspace_id}, skipping KG ingest")
            return

        async with _write_lock:
            rag = await self._open()
            try:
                if await rag.doc_status.get_by_id(key):  # an earlier run
                    await self._remove(rag, document_id)
                await rag.ainsert(markdown_content, ids=[key])
                # LightRAG does not raise when a document fails
                record = await rag.doc_status.get_by_id(key)
                if record is None:
                    logger.info("Document %s has the same text as another one in the graph", document_id)
                elif str(getattr(record["status"], "value", record["status"])) != "processed":
                    raise RuntimeError(record.get("error_msg") or f"stopped as {record['status']}")
            finally:
                await rag.finalize_storages()
        logger.info(f"KG ingested {len(markdown_content)} chars for workspace {self.workspace_id}")

        if not (await self._graph()).number_of_nodes():
            logger.warning(
                f"KG extraction produced 0 entities for workspace {self.workspace_id}. "
                f"Model '{settings.active_llm_model}' may not support LightRAG's entity extraction format. "
                f"Consider using a larger model (e.g. qwen3:14b, gemma3:12b) for KG."
            )

    def delete_project_data(self) -> None:
        """Delete all KG data for this knowledge base."""
        path = Path(self.working_dir)
        if path.exists():
            shutil.rmtree(path)
            logger.info(f"Deleted KG data for workspace {self.workspace_id}")

    # ------------------------------------------------------------------
    # Knowledge Graph exploration (Phase 9)
    # ------------------------------------------------------------------

    async def get_entities(
        self,
        search: str | None = None,
        entity_type: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict]:
        """
        List all entities in the knowledge graph.

        Returns list of dicts with: name, entity_type, description, degree.
        """
        try:
            graph = await self._graph()
            all_nodes = _nodes(graph)
        except Exception as e:
            logger.error(f"Failed to get KG nodes for workspace {self.workspace_id}: {e}")
            return []

        entities = []
        for node in all_nodes:
            node_id = node.get("id", "")
            etype = node.get("entity_type", "Unknown")
            desc = node.get("description", "")

            # Filters
            if entity_type and etype.lower() != entity_type.lower():
                continue
            if search and search.lower() not in node_id.lower():
                continue

            # Get degree (number of relationships)
            degree = graph.degree(node_id)

            entities.append({
                "name": node_id,
                "entity_type": etype,
                "description": desc,
                "degree": degree,
            })

        # Sort by degree descending
        entities.sort(key=lambda e: e["degree"], reverse=True)

        return entities[offset:offset + limit]

    async def get_relationships(
        self,
        entity_name: str | None = None,
        limit: int = 500,
    ) -> list[dict]:
        """
        List relationships in the knowledge graph.

        If entity_name is provided, returns only relationships involving that entity.
        Returns list of dicts with: source, target, description, keywords, weight.
        """
        try:
            all_edges = _edges(await self._graph())
        except Exception as e:
            logger.error(f"Failed to get KG edges for workspace {self.workspace_id}: {e}")
            return []

        relationships = []
        for edge in all_edges:
            src = edge.get("source", "")
            tgt = edge.get("target", "")

            if entity_name:
                if entity_name.lower() not in (src.lower(), tgt.lower()):
                    continue

            relationships.append({
                "source": src,
                "target": tgt,
                "description": edge.get("description", ""),
                "keywords": edge.get("keywords", ""),
                "weight": float(edge.get("weight", 1.0)),
            })

        return relationships[:limit]

    async def get_graph_data(
        self,
        center_entity: str | None = None,
        max_depth: int = 3,
        max_nodes: int = 150,
    ) -> dict:
        """
        Export graph data for frontend visualization.

        Returns {nodes: [...], edges: [...], is_truncated: bool}.
        """
        try:
            graph = await self._graph()
        except Exception as e:
            logger.error(f"Failed to get KG graph for workspace {self.workspace_id}: {e}")
            return {"nodes": [], "edges": [], "is_truncated": False}

        if center_entity:
            # nearest first
            steps = (nx.single_source_shortest_path_length(graph, center_entity, cutoff=max_depth)
                     if center_entity in graph else {})
        else:
            steps = dict.fromkeys(graph, 0)
        # then the best connected ones
        ranked = sorted(steps, key=lambda n: (steps[n], -graph.degree(n), n))
        shown = graph.subgraph(ranked[:max_nodes])

        return {
            "nodes": [{
                "id": n,
                "label": n,
                "entity_type": data.get("entity_type", "Unknown"),
                "degree": graph.degree(n),
            } for n, data in shown.nodes(data=True)],
            "edges": [{
                "source": e["source"],
                "target": e["target"],
                "label": e.get("description", "")[:80],
                "weight": float(e.get("weight", 1.0)),
            } for e in _edges(shown)],
            "is_truncated": len(ranked) > max_nodes,
        }

    async def get_relevant_context(
        self,
        question: str,
        max_entities: int = 20,
        max_relationships: int = 30,
    ) -> str:
        """
        Build RAG context from raw KG data (no LLM generation).

        Instead of calling LightRAG's aquery() which uses LLM to generate
        a narrative (and can hallucinate), this method:
          1. Tokenizes the question into keywords
          2. Finds entities whose names match any keyword
          3. Gets relationships connecting those entities
          4. Formats everything as structured factual text

        Returns:
            Structured string of entities + relationships, or "" if nothing found.
        """
        try:
            graph = await self._graph()
            all_nodes, all_edges = _nodes(graph), _edges(graph)
        except Exception as e:
            logger.error(f"Failed to get raw KG data for workspace {self.workspace_id}: {e}")
            return ""

        if not all_nodes:
            return ""

        # -- 1. Extract keywords from question --
        # Simple but effective: split, lowercase, filter short words
        raw_tokens = question.lower().split()
        # Also handle hyphenated/versioned tokens like "deepseek-v3.2"
        keywords = set()
        for token in raw_tokens:
            # Remove punctuation at edges
            cleaned = token.strip(".,?!:;\"'()[]{}").lower()
            if len(cleaned) >= 2:
                keywords.add(cleaned)

        if not keywords:
            return ""

        # -- 2. Find matching entities --
        matched_entity_names: set[str] = set()
        entity_info: dict[str, dict] = {}  # name → {type, description}

        for node in all_nodes:
            node_id = node.get("id", "")
            node_lower = node_id.lower()

            # Check if any keyword is a substring of entity name OR vice versa
            matched = False
            for kw in keywords:
                if kw in node_lower or node_lower in kw:
                    matched = True
                    break
                # Also check multi-word keywords (e.g., "deepseek" matches "DEEPSEEK-V3.2")
                for part in node_lower.split("-"):
                    if kw in part or part in kw:
                        matched = True
                        break
                if matched:
                    break

            if matched:
                matched_entity_names.add(node_id)
                entity_info[node_id] = {
                    "entity_type": node.get("entity_type", "Unknown"),
                    "description": node.get("description", ""),
                }

        if not matched_entity_names and len(all_nodes) <= 50:
            # Small graph: include top entities by default
            for node in all_nodes[:10]:
                nid = node.get("id", "")
                matched_entity_names.add(nid)
                entity_info[nid] = {
                    "entity_type": node.get("entity_type", "Unknown"),
                    "description": node.get("description", ""),
                }

        if not matched_entity_names:
            return ""

        # Limit entities
        matched_list = list(matched_entity_names)[:max_entities]

        # -- 3. Find relationships involving matched entities --
        relevant_rels: list[dict] = []
        matched_lower = {n.lower() for n in matched_list}

        for edge in all_edges:
            src = edge.get("source", "")
            tgt = edge.get("target", "")
            if src.lower() in matched_lower or tgt.lower() in matched_lower:
                relevant_rels.append({
                    "source": src,
                    "target": tgt,
                    "description": edge.get("description", ""),
                    "keywords": edge.get("keywords", ""),
                })
                # Also add connected entities we might have missed
                if src not in entity_info:
                    # Find node info
                    for n in all_nodes:
                        if n.get("id", "") == src:
                            entity_info[src] = {
                                "entity_type": n.get("entity_type", "Unknown"),
                                "description": n.get("description", ""),
                            }
                            break
                if tgt not in entity_info:
                    for n in all_nodes:
                        if n.get("id", "") == tgt:
                            entity_info[tgt] = {
                                "entity_type": n.get("entity_type", "Unknown"),
                                "description": n.get("description", ""),
                            }
                            break

            if len(relevant_rels) >= max_relationships:
                break

        # -- 4. Format as structured text --
        parts: list[str] = []

        # Entities section
        if matched_list:
            parts.append("Entities found in documents:")
            for name in matched_list:
                info = entity_info.get(name, {})
                etype = info.get("entity_type", "")
                desc = info.get("description", "")
                # Truncate long descriptions
                if len(desc) > 200:
                    desc = desc[:200] + "..."
                type_str = f" [{etype}]" if etype and etype != "Unknown" else ""
                if desc:
                    parts.append(f"- {name}{type_str}: {desc}")
                else:
                    parts.append(f"- {name}{type_str}")

        # Relationships section
        if relevant_rels:
            parts.append("")
            parts.append("Relationships:")
            for rel in relevant_rels:
                desc = rel["description"]
                if len(desc) > 150:
                    desc = desc[:150] + "..."
                if desc:
                    parts.append(f"- {rel['source']} → {rel['target']}: {desc}")
                else:
                    parts.append(f"- {rel['source']} → {rel['target']}")

        result = "\n".join(parts)
        logger.info(
            f"KG raw context: {len(matched_list)} entities, "
            f"{len(relevant_rels)} relationships for workspace {self.workspace_id}"
        )
        return result

    async def get_analytics(self) -> dict:
        """
        Compute KG analytics summary.

        Returns: entity_count, relationship_count, entity_types, top_entities, avg_degree.
        """
        try:
            graph = await self._graph()
            all_nodes, all_edges = _nodes(graph), _edges(graph)
        except Exception as e:
            logger.error(f"Failed to get KG analytics for workspace {self.workspace_id}: {e}")
            return {
                "entity_count": 0,
                "relationship_count": 0,
                "entity_types": {},
                "top_entities": [],
                "avg_degree": 0.0,
            }

        entity_count = len(all_nodes)
        relationship_count = len(all_edges)

        # Count entity types
        type_counts: dict[str, int] = {}
        entities_with_degree = []
        for node in all_nodes:
            etype = node.get("entity_type", "Unknown")
            type_counts[etype] = type_counts.get(etype, 0) + 1
            degree = graph.degree(node["id"])
            entities_with_degree.append({
                "name": node.get("id", ""),
                "entity_type": etype,
                "description": node.get("description", ""),
                "degree": degree,
            })

        # Sort by degree for top entities
        entities_with_degree.sort(key=lambda e: e["degree"], reverse=True)
        top_entities = entities_with_degree[:10]

        avg_degree = (
            sum(e["degree"] for e in entities_with_degree) / entity_count
            if entity_count > 0
            else 0.0
        )

        return {
            "entity_count": entity_count,
            "relationship_count": relationship_count,
            "entity_types": type_counts,
            "top_entities": top_entities,
            "avg_degree": round(avg_degree, 2),
        }
