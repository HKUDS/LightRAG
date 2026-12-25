from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any, Optional


class ExtractedEntity(BaseModel):
    """A single entity extracted from text by the LLM."""

    entity_name: str = Field(
        description="Name of the entity. Use title case for case-insensitive names."
    )
    entity_type: str = Field(description="Type/category of the entity.")
    entity_description: str = Field(
        description="Concise yet comprehensive description of the entity based on the input text."
    )


class ExtractedRelationship(BaseModel):
    """A single relationship between two entities extracted from text."""

    source_entity: str = Field(
        description="Name of the source entity in the relationship."
    )
    target_entity: str = Field(
        description="Name of the target entity in the relationship."
    )
    relationship_keywords: str = Field(
        description="Comma-separated high-level keywords summarizing the relationship."
    )
    relationship_description: str = Field(
        description="Concise explanation of the relationship between source and target entities."
    )


class EntityExtractionResult(BaseModel):
    """Structured output format for entity and relationship extraction from text."""

    entities: list[ExtractedEntity] = Field(
        default_factory=list,
        description="List of entities extracted from the input text.",
    )
    relationships: list[ExtractedRelationship] = Field(
        default_factory=list,
        description="List of relationships between entities extracted from the input text.",
    )


class KnowledgeGraphNode(BaseModel):
    id: str
    labels: list[str]
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraphEdge(BaseModel):
    id: str
    type: Optional[str]
    source: str  # id of source node
    target: str  # id of target node
    properties: dict[str, Any]  # anything else goes here


class KnowledgeGraph(BaseModel):
    nodes: list[KnowledgeGraphNode] = []
    edges: list[KnowledgeGraphEdge] = []
    is_truncated: bool = False


class DocumentChunk(BaseModel):
    """One chunk of a document, as :meth:`LightRAG.aget_document_chunks` lists it."""

    chunk_id: str
    chunk_order_index: Optional[int] = None
    tokens: Optional[int] = None
    content: Optional[str] = None
    heading: str = ""
    missing: bool = False
    """True when ``chunks_list`` names the chunk but ``text_chunks`` returned no row."""
    entity_names: Optional[list[str]] = None
    """Entities extracted from this chunk; ``None`` when no ``chunk_kg_refs`` row exists."""
    relation_pairs: Optional[list[list[str]]] = None
    """Relations extracted from this chunk; ``None`` when no ``chunk_kg_refs`` row exists."""


class DocumentChunks(BaseModel):
    """One page of a document's chunks, in ``chunks_list`` order."""

    doc_id: str
    status: str
    file_path: str = ""
    chunks_count: Optional[int] = None
    total: int
    offset: int
    limit: int
    chunks: list[DocumentChunk] = []


class DocumentGraph(BaseModel):
    """The entities and relations one document contributed, by name.

    ``exclusive_*``, ``shared_*`` and ``missing_*`` are disjoint and together
    cover every object the document's anchor rows name. A listed relation
    is exclusive if deletion removes either endpoint.
    ``removed_with_endpoint_relations`` lists the other edges deletion
    removes: those the rows do not name (hand-made relations) but that touch
    an exclusive entity.
    """

    doc_id: str
    file_path: Optional[str] = None
    status: Optional[str] = None
    # False when the document has no full_entities / full_relations rows: it
    # is not processed yet, it was inserted with skip_kg, or it predates them.
    anchors_found: bool = True
    # Objects deleting the document removes / keeps. None when the document
    # has no chunk list to compare against.
    exclusive_entities: Optional[list[str]] = None
    shared_entities: Optional[list[str]] = None
    exclusive_relations: Optional[list[list[str]]] = None
    shared_relations: Optional[list[list[str]]] = None
    # Edges outside the rows that go with an exclusive endpoint, as sorted
    # pairs. None when the document has no chunk list.
    removed_with_endpoint_relations: Optional[list[list[str]]] = None
    # Names in the document's rows that are no longer in the graph.
    missing_entities: list[str] = []
    missing_relations: list[list[str]] = []
