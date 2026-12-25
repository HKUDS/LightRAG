"""Records that an LLM puts on one line, separated by the tuple delimiter
instead of a newline, must parse the same as one record per line."""

import pytest

from lightrag.operate import _process_extraction_result

D = "<|#|>"

ALICE = f"entity{D}Alice{D}person{D}Alice is an engineer."
BOB = f"entity{D}Bob{D}person{D}Bob is a manager."
CAROL = f"entity{D}Carol{D}person{D}Carol is a designer."
REL = f"relation{D}Alice{D}Bob{D}reports to{D}Alice reports to Bob."


async def _parse(text: str):
    return await _process_extraction_result(text, "chunk-1", 0)


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records",
    [[ALICE, BOB, CAROL, REL], [REL, ALICE, BOB, CAROL]],
    ids=["entity-first", "relation-first"],
)
async def test_entities_on_one_line_are_all_kept(records):
    multi_line_nodes, multi_line_edges = await _parse(
        "\n".join(records) + "\n<|COMPLETE|>"
    )
    one_line_nodes, one_line_edges = await _parse(D.join(records) + "\n<|COMPLETE|>")

    assert set(multi_line_nodes) == {"Alice", "Bob", "Carol"}
    assert set(one_line_nodes) == set(multi_line_nodes)
    assert set(one_line_edges) == set(multi_line_edges) == {("Alice", "Bob")}
    assert (
        one_line_nodes["Bob"][0]["description"]
        == multi_line_nodes["Bob"][0]["description"]
    )


@pytest.mark.offline
@pytest.mark.asyncio
# "Relation": a whole field is a name, not a record marker.
@pytest.mark.parametrize("name", ["relational database", "Relation"])
async def test_entity_named_like_a_record_keyword_on_one_line(name):
    named = f"entity{D}{name}{D}concept{D}A kind of database."
    nodes, _ = await _parse(D.join([ALICE, named]) + "\n<|COMPLETE|>")

    assert set(nodes) == {"Alice", name}


@pytest.mark.offline
@pytest.mark.asyncio
async def test_parenthesised_first_record_still_parses():
    nodes, edges = await _parse(f"(entity{D}Carol{D}person{D}A designer.\n<|COMPLETE|>")

    assert set(nodes) == {"Carol"}
    assert not edges


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    # "Entity": a whole field is a name, not a record marker.
    ["entity framework", "relation store", "relationship graph", "Entity"],
)
async def test_relation_endpoint_named_like_a_record_keyword_on_one_line(source):
    relation = f"relation{D}{source}{D}Alice{D}uses{D}{source} is used by Alice."
    nodes, edges = await _parse(D.join([ALICE, relation]) + "\n<|COMPLETE|>")

    assert set(nodes) == {"Alice"}
    assert set(edges) == {(source, "Alice")}


@pytest.mark.offline
@pytest.mark.asyncio
async def test_line_opening_with_the_delimiter_keeps_its_first_entity():
    nodes, edges = await _parse(D + D.join([ALICE, BOB, REL]) + "\n<|COMPLETE|>")

    assert set(nodes) == {"Alice", "Bob"}
    assert set(edges) == {("Alice", "Bob")}


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entity_kw", "relation_kw"),
    [("Entity", "Relation"), ("ENTITY", "RELATION"), ("entity", "Relationship")],
)
async def test_record_keyword_case_does_not_drop_records(entity_kw, relation_kw):
    records = [
        ALICE.replace("entity", entity_kw, 1),
        BOB.replace("entity", entity_kw, 1),
        REL.replace("relation", relation_kw, 1),
    ]
    nodes, edges = await _parse("\n".join(records) + "\n<|COMPLETE|>")

    assert set(nodes) == {"Alice", "Bob"}
    assert set(edges) == {("Alice", "Bob")}
    assert edges[("Alice", "Bob")][0]["description"] == "Alice reports to Bob."


MARRIED = f"relation{D}Alice{D}Bob{D}relationship{D}Alice is married to Bob."
TABLES = f"entity{D}relation{D}concept{D}A link between two tables."
ACME = f"entity{D}Acme{D}entity{D}Acme is a company."
DEFINES = f"relation{D}Alice{D}entity{D}defines{D}Alice defines an entity."


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "record"),
    [
        (TABLES, TABLES),
        (ACME, ACME),
        (DEFINES, DEFINES),
        (MARRIED, MARRIED),
        (MARRIED.replace("relation", "Relation", 1), MARRIED),
        # Five fields, but an entity behind a stray prefix, not a relation.
        (f"relation{D}{BOB}", BOB),
    ],
    ids=["name", "type", "target", "keywords", "capitalized", "stray-prefix"],
)
async def test_field_value_equal_to_a_record_keyword_keeps_the_record(line, record):
    nodes, edges = await _parse(f"{line}\n<|COMPLETE|>")

    parsed = [
        ("entity", name, node["entity_type"], node["description"])
        for name, group in nodes.items()
        for node in group
    ] + [
        ("relation", *pair, edge["keywords"], edge["description"])
        for pair, group in edges.items()
        for edge in group
    ]
    assert parsed == [tuple(record.split(D))]
