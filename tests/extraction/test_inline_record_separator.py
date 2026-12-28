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
async def test_entities_on_one_line_are_all_kept():
    multi_line_nodes, multi_line_edges = await _parse(
        "\n".join([ALICE, BOB, CAROL, REL]) + "\n<|COMPLETE|>"
    )
    one_line_nodes, one_line_edges = await _parse(
        D.join([ALICE, BOB, CAROL, REL]) + "\n<|COMPLETE|>"
    )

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
    ("record", "expected_nodes", "expected_edges"),
    [
        (
            f"relation{D}Alice{D}Bob{D}{D}Knows him.",
            [],
            [("Alice", "Bob", "", "Knows him.")],
        ),
        (
            f"Relation{D}Alice{D}Bob{D} {D}Knows him.{D}",
            [],
            [("Alice", "Bob", "", "Knows him.")],
        ),
        # A blank field anywhere else is a doubled delimiter, as before.
        (
            f"relation{D}Alice{D}{D}Bob{D}friend{D}Knows him.",
            [],
            [("Alice", "Bob", "friend", "Knows him.")],
        ),
        (f"entity{D}Alice{D}person{D}{D}Knows Bob.", ["Alice"], []),
    ],
    ids=["blank", "blank-trailing", "doubled", "entity-doubled"],
)
async def test_only_blank_relation_keywords_count_as_a_field(
    record, expected_nodes, expected_edges
):
    nodes, edges = await _parse(f"{record}\n<|COMPLETE|>")

    assert list(nodes) == expected_nodes
    assert [
        (*pair, row["keywords"], row["description"])
        for pair, rows in edges.items()
        for row in rows
    ] == expected_edges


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
