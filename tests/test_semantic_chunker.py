from __future__ import annotations

import json
from types import SimpleNamespace

from core.document_processor import PageText, ParsedDocument
from core.llm_client import LLMResponse
from core.semantic_chunker import (
    build_chunks,
    chunk_deterministic,
    chunks_to_json,
    classify_categories,
    extract_time_reference,
    split_sentences,
)


def _doc(pages: list[tuple[int, str]], filename: str = "witnesses.pdf") -> ParsedDocument:
    page_objs = [PageText(page_number=n, text=t, source="text-layer") for n, t in pages]
    return ParsedDocument(
        filename=filename,
        path=filename,
        pages=page_objs,
        page_count=len(page_objs),
        used_ocr=False,
        parser="test",
    )


def test_split_sentences_preserves_abbreviations_and_extracts_time():
    text = "Mr. Sharma reported seepage at 8:45 p.m. Heavy rain continued until morning."
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[0].startswith("Mr. Sharma")
    assert extract_time_reference(sents[0]) == "at 8:45 p.m."
    assert "seepage" in classify_categories(sents[0])
    assert "rainfall" in classify_categories(sents[1])


def test_chunk_deterministic_with_and_without_witness_headers():
    doc_with_headers = _doc(
        [
            (
                1,
                "Witness 1: Mr. Verma, resident\n"
                "He noticed muddy water flowing from the weephole two days before the failure. "
                "At 8:45 p.m. he heard a loud rumble and saw debris sliding down the slope.",
            )
        ]
    )
    chunks = chunk_deterministic(doc_with_headers)
    assert len(chunks) == 2
    assert all(c.witness_number == "1" and c.witness_name == "Mr. Verma" for c in chunks)
    assert chunks[0].witness_identity == "resident"
    assert chunks[0].citation == "[Witness 1, Page 1]"

    doc_plain = _doc(
        [(2, "Heavy rainfall continued for hours before cracks appeared in the retaining wall.")]
    )
    fallback = chunk_deterministic(doc_plain)
    assert len(fallback) == 1
    assert fallback[0].witness_number == "unattributed"
    assert fallback[0].page_number == 2

    serialised = json.loads(chunks_to_json(fallback))
    assert serialised[0]["page_number"] == 2


def test_build_chunks_falls_back_when_llm_returns_empty():
    doc = _doc(
        [(1, "Witness 2: Ms. Rao, shopkeeper\nMuddy water seeped through the retaining wall cracks.")]
    )
    mock_client = SimpleNamespace(
        available=True,
        chat_json=lambda *args, **kwargs: (
            {"chunks": []},
            LLMResponse(text='{"chunks": []}', model="mock", ok=True),
        ),
    )
    chunks, engine, warnings = build_chunks(doc, client=mock_client)  # type: ignore[arg-type]
    assert engine == "deterministic"
    assert len(chunks) == 1
    assert any("no chunks" in w for w in warnings)


def test_filter_chunks_by_keyword():
    from core.retriever import filter_chunks_by_keyword
    from core.semantic_chunker import WitnessChunk

    c1 = WitnessChunk(
        chunk_id="1", witness_number=1, witness_name="W1", witness_identity="Farmer",
        page_number=1, statement="Heavy rain fell all night.",
        technical_observation="Rainfall", source_document="a.pdf",
    )
    c2 = WitnessChunk(
        chunk_id="2", witness_number=2, witness_name="W2", witness_identity="Driver",
        page_number=2, statement="Boulders blocked the road.",
        technical_observation="Debris", source_document="a.pdf",
    )
    assert filter_chunks_by_keyword([c1, c2], "") == [c1, c2]
    assert filter_chunks_by_keyword([c1, c2], "boulders") == [c2]
    assert filter_chunks_by_keyword([c1, c2], "W1") == [c1]

