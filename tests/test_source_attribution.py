from __future__ import annotations

from core.retriever import RetrievalResult
from core.semantic_chunker import WitnessChunk
from core.source_attribution import (
    is_absence_statement,
    lexical_support,
    strip_unsupported,
    verify_summary,
)
from core.summarizer import GeneratedSummary, SummaryClaim


def _chunk(cid: int, statement: str, tech: str = "") -> RetrievalResult:
    return RetrievalResult(
        rank=cid,
        score=0.9,
        chunk=WitnessChunk(
            chunk_id=cid,
            witness_number=str(cid),
            witness_name=f"Witness {cid}",
            witness_identity="Resident",
            statement=statement,
            technical_observation=tech,
            page_number=cid,
        ),
    )


def test_lexical_support_and_absence_detection():
    score = lexical_support(
        "Muddy water discharged from the retaining wall weepholes [Witness 1, Page 1].",
        ["I saw muddy water pouring from the retaining wall weepholes."],
    )
    assert score > 0.7
    assert is_absence_statement("Information not found in the uploaded documents.")
    assert not is_absence_statement("Cracks widened before midnight.")


def test_verify_summary_classifies_supported_unsupported_and_absence():
    ev = [_chunk(1, "Muddy water gushed from the retaining wall drainage weepholes.")]
    claims = [
        SummaryClaim(
            text="Muddy water gushed from the retaining wall weepholes.",
            section="seepage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Steel anchors snapped inside the borehole.",
            section="cracks_and_damage",
            citations=["[Witness 1, Page 1]"],
            chunk_ids=[1],
        ),
        SummaryClaim(
            text="Unattributed claim without citations.",
            section="impact_and_damage",
        ),
        SummaryClaim(
            text="Rainfall duration was not stated in the testimony.",
            section="rainfall",
        ),
    ]
    summary = GeneratedSummary(
        markdown="\n".join(f"- {c.text}" for c in claims),
        claims=claims,
        engine="deterministic",
        model="test",
        query="q",
        evidence=ev,
    )

    report = verify_summary(summary, threshold=0.45)
    assert report.supported == 1
    assert report.unsupported == 2
    assert report.absence_statements == 1
    assert abs(report.support_rate - (1 / 3)) < 1e-9

    annotated = strip_unsupported(summary, report)
    assert annotated.count("Unverified against retrieved evidence") == 2
