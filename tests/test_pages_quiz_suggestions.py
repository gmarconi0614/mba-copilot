"""Tests for page numbers on passages, the Quiz me mode, and suggested questions."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import fitz
from pptx import Presentation
from pptx.util import Inches

from serverless.backend import index as backend


def _pdf(pages: list[str]) -> bytes:
    """A PDF with one page per string ("" for a blank page)."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _deck(slides: list[str]) -> bytes:
    """A deck with one text box per slide."""
    prs = Presentation()
    for text in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(8), Inches(1))
        box.text_frame.text = text
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def _chunks_of(content: bytes, filename: str) -> list[dict[str, Any]]:
    """Run extraction on these bytes, as the upload routes do."""
    file_obj = cast("Any", backend._make_file_obj(content, filename))
    return backend.extract_structured_chunks(file_obj)


# --- Page numbers ---------------------------------------------------------------------------


def test_chunk_pages_records_the_pages_each_chunk_spans():
    """Small chunks over three pages each know their first and last page."""
    pages = ["alpha " * 30, "", "gamma " * 30]

    chunks = backend.chunk_pages(pages, chunk_tokens=20, overlap_tokens=5)

    assert chunks[0]["page_start"] == 1
    assert chunks[-1]["page_end"] == 3
    assert all(c["page_start"] <= c["page_end"] for c in chunks)
    # The blank page 2 never appears: text jumps from page 1 to page 3.
    assert all(2 not in (c["page_start"], c["page_end"]) for c in chunks)
    assert any(c["page_start"] == 1 and c["page_end"] == 3 for c in chunks)


def test_chunk_pages_keeps_a_short_document_in_one_chunk():
    """A document that fits one chunk keeps every page in it."""
    """A document that fits one chunk keeps every page in it."""
    chunks = backend.chunk_pages(["Revenue grew.", "Costs fell."], 800, 150)

    assert chunks == [{"text": "Revenue grew.\n\nCosts fell.", "page_start": 1, "page_end": 2}]


def test_pdf_chunks_carry_page_numbers():
    """A PDF's passages carry the pages they come from."""
    """A PDF's passages carry the pages they come from."""
    chunks = _chunks_of(_pdf(["First page text", "", "Third page text"]), "Course/case.pdf")

    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0
    assert (chunks[0]["page_start"], chunks[0]["page_end"]) == (1, 3)
    assert "First page text" in chunks[0]["text"]


def test_a_pdf_with_no_text_gives_no_chunks():
    """A scanned PDF (no text layer) still reports no content, as before."""
    assert _chunks_of(_pdf(["", ""]), "scan.pdf") == []


def test_deck_chunks_carry_slide_numbers():
    """A deck's passages carry slide numbers."""
    """A deck's passages carry slide numbers."""
    chunks = _chunks_of(_deck(["Intro", "Market sizing"]), "Deck.pptx")

    assert (chunks[0]["page_start"], chunks[0]["page_end"]) == (1, 2)
    assert "Market sizing" in chunks[0]["text"]


def test_word_documents_have_no_page_numbers():
    """Text files have no pages, so their passages have no page numbers."""
    """Text files have no pages, so their passages have no page numbers."""
    chunks = _chunks_of(b"plain notes", "notes.txt")

    assert "page_start" not in chunks[0]


def test_page_numbers_are_stored_with_each_passage():
    """Valid page numbers are stored in Pinecone; others are left out."""
    """Valid page numbers are stored in Pinecone; others are left out."""
    stored: list[dict[str, Any]] = []
    chunks = [
        {"text": "a", "chunk_index": 0, "page_start": 2, "page_end": 3},
        {"text": "b", "chunk_index": 1},
        {"text": "c", "chunk_index": 2, "page_start": None, "page_end": "4"},
    ]
    with (
        mock.patch.object(
            backend, "generate_embeddings_batch", mock.AsyncMock(return_value=[[0.0]] * 3)
        ),
        mock.patch.object(backend, "store_chunks", stored.extend),
    ):
        asyncio.run(backend._embed_and_store("doc_1", "f.pdf", "t", 3, chunks))

    assert stored[0]["metadata"]["page_start"] == 2
    assert stored[0]["metadata"]["page_end"] == 3
    # Missing or malformed numbers are left out: Pinecone metadata can't hold null.
    assert "page_start" not in stored[1]["metadata"]
    assert "page_start" not in stored[2]["metadata"]
    assert "page_end" not in stored[2]["metadata"]


def test_source_location_labels():
    """Pages and slides are labelled the way Sources Used shows them."""
    """Pages and slides are labelled the way Sources Used shows them."""
    assert backend.source_location("a.pdf", 3, 3) == "p. 3"
    assert backend.source_location("a.pdf", 3, 4) == "pp. 3-4"
    assert backend.source_location("a.pptx", 5, None) == "slide 5"
    assert backend.source_location("A.PPTX", 5, 6) == "slides 5-6"
    assert backend.source_location("a.docx", None, None) == ""


def test_the_model_sees_page_numbers_next_to_each_source():
    """The model sees each passage's pages, so it can cite them."""
    """The model sees each passage's pages, so it can cite them."""
    passage = {
        "text": "Revenue was $5M.",
        "filename": "Cases/x.pdf",
        "page_start": 4,
        "page_end": 5,
    }

    content = backend.build_messages("q", [passage])[-1]["content"]

    assert "[Source: Cases/x.pdf, pp. 4-5]\nRevenue was $5M." in content


def test_pinecone_page_numbers_come_back_as_whole_numbers():
    """Pinecone returns stored numbers as floats; sources show whole page numbers."""
    match = SimpleNamespace(
        id="doc_chunk_0",
        score=0.8,
        metadata={"text": "t", "filename": "f.pdf", "document_id": "doc", "page_start": 2.0},
    )

    passage = backend._passage(match)

    assert passage["page_start"] == 2
    assert isinstance(passage["page_start"], int)
    assert passage["page_end"] is None


# --- Quiz me --------------------------------------------------------------------------------


def _passage(i: int) -> dict[str, Any]:
    return {
        "id": f"doc_chunk_{i}",
        "score": 0.0,
        "text": f"passage {i}",
        "filename": "Course/f.pdf",
        "document_id": "doc",
        "page_start": i + 1,
        "page_end": i + 1,
        "metadata": {},
    }


def test_a_quiz_is_written_from_a_sample_of_the_ticked_documents():
    """Quiz me samples the ticked documents instead of searching."""
    """Quiz me samples the ticked documents instead of searching for one question."""
    sample = mock.MagicMock(return_value=[_passage(0), _passage(1)])
    answer = mock.MagicMock(return_value="1. Q?")
    embed = mock.MagicMock()
    with (
        mock.patch.object(backend, "sample_passages", sample),
        mock.patch.object(backend, "generate_answer", answer),
        mock.patch.object(backend, "generate_embedding", embed),
    ):
        request = backend.ChatRequest(message="Quiz me", mode="quiz", document_ids=["doc"])
        response = asyncio.run(backend.chat(request))

    sample.assert_called_once_with(["doc"], backend.QUIZ_PASSAGES)
    embed.assert_not_called()
    assert answer.call_args.args[0] == backend.QUIZ_INSTRUCTIONS
    assert response.weak_matches is False
    assert [s["page_start"] for s in response.sources] == [1, 2]


def test_grading_a_quiz_searches_with_the_quiz_and_the_answers():
    """Grading finds passages from the quiz and the answers together."""
    """Grading finds passages from the quiz and the answers together."""
    embed = mock.MagicMock(return_value=[0.0])
    answer = mock.MagicMock(return_value="3/5")
    history = [
        {"role": "user", "content": "Quiz me"},
        {"role": "assistant", "content": "1. What is WACC?"},
    ]
    with (
        mock.patch.object(backend, "generate_embedding", embed),
        mock.patch.object(backend, "query_similar", return_value=[_passage(0) | {"score": 0.9}]),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        request = backend.ChatRequest(
            message="1. cost of capital", history=history, mode="quiz_check"
        )
        asyncio.run(backend.chat(request))

    searched = embed.call_args.args[0]
    assert "What is WACC?" in searched
    assert "cost of capital" in searched
    question = answer.call_args.args[0]
    assert question.startswith(backend.QUIZ_CHECK_INSTRUCTIONS)
    assert question.endswith("1. cost of capital")


def test_ordinary_questions_are_unchanged():
    """An ordinary question is searched and answered as before."""
    """An ordinary question is searched and answered as before."""
    embed = mock.MagicMock(return_value=[0.0])
    answer = mock.MagicMock(return_value="ok")
    with (
        mock.patch.object(backend, "generate_embedding", embed),
        mock.patch.object(backend, "query_similar", return_value=[]),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        asyncio.run(backend.chat(backend.ChatRequest(message="What is NPV?")))

    assert embed.call_args.args[0] == "What is NPV?"
    assert answer.call_args.args[0] == "What is NPV?"


def test_sample_passages_searches_none_when_nothing_is_ticked():
    """With nothing ticked, no passages are sampled."""
    """With nothing ticked, no passages are sampled."""
    with mock.patch.object(backend, "get_pinecone_index") as get_index:
        assert backend.sample_passages([], 5) == []
    get_index.assert_not_called()


def test_sample_passages_filters_to_the_ticked_documents():
    """Sampling stays within the ticked documents."""
    """Sampling stays within the ticked documents."""
    matches = [
        SimpleNamespace(
            id=f"d_chunk_{i}", score=0.0, metadata={"text": f"t{i}", "document_id": "d"}
        )
        for i in range(10)
    ]
    index = mock.MagicMock()
    index.query.return_value = SimpleNamespace(matches=matches)
    with mock.patch.object(backend, "get_pinecone_index", return_value=index):
        picked = backend.sample_passages(["d"], 3)

    assert len(picked) == 3
    assert index.query.call_args.kwargs["filter"] == {"document_id": {"$in": ["d"]}}


# --- Suggested questions --------------------------------------------------------------------


def test_parse_suggestions_strips_numbering_and_bullets():
    """Numbering, bullets, quotes and too-short lines are removed."""
    """Numbering, bullets, quotes and too-short lines are removed."""
    text = '1. What drives margins?\n- How big is the market?\n\n* "Why did they expand?"\nok'

    assert backend.parse_suggestions(text) == [
        "What drives margins?",
        "How big is the market?",
        "Why did they expand?",
    ]


def test_parse_suggestions_keeps_at_most_the_limit():
    """No more suggestions than asked for are kept."""
    """No more suggestions than asked for are kept."""
    text = "\n".join(f"Question number {i}?" for i in range(10))

    assert len(backend.parse_suggestions(text, 3)) == 3


def _openai_replying(text: str) -> tuple[Any, mock.MagicMock]:
    create = mock.MagicMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
        )
    )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create


def test_start_suggestions_come_from_the_ticked_documents():
    """Opening suggestions come from passages of the ticked documents."""
    """Opening suggestions are written from passages of the ticked documents."""
    client, create = _openai_replying("A?\nB question?\nC question?\nD question?\nE question?")
    with (
        mock.patch.object(backend, "sample_passages", return_value=[_passage(0)]) as sample,
        mock.patch.object(backend, "get_openai", return_value=client),
    ):
        result = asyncio.run(
            backend.suggest(backend.SuggestRequest(mode="start", document_ids=["doc"]))
        )

    sample.assert_called_once_with(["doc"], backend.SUGGEST_PASSAGES)
    assert result["questions"] == ["B question?", "C question?", "D question?", "E question?"]
    user_turn = create.call_args.kwargs["messages"][-1]["content"]
    assert "passage 0" in user_turn
    assert create.call_args.kwargs["messages"][0]["content"] == backend.SUGGEST_SYSTEM_PROMPT


def test_follow_ups_come_from_the_last_exchange():
    """Follow-ups come from the last question and answer, three at most."""
    """Follow-ups are written from the last question and answer, three at most."""
    client, create = _openai_replying("Next one?\nAnother one?\nThird one?\nFourth one?")
    with mock.patch.object(backend, "get_openai", return_value=client):
        request = backend.SuggestRequest(
            mode="follow_up", question="What is NPV?", answer="NPV is..."
        )
        result = asyncio.run(backend.suggest(request))

    assert result["questions"] == ["Next one?", "Another one?", "Third one?"]
    assert "What is NPV?" in create.call_args.kwargs["messages"][-1]["content"]


def test_suggestions_fail_quietly():
    """No documents, or a model error, gives no suggestions rather than an error."""
    with mock.patch.object(backend, "sample_passages", return_value=[]):
        empty = asyncio.run(backend.suggest(backend.SuggestRequest(mode="start")))
    with mock.patch.object(backend, "get_openai", side_effect=RuntimeError("down")):
        failed = asyncio.run(
            backend.suggest(backend.SuggestRequest(mode="follow_up", question="q", answer="a"))
        )

    assert empty == {"questions": []}
    assert failed == {"questions": []}
