import pytest

from retrieve import VECTORSTORE_DIR, retrieve_documents

needs_index = pytest.mark.skipif(
    not VECTORSTORE_DIR.exists(), reason="Run index_documents.py first."
)

QUESTION = "What should we review for a month-to-month customer?"


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        retrieve_documents("   ")


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        retrieve_documents(QUESTION, top_k=0)


@needs_index
def test_results_have_expected_fields():
    for match in retrieve_documents(QUESTION, top_k=2):
        assert {"text", "source", "page", "distance"} <= set(match)
        assert match["text"]


@needs_index
def test_top_k_limits_results():
    assert len(retrieve_documents(QUESTION, top_k=1)) == 1


@needs_index
def test_results_are_ordered_by_distance():
    distances = [m["distance"] for m in retrieve_documents(QUESTION, top_k=3)]
    assert distances == sorted(distances)


@needs_index
def test_month_to_month_question_finds_the_relevant_section():
    texts = " ".join(m["text"].lower() for m in retrieve_documents(QUESTION, top_k=3))
    assert "month-to-month" in texts