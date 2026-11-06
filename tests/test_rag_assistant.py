from unittest.mock import patch

import pytest

from rag_assistant import ask_retention_assistant

PASSAGE = {
    "text": "Review billing issues before recommending an action.",
    "source": "policy.pdf",
    "page": 1,
    "distance": 0.3,
}


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        ask_retention_assistant("")


def test_whitespace_question_is_rejected():
    with pytest.raises(ValueError):
        ask_retention_assistant("   ")


@patch("rag_assistant._get_groq_client")
@patch("rag_assistant.retrieve_documents", return_value=[])
def test_no_retrieved_passages_returns_clear_message(
    mock_retrieve, mock_client, monkeypatch
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    result = ask_retention_assistant("What should we review?")

    assert "No relevant" in result["answer"]
    assert result["sources"] == []


@patch("rag_assistant._get_groq_client")
@patch("rag_assistant.retrieve_documents", return_value=[])
def test_empty_retrieval_does_not_call_groq(
    mock_retrieve, mock_client, monkeypatch
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    ask_retention_assistant("What should we review?")

    mock_client.assert_not_called()


@patch("rag_assistant._generate_answer", return_value="Review billing issues.")
@patch("rag_assistant._get_groq_client")
@patch("rag_assistant.retrieve_documents", return_value=[PASSAGE])
def test_answer_includes_sources(
    mock_retrieve, mock_client, mock_generate, monkeypatch
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    result = ask_retention_assistant("What should we review?")

    assert result["answer"] == "Review billing issues."
    assert result["sources"][0]["source"] == "policy.pdf"
    assert result["sources"][0]["page"] == 1


@patch("rag_assistant._generate_answer", return_value="ok")
@patch("rag_assistant._get_groq_client")
@patch("rag_assistant.retrieve_documents", return_value=[PASSAGE])
def test_search_uses_search_query_not_full_prompt(
    mock_retrieve, mock_client, mock_generate, monkeypatch
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    ask_retention_assistant(
        "Customer profile... long prompt... billing question",
        search_query="billing question",
    )

    assert mock_retrieve.call_args.args[0] == "billing question"