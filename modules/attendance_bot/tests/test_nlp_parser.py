"""
Automated unit tests for the MCMT NLP Parser.

All tests run locally without requiring an OpenAI API key or making
external network requests. Optional LLM integration is tested via mocks.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.bot import nlp_parser as nlp


# ============================================================
# 1-4. LOCATE-PERSON INTENT & STUDENT-NAME EXTRACTION
# ============================================================


@pytest.mark.parametrize(
    "query,expected_name",
    [
        # Basic locate-person questions
        ("Where is Kavya?", "Kavya"),
        ("Where is Rahul?", "Rahul"),
        ("Where is Abhishek right now?", "Abhishek"),
        ("Where is Mary Jane?", "Mary Jane"),
        # "Was last seen" & sighting variations
        ("Where was Kavya last seen?", "Kavya"),
        ("Can you tell me where Kavya was last seen?", "Kavya"),
        ("Do you know where Vinuthna was last seen?", "Vinuthna"),
        ("Was Kavya seen in the classroom?", "Kavya"),
        ("Has Kavya been seen near the lab?", "Kavya"),
        # "Can you locate", "find", "track", and "location of" variations
        ("Can you locate Kavya?", "Kavya"),
        ("Can you please find Vinuthna?", "Vinuthna"),
        ("Find Kavya.", "Kavya"),
        ("Locate Vinuthna", "Vinuthna"),
        ("Track Rahul", "Rahul"),
        ("Show me the location of Kavya.", "Kavya"),
        ("What is the location of Vinuthna?", "Vinuthna"),
        ("Hey, do you know where Rahul is?", "Rahul"),
        ("Can you tell me where Kavya is?", "Kavya"),
        # Leading generic prefixes before actual name
        ("Where is this student Kavya?", "Kavya"),
        ("Where is the student Kavya?", "Kavya"),
        ("Find student Kavya", "Kavya"),
        # Extra spaces, punctuation, and trailing time/politeness fillers
        ("   Where   is    Kavya???   ", "Kavya"),
        ("Find   Kavya   currently!!!", "Kavya"),
        ("Where is Kavya today please?", "Kavya"),
        ("Locate Kavya right now.", "Kavya"),
    ],
)
def test_locate_person_extractions(query: str, expected_name: str):
    result = nlp.parse_with_rules(query)

    assert isinstance(result, nlp.ParsedQuery)
    assert result.intent == "locate_person"
    assert result.student_name == expected_name
    assert result.needs_clarification is False
    assert result.confidence > 0.0


# ============================================================
# 5-6. GENERIC PHRASES, MISSING NAMES & AMBIGUOUS INPUTS
# ============================================================


@pytest.mark.parametrize(
    "query",
    [
        "Where can I find this student?",
        "Where is this student?",
        "Where is the student?",
        "Where is someone?",
        "Where are they?",
        "Show me the location of this person.",
        "Find",
        "Locate",
        "Track",
        "Where is please?",
        "Find currently",
        "Where is today?",
        "Where is last seen?",
        "Where is 12345?",
    ],
)
def test_generic_or_missing_name_requests_clarification(query: str):
    result = nlp.parse_with_rules(query)

    assert result.intent == "unknown"
    assert result.student_name is None
    assert result.needs_clarification is True
    assert result.confidence == 0.0
    assert result.message


# ============================================================
# 7. UNSUPPORTED INTENTS
# ============================================================


@pytest.mark.parametrize(
    "query",
    [
        "Hello, how are you?",
        "Good morning",
        "What is the weather today?",
        "Thank you!",
        "Tell me a joke",
    ],
)
def test_unsupported_intents_return_unknown_without_clarification(query: str):
    result = nlp.parse_with_rules(query)

    assert result.intent == "unknown"
    assert result.student_name is None
    assert result.needs_clarification is False
    assert result.confidence == 0.0


# ============================================================
# 8. INPUT VALIDATION & PUBLIC INTERFACE COMPATIBILITY
# ============================================================


def test_parse_query_works_without_openai_api_key(monkeypatch):
    monkeypatch.setattr(nlp, "USE_LLM", False)
    monkeypatch.setattr(nlp, "OPENAI_API_KEY", "")

    result = nlp.parse_query("Where was Kavya last seen?")

    assert result.intent == "locate_person"
    assert result.student_name == "Kavya"
    assert result.needs_clarification is False
    as_dict = result.to_dict()
    assert set(as_dict.keys()) == {
        "intent",
        "student_name",
        "confidence",
        "needs_clarification",
        "message",
    }


def test_validate_message_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        nlp.parse_query(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        nlp.parse_query("   ")

    with pytest.raises(ValueError, match="exceeds"):
        nlp.parse_query("a" * (nlp.MAX_MESSAGE_LENGTH + 1))


# ============================================================
# 9. OPTIONAL LLM SUCCESS & SAFE FALLBACK (MOCKED)
# ============================================================


def test_parse_query_uses_llm_when_enabled_and_available(monkeypatch):
    monkeypatch.setattr(nlp, "USE_LLM", True)
    monkeypatch.setattr(nlp, "OPENAI_API_KEY", "fake-test-key")

    expected = nlp.ParsedQuery(
        intent="locate_person",
        student_name="Kavya",
        confidence=0.95,
        needs_clarification=False,
        message="Query parsed using LangChain.",
    )
    llm_mock = MagicMock(return_value=expected)
    monkeypatch.setattr(nlp, "parse_with_llm", llm_mock)

    result = nlp.parse_query("Where is Kavya?")

    assert result == expected
    llm_mock.assert_called_once_with("Where is Kavya?")


def test_parse_query_falls_back_to_rules_when_llm_fails(monkeypatch):
    monkeypatch.setattr(nlp, "USE_LLM", True)
    monkeypatch.setattr(nlp, "OPENAI_API_KEY", "fake-test-key")

    llm_mock = MagicMock(side_effect=RuntimeError("LLM service unavailable"))
    monkeypatch.setattr(nlp, "parse_with_llm", llm_mock)

    result = nlp.parse_query("Where was Kavya last seen?")

    llm_mock.assert_called_once_with("Where was Kavya last seen?")
    assert result.intent == "locate_person"
    assert result.student_name == "Kavya"
    assert result.needs_clarification is False
