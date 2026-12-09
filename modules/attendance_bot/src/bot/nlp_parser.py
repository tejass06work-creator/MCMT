
"""
NLP Parser
----------
Responsibilities:
    - Extract the user's intent from natural-language messages.
    - Identify student names in location queries.
    - Return validated, structured responses.
    - Use LangChain/OpenAI when configured.
    - Provide rule-based fallback for local testing.

This module is independent of Telegram and the backend.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("nlp_parser")

Intent = Literal["locate_person", "campus_presence", "trajectory", "unknown"]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("NLP_MODEL", "gpt-4o-mini")
USE_LLM = os.getenv("NLP_USE_LLM", "false").lower() == "true"

MAX_MESSAGE_LENGTH = 1000


# ============================================================
# STRUCTURED RESPONSE
# ============================================================

@dataclass(frozen=True)
class ParsedQuery:
    intent: Intent
    student_name: Optional[str]
    confidence: float
    needs_clarification: bool
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# VALIDATION
# ============================================================

def validate_message(message: str) -> str:
    """Validate and normalize incoming user text."""

    if not isinstance(message, str):
        raise TypeError("Message must be a string.")

    message = message.strip()

    if not message:
        raise ValueError("Message cannot be empty.")

    if len(message) > MAX_MESSAGE_LENGTH:
        raise ValueError(
            f"Message exceeds {MAX_MESSAGE_LENGTH} characters."
        )

    return message


_LEADING_FILLER_RE = re.compile(
    r"^(?:hey|please|this|that|the|a|an|my|our|student|person|named|called)\s+",
    flags=re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:right\s+now|last\s+seen|on\s+campus|in\s+campus|at\s+campus"
    r"|currently|today|now|please|here|there)$",
    flags=re.IGNORECASE,
)

_IGNORED_NAME_TOKENS = {
    "someone", "anyone", "everybody", "anybody", "somebody", "nobody",
    "everyone", "him", "her", "them", "he", "she", "they", "it",
    "this", "that", "these", "those", "person", "people",
    "student", "students", "there", "here", "now", "currently",
    "today", "please", "who", "unknown", "last seen", "right now",
    "location", "classroom", "campus", "i", "me", "you", "we", "us",
}


def clean_student_name(name: str) -> Optional[str]:
    """Normalize and validate a possible student name."""

    if not isinstance(name, str) or not name:
        return None

    name = re.sub(r"[^\w\s'-]", "", name)
    name = re.sub(r"\s+", " ", name).strip(" '-")

    # Iteratively strip leading determiners/fillers and trailing time/politeness words.
    previous = None
    while name and name != previous:
        previous = name
        name = _LEADING_FILLER_RE.sub("", name).strip(" '-")
        name = _TRAILING_FILLER_RE.sub("", name).strip(" '-")

    if not name or len(name) > 80:
        return None

    # A valid student name must contain at least one alphabetic character.
    if not any(ch.isalpha() for ch in name):
        return None

    if name.lower() in _IGNORED_NAME_TOKENS:
        return None

    # Reject multi-word phrases composed exclusively of generic/ignored words.
    words = [w.lower() for w in name.split()]
    if all(w in _IGNORED_NAME_TOKENS for w in words):
        return None

    return name


# ============================================================
# LOCATION INTENT DETECTION
# ============================================================

LOCATION_INTENT_PATTERNS = [
    r"\bwhere\s+(?:is|are|was|were)\b",
    r"\bwhere\s+can\s+i\s+(?:find|locate)\b",
    r"\bfind\b",
    r"\blocate\b",
    r"\btrack\b",
    r"\bcan\s+you\s+tell\s+me\s+where\b",
    r"\bdo\s+you\s+know\s+where\b",
    r"\blocation\s+of\b",
    r"\blast\s+seen\b",
    r"\bwas\s+.+?\s+seen\b",
    r"\bhas\s+.+?\s+been\s+seen\b",
]


def is_location_query(message: str) -> bool:
    """Check whether the message expresses a location intent."""

    return any(
        re.search(pattern, message, flags=re.IGNORECASE)
        for pattern in LOCATION_INTENT_PATTERNS
    )


def clarification_response() -> ParsedQuery:
    """Return a response when location intent exists but name is missing."""

    return ParsedQuery(
        intent="unknown",
        student_name=None,
        confidence=0.0,
        needs_clarification=True,
        message="Please provide the student's name so I can find their location.",
    )


def unknown_response() -> ParsedQuery:
    """Return a response for unrelated messages."""

    return ParsedQuery(
        intent="unknown",
        student_name=None,
        confidence=0.0,
        needs_clarification=False,
        message="I can help locate a student. Example: Where is Rahul?",
    )


# ============================================================
# RULE-BASED PARSER
# ============================================================

def parse_with_rules(message: str) -> ParsedQuery:
    """Extract location, campus presence, or trajectory intent and student name."""

    normalized = re.sub(r"\s+", " ", message.strip()).rstrip("?.!, ")

    # 1. Trajectory queries ("Path of Tejas", "Trajectory of Arjun", "Show path for Meera")
    trajectory_patterns = [
        r"\b(?:show\s+(?:me\s+)?)?(?:the\s+)?(?:trajectory|path|route|history)\s+(?:of|for)\s+(.+?)$",
        r"\b(?:trace|reconstruct)\s+(?:the\s+)?(?:path|trajectory)\s+(?:of|for)\s+(.+?)$",
    ]
    for pattern in trajectory_patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            student_name = clean_student_name(match.group(1))
            if student_name:
                return ParsedQuery(
                    intent="trajectory",
                    student_name=student_name,
                    confidence=0.90,
                    needs_clarification=False,
                    message="Trajectory query successfully parsed.",
                )
            return clarification_response()

    # 2. Campus presence queries ("Who is on campus?", "Who is live?", "Show active students")
    presence_patterns = [
        r"\bwho\s+(?:is|are)\s+(?:on\s+campus|live|active|tracked|here)\b",
        r"\b(?:show|list)\s+(?:all\s+)?(?:live|active)\s+(?:locations|students|targets)\b",
    ]
    if any(re.search(p, normalized, flags=re.IGNORECASE) for p in presence_patterns):
        return ParsedQuery(
            intent="campus_presence",
            student_name=None,
            confidence=0.90,
            needs_clarification=False,
            message="Campus presence query parsed.",
        )

    patterns = [
        # Indirect questions: "Can you tell me where Kavya was last seen?" / "Do you know where Rahul is?"
        r"\b(?:can\s+you\s+tell\s+me|do\s+you\s+know)\s+where\s+(.+?)\s+(?:was\s+last\s+seen|was\s+seen|is|was|are|were)\b.*$",
        # Direct past-tense last-seen: "Where was Kavya last seen?"
        r"\bwhere\s+(?:was|were)\s+(.+?)\s+(?:last\s+seen|seen)\b.*$",
        # Sighting questions: "Was Kavya seen in the classroom?"
        r"\bwas\s+(.+?)\s+(?:last\s+seen|seen)(?:\s+(?:in|at|near|around)\b.*)?$",
        r"\bhas\s+(.+?)\s+been\s+seen(?:\s+(?:in|at|near|around)\b.*)?$",
        # Explicit location phrasing: "Show me the location of Kavya"
        r"\b(?:show\s+me\s+)?(?:the\s+)?location\s+of\s+(.+?)$",
        # "Where can I find Kavya?" / "Where can I find this student?"
        r"\bwhere\s+can\s+i\s+(?:find|locate)\s+(.+?)$",
        # Polite imperatives: "Can you locate Kavya?"
        r"\bcan\s+you\s+(?:please\s+)?(?:find|locate|track)\s+(.+?)$",
        # Direct where-is/are/was/were: "Where is Kavya?" / "Where is this student Kavya?"
        r"\bwhere\s+(?:is|are|was|were)\s+(.+?)$",
        # Direct imperatives: "Find Kavya", "Locate Vinuthna", "Track Rahul"
        r"\b(?:find|locate|track)\s+(.+?)$",
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            normalized,
            flags=re.IGNORECASE,
        )

        if not match:
            continue

        candidate = match.group(1)
        student_name = clean_student_name(candidate)

        if student_name:
            return ParsedQuery(
                intent="locate_person",
                student_name=student_name,
                confidence=0.90,
                needs_clarification=False,
                message="Location query successfully parsed.",
            )

        return clarification_response()

    # Location intent exists, but the parser could not extract a name.
    if is_location_query(normalized):
        return clarification_response()

    # Message is unrelated to location lookup.
    return unknown_response()


# ============================================================
# LANGCHAIN / OPENAI PARSER
# ============================================================

def parse_with_llm(message: str) -> ParsedQuery:
    """
    Parse natural-language queries using LangChain structured output.

    Requires:
        langchain-openai
        OPENAI_API_KEY
    """

    try:
        from pydantic import BaseModel, Field
        from langchain_openai import ChatOpenAI

        class QuerySchema(BaseModel):
            intent: Literal["locate_person", "unknown"] = Field(
                description="The user's intent."
            )

            student_name: Optional[str] = Field(
                default=None,
                description="The exact student name, if present."
            )

        llm = ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
            timeout=10,
            max_retries=1,
        )

        structured_llm = llm.with_structured_output(QuerySchema)

        result = structured_llm.invoke([
            (
                "system",
                """
                You are an intent extraction component for a campus
                location assistant.

                Your only supported intent is locate_person.

                Extract the actual person's name from the message.
                Never invent or guess names.

                If the user asks a location question but does not
                provide a valid name, return unknown and null.

                If the message is unrelated to locating a person,
                return unknown and null.

                Return only the requested structured output.
                """
            ),
            ("human", message),
        ])

        student_name = clean_student_name(
            result.student_name or ""
        )

        if result.intent == "locate_person" and student_name:
            return ParsedQuery(
                intent="locate_person",
                student_name=student_name,
                confidence=0.95,
                needs_clarification=False,
                message="Query parsed using LangChain.",
            )

        # Distinguish an unclear location query from unrelated text.
        if is_location_query(message):
            return clarification_response()

        return unknown_response()

    except Exception:
        logger.exception("LangChain parsing failed.")
        raise


# ============================================================
# PUBLIC PARSER INTERFACE
# ============================================================

def parse_query(message: str) -> ParsedQuery:
    """
    Main parser interface.

    Other modules should call this function instead of
    accessing individual parsing implementations.
    """

    message = validate_message(message)

    if USE_LLM and OPENAI_API_KEY:
        try:
            return parse_with_llm(message)

        except Exception:
            logger.warning(
                "LLM unavailable. Falling back to rule-based parsing."
            )

    return parse_with_rules(message)


# ============================================================
# DEVELOPMENT TESTS
# ============================================================

def run_tests() -> None:
    """Test parser outputs without Telegram or backend."""

    test_cases = [
        {
            "input": "Where is Rahul?",
            "name": "Rahul",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Find Kavya",
            "name": "Kavya",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Can you locate Vinuthna?",
            "name": "Vinuthna",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Where is Abhishek right now?",
            "name": "Abhishek",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Hey, do you know where Rahul is?",
            "name": "Rahul",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Can you tell me where Kavya is?",
            "name": "Kavya",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Hello, how are you?",
            "name": None,
            "intent": "unknown",
            "clarification": False,
        },
        {
            "input": "Where is someone?",
            "name": None,
            "intent": "unknown",
            "clarification": True,
        },
        {
            "input": "Find",
            "name": None,
            "intent": "unknown",
            "clarification": True,
        },
        {
            "input": "Where are they?",
            "name": None,
            "intent": "unknown",
            "clarification": True,
        },
        {
            "input": "Track Rahul",
            "name": "Rahul",
            "intent": "locate_person",
            "clarification": False,
        },
        {
            "input": "Good morning",
            "name": None,
            "intent": "unknown",
            "clarification": False,
        },
    ]

    passed = 0

    print("\n" + "=" * 65)
    print("MCMT NLP PARSER TESTS")
    print("=" * 65)

    for test in test_cases:
        result = parse_with_rules(test["input"])

        success = (
            result.student_name == test["name"]
            and result.intent == test["intent"]
            and result.needs_clarification == test["clarification"]
        )

        if success:
            passed += 1

        print(f"\nInput: {test['input']}")
        print(f"Intent: {result.intent}")
        print(f"Student: {result.student_name}")
        print(f"Clarification: {result.needs_clarification}")
        print(f"Response: {result.message}")
        print(f"Status: {'PASS' if success else 'FAIL'}")

    print("\n" + "=" * 65)
    print(f"RESULT: {passed}/{len(test_cases)} tests passed")
    print("=" * 65)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_tests()
