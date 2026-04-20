import re
from dataclasses import dataclass

from app.core.config import get_settings
from app.utils.text import clean_text


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "for",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "or",
    "should",
    "tell",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
}

PHRASE_CANDIDATES = (
    "english proficiency",
    "tuition fee",
    "application deadline",
    "living cost",
    "visa requirement",
    "entry requirement",
)

WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(slots=True)
class ProcessedQuery:
    normalized_query: str
    keyword_tokens: list[str]
    keyword_phrases: list[str]

    @property
    def keyword_terms(self) -> list[str]:
        ordered = [*self.keyword_phrases, *self.keyword_tokens]
        unique: list[str] = []
        for term in ordered:
            if term not in unique:
                unique.append(term)
        return unique


class QueryPreprocessor:
    def __init__(self) -> None:
        self.settings = get_settings()

    def process(self, question: str) -> ProcessedQuery:
        normalized = clean_text(question.lower())
        phrases = [phrase for phrase in PHRASE_CANDIDATES if phrase in normalized]

        tokens: list[str] = []
        for token in WORD_RE.findall(normalized):
            if token in STOPWORDS:
                continue
            if len(token) < 3 and token not in {"uk", "qa"}:
                continue
            simplified = self._normalize_token(token)
            if simplified and simplified not in tokens:
                tokens.append(simplified)

        filtered_tokens = [
            token
            for token in tokens
            if not any(token in phrase.split() for phrase in phrases)
        ]
        return ProcessedQuery(
            normalized_query=normalized,
            keyword_tokens=filtered_tokens[: self.settings.query_max_keywords],
            keyword_phrases=phrases[:2],
        )

    def _normalize_token(self, token: str) -> str:
        if token in {"ielts"}:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("ments") and len(token) > 7:
            return token[:-1]
        if token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
            return token[:-1]
        return token
