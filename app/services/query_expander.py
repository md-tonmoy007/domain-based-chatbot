from app.core.config import get_settings
from app.services.query_preprocessor import ProcessedQuery


SYNONYM_MAP = {
    "requirement": ["needed", "eligibility"],
    "ielts": ["english proficiency", "english test"],
    "tuition": ["tuition fee", "study cost"],
    "deadline": ["closing date", "last date"],
    "visa": ["student visa", "entry permit"],
}


class QueryExpander:
    def __init__(self) -> None:
        self.settings = get_settings()

    def expand(self, question: str, processed: ProcessedQuery, limit: int | None = None) -> list[str]:
        max_variants = limit or self.settings.query_max_semantic_variants
        queries = [processed.normalized_query]
        alt_terms: list[str] = []
        for token in processed.keyword_tokens:
            alt_terms.extend(SYNONYM_MAP.get(token, []))
        for phrase in processed.keyword_phrases:
            alt_terms.extend(SYNONYM_MAP.get(phrase, []))

        if processed.keyword_tokens:
            joined = " ".join(processed.keyword_tokens)
            queries.append(f"what are the {joined}")

        if alt_terms:
            queries.append("do i need " + alt_terms[0])
        if len(alt_terms) > 1:
            queries.append("is " + alt_terms[1] + " needed")

        unique: list[str] = []
        for query in queries:
            candidate = " ".join(query.split())
            if candidate and candidate not in unique:
                unique.append(candidate)
        return unique[:max_variants]
