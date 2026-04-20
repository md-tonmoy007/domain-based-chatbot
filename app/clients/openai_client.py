from openai import OpenAI

from app.core.config import get_settings
from app.models.documents import DraftChunk
from app.utils.text import clean_text


SUMMARY_SYSTEM_PROMPT = (
    "You create concise retrieval-oriented summaries for website pages. "
    "Focus on what the page is about, the key topics on it, and what user questions it can answer."
)

ANSWER_SYSTEM_PROMPT = (
    "Answer questions only from the supplied website context. "
    "Be concise, factual, and cite sources inline using their URLs."
)


class OpenAIServiceClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._settings = settings
        self._client = (
            OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
            if settings.openai_api_key
            else None
        )

    def is_configured(self) -> bool:
        return self._client is not None

    def validate(self) -> tuple[bool, str]:
        if not self._client:
            return False, "OPENAI_API_KEY is not configured"
        try:
            response = self._client.embeddings.create(
                model=self._settings.embedding_model,
                input="healthcheck",
            )
            if response.data:
                return True, (
                    f"OpenAI embedding check succeeded for "
                    f"{self._settings.embedding_model}"
                )
            return False, "OpenAI embedding check returned no vectors"
        except Exception as exc:  # pragma: no cover - network path
            return False, f"OpenAI connection failed: {exc}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self._client:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        response = self._client.embeddings.create(
            model=self._settings.embedding_model,
            input=[clean_text(text) for text in texts],
        )
        return [item.embedding for item in response.data]

    def summarize_page(self, title: str, url: str, markdown: str) -> str:
        if not self._client:
            return clean_text(markdown[:800])
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
            temperature=0,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Title: {title}\nURL: {url}\n\n"
                        f"Page content:\n{markdown[:12000]}"
                    ),
                },
            ],
        )
        return clean_text(response.choices[0].message.content or markdown[:800])

    def answer_question(self, question: str, chunks: list[DraftChunk], sources: list[str]) -> str:
        if not self._client:
            return "\n\n".join(chunk.text for chunk in chunks[:3])
        context_lines: list[str] = []
        for index, chunk in enumerate(chunks):
            source_url = sources[index] if index < len(sources) else ""
            context_lines.append(f"Source: {source_url}\nContent: {chunk.text}")
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
            temperature=0,
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nContext:\n\n" + "\n\n".join(context_lines),
                },
            ],
        )
        return clean_text(response.choices[0].message.content or "")

