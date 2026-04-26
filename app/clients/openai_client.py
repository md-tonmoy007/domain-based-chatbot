import base64

from openai import OpenAI

from app.core.config import get_settings
from app.models.documents import DraftChunk
from app.utils.text import clean_text


SUMMARY_SYSTEM_PROMPT = (
    "You create concise retrieval-oriented summaries for website pages. "
    "Focus on what the page is about, the key topics on it, and what user questions it can answer."
)

PDF_DOCUMENT_SUMMARY_PROMPT = (
    "You create concise retrieval-oriented summaries for PDF documents. "
    "Focus on what the document covers, its key topics, and what questions it can answer."
)

PDF_SECTION_SUMMARY_PROMPT = (
    "You create concise retrieval-oriented summaries for sections of PDF documents. "
    "Focus on what this section covers, its key points, and what questions it can answer."
)

IMAGE_DESCRIPTION_PROMPT = (
    "Describe this image concisely for search and retrieval. "
    "Focus on the content shown, any data or figures presented, labels, and key takeaways. "
    "Be specific and factual."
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

    def summarize_pdf_document(self, title: str, condensed_text: str) -> str:
        if not self._client:
            return clean_text(condensed_text[:800])
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
            temperature=0,
            messages=[
                {"role": "system", "content": PDF_DOCUMENT_SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": f"Title: {title}\n\nDocument content:\n{condensed_text[:12000]}",
                },
            ],
        )
        return clean_text(response.choices[0].message.content or condensed_text[:800])

    def summarize_pdf_section(
        self,
        section_title: str,
        heading_path: list[str],
        text: str,
    ) -> str:
        if not self._client:
            return clean_text(text[:800])
        breadcrumb = " > ".join(heading_path) if heading_path else section_title
        response = self._client.chat.completions.create(
            model=self._settings.llm_model,
            temperature=0,
            messages=[
                {"role": "system", "content": PDF_SECTION_SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Section: {breadcrumb}\n\nSection content:\n{text[:12000]}"
                    ),
                },
            ],
        )
        return clean_text(response.choices[0].message.content or text[:800])

    def describe_image(self, image_bytes: bytes, context: str = "") -> str:
        if not self._client:
            return "[Image - no description available]"
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        content: list[dict] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "auto"},
            },
        ]
        if context:
            content.append({"type": "text", "text": f"Context: {context}"})
        try:
            response = self._client.chat.completions.create(
                model=self._settings.llm_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": IMAGE_DESCRIPTION_PROMPT},
                    {"role": "user", "content": content},
                ],
            )
            return clean_text(response.choices[0].message.content or "[Image]")
        except Exception:
            return "[Image - description unavailable]"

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

