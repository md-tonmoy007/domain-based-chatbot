from datetime import datetime, timezone

from firecrawl import FirecrawlApp

from app.core.config import get_settings
from app.models.documents import PageDocument
from app.utils.ids import stable_hash
from app.utils.url import domain_from_url, is_content_url, normalize_domain, normalize_url


class FirecrawlClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.enabled = bool(settings.firecrawl_api_key)
        self._client = (
            FirecrawlApp(api_key=settings.firecrawl_api_key)
            if settings.firecrawl_api_key
            else None
        )

    def is_configured(self) -> bool:
        return self._client is not None

    def validate(self) -> tuple[bool, str]:
        if not self._client:
            return False, "FIRECRAWL_API_KEY is not configured"
        try:
            result = self._client.scrape_url(
                "https://example.com", params={"formats": ["markdown"]}
            )
            if result:
                return True, "Firecrawl scrape check succeeded"
            return False, "Firecrawl scrape check returned no data"
        except Exception as exc:  # pragma: no cover - network path
            return False, f"Firecrawl connection failed: {exc}"

    def crawl_domain(self, domain: str, max_pages: int | None = None) -> list[PageDocument]:
        if not self._client:
            raise RuntimeError("FIRECRAWL_API_KEY is not configured")

        normalized_domain = normalize_domain(domain)
        response = self._client.crawl_url(
            normalized_domain,
            params={
                "limit": max_pages,
                "scrapeOptions": {"formats": ["markdown"]},
            },
        )
        pages: list[PageDocument] = []
        for page in response.get("data", []):
            page_url = page.get("metadata", {}).get("sourceURL") or page.get("url")
            markdown = page.get("markdown") or page.get("content") or ""
            if not page_url or not markdown:
                continue
            normalized_url = normalize_url(page_url)
            if domain_from_url(normalized_url) != domain_from_url(normalized_domain):
                continue
            if not is_content_url(normalized_url):
                continue
            normalized_markdown = markdown.strip()
            if not normalized_markdown:
                continue
            title = (
                page.get("metadata", {}).get("title")
                or page.get("title")
                or normalized_url.rsplit("/", 1)[-1]
                or domain_from_url(normalized_url)
            )
            pages.append(
                PageDocument(
                    doc_id=stable_hash(normalized_url),
                    domain=domain_from_url(normalized_url),
                    url=normalized_url,
                    canonical_url=normalized_url,
                    title=title,
                    markdown=normalized_markdown,
                    page_hash=stable_hash(normalized_markdown),
                    last_crawled_at=datetime.now(timezone.utc).isoformat(),
                )
            )
        unique_pages: dict[str, PageDocument] = {}
        for page in pages:
            unique_pages[page.doc_id] = page
        return list(unique_pages.values())
