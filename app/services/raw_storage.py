from urllib.parse import urlparse

from app.clients.s3_client import S3StorageClient
from app.models.documents import PageDocument
from app.utils.ids import stable_hash
from app.utils.url import domain_from_url, normalize_domain


class RawPageStorageService:
    def __init__(self) -> None:
        self.s3 = S3StorageClient()

    def archive_page(
        self,
        page: PageDocument,
        crawl_job_id: str,
        requested_domain: str,
    ) -> dict[str, str | None]:
        if not self.s3.is_configured():
            raise RuntimeError("S3 bucket storage is not configured")

        markdown_key, metadata_key = self.build_object_keys(
            page,
            crawl_job_id,
            requested_domain,
        )

        self.s3.upload_markdown(markdown_key, page.markdown)
        self.s3.upload_json(
            metadata_key,
            {
                "doc_id": page.doc_id,
                "domain": page.domain,
                "url": page.url,
                "canonical_url": page.canonical_url,
                "title": page.title,
                "page_hash": page.page_hash,
                "last_crawled_at": page.last_crawled_at,
                "crawl_job_id": crawl_job_id,
            },
        )

        return {
            "raw_markdown_key": markdown_key,
            "raw_metadata_key": metadata_key,
            "raw_markdown_url": self.s3.object_url(markdown_key),
            "raw_metadata_url": self.s3.object_url(metadata_key),
        }

    def build_object_keys(
        self,
        page: PageDocument,
        crawl_job_id: str,
        requested_domain: str,
    ) -> tuple[str, str]:
        domain_folder = domain_from_url(normalize_domain(requested_domain)).replace(":", "_")
        file_stem = self._url_file_stem(page.url)
        base_key = f"raw_pages/{crawl_job_id}/{domain_folder}/{file_stem}"
        markdown_key = f"{base_key}.md"
        metadata_key = f"{base_key}.json"
        return markdown_key, metadata_key

    def get_page_content(self, markdown_key: str, metadata_key: str | None = None) -> dict:
        result = {"markdown": self.s3.read_text(markdown_key)}
        if metadata_key:
            result["metadata"] = self.s3.read_json(metadata_key)
        return result

    def _url_file_stem(self, url: str) -> str:
        parsed = urlparse(url)
        segments = [segment for segment in parsed.path.split("/") if segment]
        slug_parts = segments or ["index"]
        slug = "-".join(self._sanitize_segment(part) for part in slug_parts if part)
        slug = slug[:160].strip("-") or "index"
        if parsed.query:
            slug = f"{slug}-{stable_hash(url)[:10]}"
        return slug

    def _sanitize_segment(self, value: str) -> str:
        sanitized = []
        for char in value.lower():
            if char.isalnum():
                sanitized.append(char)
            else:
                sanitized.append("-")
        collapsed = "".join(sanitized).strip("-")
        while "--" in collapsed:
            collapsed = collapsed.replace("--", "-")
        return collapsed or "index"
