from app.clients.firecrawl_client import FirecrawlClient
from app.clients.openai_client import OpenAIServiceClient
from app.clients.qdrant_client import QdrantServiceClient
from app.clients.s3_client import S3StorageClient


def main() -> int:
    qdrant = QdrantServiceClient()
    firecrawl = FirecrawlClient()
    openai_client = OpenAIServiceClient()

    qdrant_ok, qdrant_message = qdrant.validate()
    print(f"qdrant: {'ok' if qdrant_ok else 'fail'} - {qdrant_message}")
    if qdrant_ok:
        collections = qdrant.ensure_collections()
        print(f"qdrant collections ensured: {', '.join(collections)}")

    firecrawl_ok, firecrawl_message = firecrawl.validate()
    print(f"firecrawl: {'ok' if firecrawl_ok else 'skip'} - {firecrawl_message}")

    openai_ok, openai_message = openai_client.validate()
    print(f"openai: {'ok' if openai_ok else 'skip'} - {openai_message}")

    s3_ok, s3_message = S3StorageClient().validate()
    print(f"s3: {'ok' if s3_ok else 'skip'} - {s3_message}")

    return 0 if qdrant_ok and s3_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
