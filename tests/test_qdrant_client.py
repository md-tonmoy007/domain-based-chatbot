import app.clients.qdrant_client as qdrant_module
from app.core.config import get_settings


def test_qdrant_client_uses_configured_timeout(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeHttpxClient:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setenv("QDRANT_TIMEOUT_SECONDS", "17.5")
    monkeypatch.setattr(qdrant_module.httpx, "Client", FakeHttpxClient)
    get_settings.cache_clear()
    try:
        qdrant_module.QdrantServiceClient()
        assert captured["timeout"] == 17.5
    finally:
        get_settings.cache_clear()


def test_ensure_collections_uses_list_endpoint(monkeypatch) -> None:
    requests: list[tuple[str, str, dict | None]] = []

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.content = b"{}"

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class FakeHttpxClient:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def request(self, method: str, path: str, json: dict | None = None) -> FakeResponse:
            requests.append((method, path, json))
            if method == "GET" and path == "/collections":
                return FakeResponse(
                    {"result": {"collections": [{"name": "ingestion-index-table"}]}}
                )
            return FakeResponse({"result": {"status": "ok"}})

    monkeypatch.setattr(qdrant_module.httpx, "Client", FakeHttpxClient)
    get_settings.cache_clear()
    try:
        client = qdrant_module.QdrantServiceClient()
        ensured = client.ensure_collections()
        assert ensured == ["ingestion-index-table", "ingestion-content-table"]
        assert requests == [
            ("GET", "/collections", None),
            (
                "PUT",
                "/collections/ingestion-content-table",
                {"vectors": {"size": 1536, "distance": "Cosine"}},
            ),
        ]
    finally:
        get_settings.cache_clear()


def test_parse_hits_maps_qdrant_response() -> None:
    hits = qdrant_module._parse_hits(
        {
            "result": {
                "points": [
                    {"id": 123, "score": 0.99, "payload": {"doc_id": "abc"}},
                    {
                        "id": "456",
                        "score": 0.5,
                        "payload": {"chunk_id": "chunk-1", "doc_id": "abc"},
                    },
                    {"id": "789", "score": 0.25, "payload": None},
                ]
            }
        }
    )
    assert hits == [
        qdrant_module.QdrantHit(id="abc", score=0.99, payload={"doc_id": "abc"}),
        qdrant_module.QdrantHit(
            id="chunk-1",
            score=0.5,
            payload={"chunk_id": "chunk-1", "doc_id": "abc"},
        ),
        qdrant_module.QdrantHit(id="789", score=0.25, payload=None),
    ]


def test_point_id_is_uuid() -> None:
    point_id = qdrant_module._point_id("doc-123")
    assert point_id == qdrant_module._point_id("doc-123")
    assert len(point_id) == 36
    assert point_id.count("-") == 4
