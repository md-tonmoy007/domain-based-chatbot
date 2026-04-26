import json

import boto3
from botocore.client import Config

from app.core.config import get_settings


class S3StorageClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.bucket = self.settings.s3_bucket
        self._client = (
            boto3.client(
                "s3",
                endpoint_url=self.settings.s3_endpoint_url,
                aws_access_key_id=self.settings.s3_access_key_id,
                aws_secret_access_key=self.settings.s3_secret_access_key,
                region_name=self.settings.s3_region,
                config=Config(signature_version="s3v4"),
            )
            if self.bucket
            and self.settings.s3_endpoint_url
            and self.settings.s3_access_key_id
            and self.settings.s3_secret_access_key
            else None
        )

    def is_configured(self) -> bool:
        return self._client is not None and self.bucket is not None

    def validate(self) -> tuple[bool, str]:
        if not self._client or not self.bucket:
            return False, "S3 bucket storage is not fully configured"
        try:
            self._client.head_bucket(Bucket=self.bucket)
            return True, f"S3 bucket reachable: {self.bucket}"
        except Exception as exc:  # pragma: no cover - network path
            return False, f"S3 connection failed: {exc}"

    def upload_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self._put_object(key=key, body=data, content_type=content_type)
        return key

    def upload_markdown(self, key: str, markdown: str) -> str:
        self._put_object(key=key, body=markdown.encode("utf-8"), content_type="text/markdown; charset=utf-8")
        return key

    def upload_json(self, key: str, payload: dict) -> str:
        self._put_object(
            key=key,
            body=json.dumps(payload, ensure_ascii=True, indent=2).encode("utf-8"),
            content_type="application/json; charset=utf-8",
        )
        return key

    def read_text(self, key: str) -> str:
        if not self._client or not self.bucket:
            raise RuntimeError("S3 bucket storage is not configured")
        response = self._client.get_object(Bucket=self.bucket, Key=key)
        return response["Body"].read().decode("utf-8")

    def read_json(self, key: str) -> dict:
        return json.loads(self.read_text(key))

    def object_url(self, key: str) -> str | None:
        if not self.settings.s3_public_base_url:
            return None
        base = self.settings.s3_public_base_url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = f"https://{base}"
        return f"{base}/{key}"

    def _put_object(self, key: str, body: bytes, content_type: str) -> None:
        if not self._client or not self.bucket:
            raise RuntimeError("S3 bucket storage is not configured")
        self._client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
        )

