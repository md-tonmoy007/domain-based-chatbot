from urllib.parse import urlparse, urlunparse


NON_CONTENT_EXTENSIONS = {
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".bmp",
    ".pdf",
    ".zip",
    ".xml",
    ".json",
    ".css",
    ".js",
    ".rss",
    ".atom",
    ".txt",
}

NON_CONTENT_SEGMENTS = {
    "cdn-cgi",
    "wp-json",
    "feed",
    "rss",
    "api",
    "assets",
    "images",
    "static",
}


def normalize_domain(domain: str) -> str:
    candidate = domain.strip()
    if not candidate:
        raise ValueError("Domain must not be empty")
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if not parsed.netloc:
        raise ValueError("Domain must include a valid host")
    path = parsed.path.rstrip("/") or ""
    return urlunparse((parsed.scheme or "https", parsed.netloc.lower(), path, "", "", ""))


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    path = parsed.path or "/"
    normalized_path = path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            normalized_path,
            "",
            parsed.query,
            "",
        )
    )


def domain_from_url(url: str) -> str:
    return urlparse(url).netloc.lower()


def is_content_url(url: str) -> bool:
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    path = parsed.path.lower()
    for extension in NON_CONTENT_EXTENSIONS:
        if path.endswith(extension):
            return False
    segments = [segment for segment in path.split("/") if segment]
    return not any(segment in NON_CONTENT_SEGMENTS for segment in segments)

