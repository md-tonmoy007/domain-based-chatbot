import sqlite3
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.models.documents import ChunkDocument, PageDocument, PdfChunk, PdfSection


class KeywordIndexClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.db_path = Path(self.settings.lexical_index_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def ensure_tables(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS page_lexical USING fts5(
                    doc_id UNINDEXED,
                    domain UNINDEXED,
                    url UNINDEXED,
                    title,
                    summary,
                    heading_text,
                    body_text,
                    tokenize = 'unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunk_lexical USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    domain UNINDEXED,
                    url UNINDEXED,
                    title,
                    heading_text,
                    chunk_text,
                    tokenize = 'unicode61'
                );
                """
            )

    def ensure_pdf_tables(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS pdf_section_lexical USING fts5(
                    section_id UNINDEXED,
                    doc_id UNINDEXED,
                    domain UNINDEXED,
                    title,
                    section_title,
                    summary,
                    heading_text,
                    body_text,
                    tokenize = 'unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS pdf_chunk_lexical USING fts5(
                    chunk_id UNINDEXED,
                    section_id UNINDEXED,
                    doc_id UNINDEXED,
                    domain UNINDEXED,
                    chunk_type UNINDEXED,
                    title,
                    heading_text,
                    chunk_text,
                    tokenize = 'unicode61'
                );
                """
            )

    def validate(self) -> tuple[bool, str]:
        try:
            self.ensure_tables()
            return True, f"Keyword index ready at {self.db_path}"
        except Exception as exc:  # pragma: no cover - local IO path
            return False, f"Keyword index failed: {exc}"

    def replace_page(
        self,
        page: PageDocument,
        summary: str,
        heading_text: str,
        body_text: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM page_lexical WHERE doc_id = ?", (page.doc_id,))
            connection.execute(
                """
                INSERT INTO page_lexical (
                    doc_id, domain, url, title, summary, heading_text, body_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    page.doc_id,
                    page.domain,
                    page.url,
                    page.title,
                    summary,
                    heading_text,
                    body_text,
                ),
            )

    def replace_chunks(self, chunks: list[ChunkDocument]) -> None:
        if not chunks:
            return
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chunk_lexical WHERE doc_id = ?",
                (chunks[0].doc_id,),
            )
            connection.executemany(
                """
                INSERT INTO chunk_lexical (
                    chunk_id, doc_id, domain, url, title, heading_text, chunk_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.domain,
                        chunk.url,
                        chunk.title,
                        " > ".join(chunk.heading_path),
                        chunk.chunk_text,
                    )
                    for chunk in chunks
                ],
            )

    def replace_pdf_section(
        self,
        section: PdfSection,
        summary: str,
        heading_text: str,
        body_text: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM pdf_section_lexical WHERE section_id = ?", (section.section_id,)
            )
            connection.execute(
                """
                INSERT INTO pdf_section_lexical (
                    section_id, doc_id, domain, title, section_title, summary, heading_text, body_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    section.section_id,
                    section.doc_id,
                    section.domain,
                    section.title,
                    section.section_title,
                    summary,
                    heading_text,
                    body_text,
                ),
            )

    def replace_pdf_chunks(self, chunks: list[PdfChunk]) -> None:
        if not chunks:
            return
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM pdf_chunk_lexical WHERE section_id = ?",
                (chunks[0].section_id,),
            )
            connection.executemany(
                """
                INSERT INTO pdf_chunk_lexical (
                    chunk_id, section_id, doc_id, domain, chunk_type, title, heading_text, chunk_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.section_id,
                        chunk.doc_id,
                        chunk.domain,
                        chunk.chunk_type,
                        chunk.title,
                        " > ".join(chunk.heading_path),
                        chunk.chunk_text,
                    )
                    for chunk in chunks
                ],
            )

    def search_pdf_sections(
        self,
        search_terms: list[str],
        domain: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not search_terms:
            return []
        query = self._build_match_query(search_terms)
        sql = """
            SELECT
                section_id,
                doc_id,
                domain,
                title,
                section_title,
                summary,
                heading_text,
                body_text,
                bm25(pdf_section_lexical, 3.0, 2.5, 2.0, 1.5, 1.0) AS rank
            FROM pdf_section_lexical
            WHERE pdf_section_lexical MATCH ?
        """
        params: list[Any] = [query]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        return self._fetch_all(sql, params)

    def search_pdf_chunks(
        self,
        search_terms: list[str],
        section_ids: list[str],
        domain: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not search_terms or not section_ids:
            return []
        query = self._build_match_query(search_terms)
        placeholders = ",".join("?" for _ in section_ids)
        sql = f"""
            SELECT
                chunk_id,
                section_id,
                doc_id,
                domain,
                chunk_type,
                title,
                heading_text,
                chunk_text,
                bm25(pdf_chunk_lexical, 2.5, 1.5, 1.0) AS rank
            FROM pdf_chunk_lexical
            WHERE pdf_chunk_lexical MATCH ?
              AND section_id IN ({placeholders})
        """
        params: list[Any] = [query, *section_ids]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        return self._fetch_all(sql, params)

    def search_pages(
        self,
        search_terms: list[str],
        domain: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not search_terms:
            return []
        query = self._build_match_query(search_terms)
        sql = """
            SELECT
                doc_id,
                domain,
                url,
                title,
                summary,
                heading_text,
                body_text,
                bm25(page_lexical, 3.0, 2.0, 1.5, 1.0) AS rank
            FROM page_lexical
            WHERE page_lexical MATCH ?
        """
        params: list[Any] = [query]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        return self._fetch_all(sql, params)

    def search_chunks(
        self,
        search_terms: list[str],
        doc_ids: list[str],
        domain: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not search_terms or not doc_ids:
            return []
        query = self._build_match_query(search_terms)
        placeholders = ",".join("?" for _ in doc_ids)
        sql = f"""
            SELECT
                chunk_id,
                doc_id,
                domain,
                url,
                title,
                heading_text,
                chunk_text,
                bm25(chunk_lexical, 2.5, 1.5, 1.0, 1.5) AS rank
            FROM chunk_lexical
            WHERE chunk_lexical MATCH ?
              AND doc_id IN ({placeholders})
        """
        params: list[Any] = [query, *doc_ids]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        return self._fetch_all(sql, params)

    def _fetch_all(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        with self._connect() as connection:
            cursor = connection.execute(sql, params)
            rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _build_match_query(self, search_terms: list[str]) -> str:
        sanitized_terms = [term.replace('"', " ").strip() for term in search_terms if term.strip()]
        return " OR ".join(f'"{term}"' if " " in term else term for term in sanitized_terms)
