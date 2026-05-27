"""
DocumentStore — SQLite-backed versioned document storage for TemporalRAG.

Stores documents with full version history, supports point-in-time queries,
and manages chunk persistence alongside embeddings.
"""

import io
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

DB_PATH = Path(__file__).parent.parent / "data" / "vector_store" / "temporal.db"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class DocumentVersion:
    doc_id: str
    version_id: str
    timestamp: datetime
    content: str
    chunks: list[str] = field(default_factory=list)
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    version_id: str
    chunk_index: int
    content: str
    timestamp: datetime


# ─── DocumentStore ────────────────────────────────────────────────────────────

class DocumentStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id      TEXT NOT NULL,
                version_id  TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                content     TEXT NOT NULL,
                supersedes      TEXT,
                superseded_by   TEXT,
                title       TEXT,
                source      TEXT,
                PRIMARY KEY (doc_id, version_id)
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id    TEXT PRIMARY KEY,
                doc_id      TEXT NOT NULL,
                version_id  TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id    TEXT PRIMARY KEY,
                embedding   BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_ver
                ON chunks (doc_id, version_id);
            CREATE INDEX IF NOT EXISTS idx_docs_doc_id
                ON documents (doc_id);
        """)
        self._conn.commit()

    # ─── Ingest ───────────────────────────────────────────────────────────────

    def ingest(
        self,
        doc_id: str,
        version_id: str,
        content: str,
        timestamp: str,          # ISO date string YYYY-MM-DD
        supersedes: Optional[str] = None,
        title: Optional[str] = None,
        source: Optional[str] = None,
    ) -> DocumentVersion:
        """Store a document version and chunk it. Returns the DocumentVersion."""
        ts = _parse_date(timestamp)

        # Update previous version's superseded_by pointer
        if supersedes:
            self._conn.execute(
                "UPDATE documents SET superseded_by = ? WHERE doc_id = ? AND version_id = ?",
                (version_id, doc_id, supersedes),
            )

        self._conn.execute(
            """INSERT OR REPLACE INTO documents
               (doc_id, version_id, timestamp, content, supersedes, superseded_by, title, source)
               VALUES (?, ?, ?, ?, ?, NULL, ?, ?)""",
            (doc_id, version_id, ts.isoformat(), content, supersedes, title, source),
        )

        # Chunk and store
        chunk_texts = _chunk_text(content)
        for idx, chunk_text in enumerate(chunk_texts):
            chunk_id = f"{doc_id}__{version_id}__c{idx:04d}"
            self._conn.execute(
                """INSERT OR REPLACE INTO chunks
                   (chunk_id, doc_id, version_id, chunk_index, content, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (chunk_id, doc_id, version_id, idx, chunk_text, ts.isoformat()),
            )

        self._conn.commit()

        return DocumentVersion(
            doc_id=doc_id,
            version_id=version_id,
            timestamp=ts,
            content=content,
            chunks=chunk_texts,
            supersedes=supersedes,
            superseded_by=None,
        )

    # ─── Retrieval ────────────────────────────────────────────────────────────

    def get_version(self, doc_id: str, version_id: str) -> Optional[DocumentVersion]:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ? AND version_id = ?",
            (doc_id, version_id),
        ).fetchone()
        return self._row_to_version(row) if row else None

    def get_latest(self, doc_id: str) -> Optional[DocumentVersion]:
        """Return the most recent version (no superseded_by set)."""
        row = self._conn.execute(
            """SELECT * FROM documents
               WHERE doc_id = ? AND superseded_by IS NULL
               ORDER BY timestamp DESC LIMIT 1""",
            (doc_id,),
        ).fetchone()
        return self._row_to_version(row) if row else None

    def get_at_time(self, doc_id: str, timestamp: str) -> Optional[DocumentVersion]:
        """Return the version that was current at the given timestamp."""
        ts = _parse_date(timestamp)
        row = self._conn.execute(
            """SELECT * FROM documents
               WHERE doc_id = ? AND timestamp <= ?
               ORDER BY timestamp DESC LIMIT 1""",
            (doc_id, ts.isoformat()),
        ).fetchone()
        return self._row_to_version(row) if row else None

    def get_all_versions(self, doc_id: str) -> list[DocumentVersion]:
        rows = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ? ORDER BY timestamp ASC",
            (doc_id,),
        ).fetchall()
        return [self._row_to_version(r) for r in rows]

    def get_version_timeline(self, doc_id: str) -> list[tuple[datetime, str]]:
        rows = self._conn.execute(
            "SELECT timestamp, version_id FROM documents WHERE doc_id = ? ORDER BY timestamp ASC",
            (doc_id,),
        ).fetchall()
        return [(_parse_date(r["timestamp"]), r["version_id"]) for r in rows]

    def list_docs(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT doc_id FROM documents ORDER BY doc_id"
        ).fetchall()
        return [r["doc_id"] for r in rows]

    def get_chunks(self, doc_id: str, version_id: str) -> list[Chunk]:
        rows = self._conn.execute(
            """SELECT * FROM chunks WHERE doc_id = ? AND version_id = ?
               ORDER BY chunk_index""",
            (doc_id, version_id),
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_all_chunks_for_doc(self, doc_id: str) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY version_id, chunk_index",
            (doc_id,),
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return self._row_to_chunk(row) if row else None

    # ─── Embeddings ──────────────────────────────────────────────────────────

    def save_embedding(self, chunk_id: str, embedding: np.ndarray) -> None:
        buf = io.BytesIO()
        np.save(buf, embedding)
        self._conn.execute(
            "INSERT OR REPLACE INTO embeddings (chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, buf.getvalue()),
        )
        self._conn.commit()

    def get_embedding(self, chunk_id: str) -> Optional[np.ndarray]:
        row = self._conn.execute(
            "SELECT embedding FROM embeddings WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if not row:
            return None
        return np.load(io.BytesIO(row["embedding"]))

    def get_all_embeddings(self, doc_id: str, version_id: str) -> dict[str, np.ndarray]:
        """Return {chunk_id: embedding} for all chunks in a version."""
        chunk_ids = [
            r["chunk_id"]
            for r in self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ? AND version_id = ?",
                (doc_id, version_id),
            ).fetchall()
        ]
        result = {}
        for cid in chunk_ids:
            emb = self.get_embedding(cid)
            if emb is not None:
                result[cid] = emb
        return result

    def has_embeddings(self, doc_id: str, version_id: str) -> bool:
        row = self._conn.execute(
            """SELECT COUNT(*) as n FROM embeddings e
               JOIN chunks c ON e.chunk_id = c.chunk_id
               WHERE c.doc_id = ? AND c.version_id = ?""",
            (doc_id, version_id),
        ).fetchone()
        return row["n"] > 0

    # ─── All-chunks embedding retrieval ──────────────────────────────────────

    def get_all_embedded_chunks(self) -> list[tuple[Chunk, np.ndarray]]:
        """Return every chunk that has an embedding — used for retrieval."""
        rows = self._conn.execute(
            """SELECT c.*, e.embedding FROM chunks c
               JOIN embeddings e ON c.chunk_id = e.chunk_id
               ORDER BY c.doc_id, c.version_id, c.chunk_index"""
        ).fetchall()
        result = []
        for row in rows:
            chunk = Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                version_id=row["version_id"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                timestamp=_parse_date(row["timestamp"]),
            )
            emb = np.load(io.BytesIO(row["embedding"]))
            result.append((chunk, emb))
        return result

    # ─── Stats ───────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        n_docs = self._conn.execute("SELECT COUNT(DISTINCT doc_id) FROM documents").fetchone()[0]
        n_versions = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        n_chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_embedded = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return {
            "n_docs": n_docs,
            "n_versions": n_versions,
            "n_chunks": n_chunks,
            "n_embedded": n_embedded,
        }

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _row_to_version(self, row: sqlite3.Row) -> DocumentVersion:
        chunks_rows = self._conn.execute(
            "SELECT content FROM chunks WHERE doc_id = ? AND version_id = ? ORDER BY chunk_index",
            (row["doc_id"], row["version_id"]),
        ).fetchall()
        return DocumentVersion(
            doc_id=row["doc_id"],
            version_id=row["version_id"],
            timestamp=_parse_date(row["timestamp"]),
            content=row["content"],
            chunks=[r["content"] for r in chunks_rows],
            supersedes=row["supersedes"],
            superseded_by=row["superseded_by"],
        )

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            version_id=row["version_id"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            timestamp=_parse_date(row["timestamp"]),
        )

    def close(self) -> None:
        self._conn.close()


# ─── Corpus ingestion helper ─────────────────────────────────────────────────

def ingest_corpus(corpus_dir: Path, store: DocumentStore) -> int:
    """Walk the corpus directory and ingest every versioned document."""
    ingested = 0
    for doc_dir in sorted(corpus_dir.iterdir()):
        if not doc_dir.is_dir():
            continue
        meta_file = doc_dir / "metadata.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        doc_id = meta["doc_id"]
        title = meta.get("title", doc_id)
        source = meta.get("source", "unknown")

        for ver in meta["versions"]:
            version_id = ver["version_id"]
            ts = ver["timestamp"]
            fname = doc_dir / ver["filename"]
            if not fname.exists():
                continue
            content = fname.read_text(encoding="utf-8", errors="replace")
            store.ingest(
                doc_id=doc_id,
                version_id=version_id,
                content=content,
                timestamp=ts,
                supersedes=ver.get("supersedes"),
                title=title,
                source=source,
            )
            ingested += 1

    return ingested


# ─── Internal chunking ───────────────────────────────────────────────────────

def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(start + 1, end - overlap)
    return chunks


def _parse_date(ts: str) -> datetime:
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(ts[:19], fmt[:len(ts[:19].replace("+",""))])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return datetime(2020, 1, 1, tzinfo=timezone.utc)


# ─── CLI test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    corpus_dir = Path(__file__).parent.parent / "data" / "corpus"

    store = DocumentStore()

    if "--ingest" in sys.argv:
        print(f"Ingesting corpus from {corpus_dir}...")
        n = ingest_corpus(corpus_dir, store)
        print(f"Ingested {n} document versions")

    stats = store.stats()
    print(f"\nDocumentStore stats: {json.dumps(stats, indent=2)}")

    docs = store.list_docs()
    print(f"\nDocument list ({len(docs)} docs):")
    for doc_id in docs[:5]:
        timeline = store.get_version_timeline(doc_id)
        latest = store.get_latest(doc_id)
        print(f"  {doc_id}: {len(timeline)} versions | latest={latest.version_id if latest else 'none'}")
        for dt, vid in timeline:
            print(f"    {vid}: {dt.date()}")
