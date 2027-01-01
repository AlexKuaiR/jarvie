"""Optional local similarity search for explicit voice recall."""

import logging
from functools import lru_cache

from . import store

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model(cache: str):
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL, cache_dir=cache, local_files_only=True)


def related(query: str, cache: str) -> list[tuple[int, int]]:
    """Return at most two non-sensitive suggestions. Keyword recall works independently."""
    try:
        import numpy as np

        with store._read() as conn:
            rows = conn.execute(
                f"""SELECT m.id, m.revision, m.summary, e.vector
                    FROM memories m LEFT JOIN memory_embeddings e
                    ON e.memory_id=m.id AND e.revision=m.revision AND e.model=?
                    WHERE {store._LIVE}""",
                (MODEL, store._ts(), False),
            ).fetchall()
        if not rows:
            return []
        model = _model(cache)
        missing = [r for r in rows if r["vector"] is None]
        vectors = {
            r["id"]: np.frombuffer(r["vector"], dtype="<f4")
            for r in rows
            if r["vector"] is not None
        }
        if missing:
            encoded = model.embed([r["summary"] for r in missing])
            for r, v in zip(missing, encoded, strict=True):
                vectors[r["id"]] = v.astype("<f4")
            # Never put a stale vector back after a concurrent correction or deletion.
            with store._write() as conn:
                conn.executemany(
                    f"""INSERT OR REPLACE INTO memory_embeddings
                        SELECT m.id, m.revision, ?, ? FROM memories m
                        WHERE m.id=? AND m.revision=? AND {store._LIVE}""",
                    [
                        (
                            MODEL,
                            vectors[r["id"]].tobytes(),
                            r["id"],
                            r["revision"],
                            store._ts(),
                            False,
                        )
                        for r in missing
                    ],
                )

        # MiniLM returns unit vectors, so their dot product is cosine similarity.
        q = next(iter(model.embed([query])))
        scored = ((float(vectors[r["id"]] @ q), r["id"], r["revision"]) for r in rows)
        # An invalid score must not take a top slot or serve as the runner-up.
        ranked = sorted((s for s in scored if np.isfinite(s[0])), reverse=True)
        matches = []
        for score, mid, revision in ranked[:2]:
            # Accept a weaker match only if it clearly beats a runner-up.
            if score < 0.45 and not (
                len(ranked) > 1 and score >= 0.30 and score - ranked[1][0] >= 0.15
            ):
                break
            matches.append((mid, revision))
        return matches
    except Exception as exc:
        log.warning("Semantic recall unavailable (%s), using keywords", type(exc).__name__)
        return []
