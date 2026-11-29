from pathlib import Path

import pytest

from slurmsage.adapters.sqlite_store import IncompatibleIndexError, SqliteVecStore
from slurmsage.domain.models import Chunk
from slurmsage.domain.ports import ChunkStore


def _chunk(n: int, text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"https://slurm.schedmd.com/sbatch.html::s{n}::c0",
        source_url=f"https://slurm.schedmd.com/sbatch.html#S{n}",
        doc_title="sbatch",
        section=f"SECTION {n}",
        text=text or f"text {n}",
    )


def _store(tmp_path: Path, model: str = "model-a") -> SqliteVecStore:
    return SqliteVecStore(tmp_path / "index.sqlite3", embedding_model=model)


def test_is_a_chunk_store(tmp_path: Path) -> None:
    assert isinstance(_store(tmp_path), ChunkStore)


def test_search_returns_nearest_chunks_first_with_similarity(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert([_chunk(1), _chunk(2), _chunk(3)], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    results = store.search([1.0, 0.1], k=2)

    assert [r.chunk for r in results] == [_chunk(1), _chunk(3)]
    assert results[0].score == pytest.approx(0.995, abs=1e-3)
    assert results[0].score > results[1].score


def test_upsert_replaces_an_existing_chunk_instead_of_duplicating_it(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert([_chunk(1, "old")], [[1.0, 0.0]])

    store.upsert([_chunk(1, "new")], [[0.0, 1.0]])

    [result] = store.search([0.0, 1.0], k=5)
    assert result.chunk.text == "new"
    assert result.score == pytest.approx(1.0)


def test_content_hashes_reflect_stored_chunks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert([_chunk(1), _chunk(2)], [[1.0, 0.0], [0.0, 1.0]])

    assert store.content_hashes() == {
        _chunk(1).chunk_id: _chunk(1).content_hash,
        _chunk(2).chunk_id: _chunk(2).content_hash,
    }


def test_delete_removes_chunks_from_search_and_hashes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert([_chunk(1), _chunk(2)], [[1.0, 0.0], [0.0, 1.0]])

    store.delete([_chunk(1).chunk_id])

    assert [r.chunk for r in store.search([1.0, 0.0], k=5)] == [_chunk(2)]
    assert list(store.content_hashes()) == [_chunk(2).chunk_id]


def test_index_persists_across_reopen(tmp_path: Path) -> None:
    _store(tmp_path).upsert([_chunk(1)], [[1.0, 0.0]])

    reopened = _store(tmp_path)

    assert [r.chunk for r in reopened.search([1.0, 0.0], k=1)] == [_chunk(1)]


def test_empty_store_returns_no_results(tmp_path: Path) -> None:
    assert _store(tmp_path).search([1.0, 0.0], k=3) == []


def test_reopening_with_another_embedding_model_is_refused(tmp_path: Path) -> None:
    _store(tmp_path, model="model-a").upsert([_chunk(1)], [[1.0, 0.0]])

    with pytest.raises(IncompatibleIndexError, match="model-a"):
        _store(tmp_path, model="model-b")


def test_vectors_with_another_dimension_are_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.upsert([_chunk(1)], [[1.0, 0.0]])

    with pytest.raises(IncompatibleIndexError, match="dimension"):
        store.upsert([_chunk(2)], [[1.0, 0.0, 0.0]])


def _keyword_store(tmp_path: Path) -> SqliteVecStore:
    store = _store(tmp_path)
    store.upsert(
        [
            _chunk(1, "--mem=<size> Specify the real memory required per node."),
            _chunk(2, "Job arrays offer a mechanism for submitting many similar jobs."),
            _chunk(3, "memory memory memory: memory limits are enforced per job step."),
        ],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )
    return store


def test_keyword_search_ranks_by_bm25(tmp_path: Path) -> None:
    results = _keyword_store(tmp_path).keyword_search("memory per node", k=5)

    assert [r.chunk.chunk_id for r in results] == [_chunk(1).chunk_id, _chunk(3).chunk_id]
    assert results[0].score > results[1].score


def test_keyword_search_matches_word_variants(tmp_path: Path) -> None:
    [result] = _keyword_store(tmp_path).keyword_search("how to submit an array", k=5)

    assert result.chunk.chunk_id == _chunk(2).chunk_id


def test_keyword_search_tolerates_fts_syntax_in_user_input(tmp_path: Path) -> None:
    store = _keyword_store(tmp_path)

    results = store.keyword_search('what is "--mem=<size>"? (NOT) AND * :', k=5)

    assert results[0].chunk.chunk_id == _chunk(1).chunk_id


def test_keyword_search_with_no_words_returns_nothing(tmp_path: Path) -> None:
    assert _keyword_store(tmp_path).keyword_search("?!", k=5) == []


def test_keyword_search_ignores_conversational_stopwords(tmp_path: Path) -> None:
    store = _keyword_store(tmp_path)
    store.upsert([_chunk(9, "How do I do it? How can I see my thing?")], [[0.5, 0.5]])

    results = store.keyword_search("How do I set the memory for my job?", k=5)

    assert _chunk(9).chunk_id not in [r.chunk.chunk_id for r in results]
    assert results[0].chunk.chunk_id in {_chunk(1).chunk_id, _chunk(3).chunk_id}


def test_query_made_only_of_stopwords_returns_nothing(tmp_path: Path) -> None:
    store = _keyword_store(tmp_path)
    store.upsert([_chunk(9, "How do I do it?")], [[0.5, 0.5]])

    assert store.keyword_search("how do I", k=5) == []


def test_keyword_search_follows_upserts_and_deletes(tmp_path: Path) -> None:
    store = _keyword_store(tmp_path)

    store.upsert([_chunk(1, "now about gpus")], [[1.0, 0.0]])
    store.delete([_chunk(3).chunk_id])

    assert store.keyword_search("memory", k=5) == []
    assert [r.chunk.text for r in store.keyword_search("gpus", k=5)] == ["now about gpus"]


def test_index_built_before_keyword_search_is_backfilled_on_open(tmp_path: Path) -> None:
    import sqlite3

    _keyword_store(tmp_path).close()
    with sqlite3.connect(tmp_path / "index.sqlite3") as db:  # simulate an older index
        db.execute("DROP TABLE chunks_fts")

    results = _store(tmp_path).keyword_search("arrays", k=5)

    assert [r.chunk.chunk_id for r in results] == [_chunk(2).chunk_id]


def test_chunks_and_vectors_must_match_in_length(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="2 chunks but 1 vectors"):
        _store(tmp_path).upsert([_chunk(1), _chunk(2)], [[1.0, 0.0]])
