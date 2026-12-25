from course_rag.indexing.manifest import IndexedFile, compute_corpus_id


def test_corpus_id_is_independent_of_file_order() -> None:
    files = [
        IndexedFile(file_name="b.txt", file_hash="b", size_bytes=2),
        IndexedFile(file_name="a.txt", file_hash="a", size_bytes=1),
    ]

    first = compute_corpus_id(files, 400, 80, "embedding")
    second = compute_corpus_id(list(reversed(files)), 400, 80, "embedding")

    assert first == second


def test_corpus_id_changes_with_chunk_configuration() -> None:
    files = [IndexedFile(file_name="a.txt", file_hash="a", size_bytes=1)]

    assert compute_corpus_id(files, 400, 80, "embedding") != compute_corpus_id(
        files, 600, 100, "embedding"
    )


def test_corpus_id_changes_with_index_format() -> None:
    files = [IndexedFile(file_name="a.txt", file_hash="a", size_bytes=1)]

    assert compute_corpus_id(
        files, 400, 80, "embedding", index_format_version=1
    ) != compute_corpus_id(files, 400, 80, "embedding", index_format_version=2)
