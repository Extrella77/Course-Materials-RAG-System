from course_rag.models import Chunk, RetrievalResult
from course_rag.retrieval.bm25 import BM25Retriever
from course_rag.retrieval.hybrid import HybridRetriever


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        file_name="课程.txt",
        file_hash="hash",
        source_type="txt",
        paragraph=1,
        chunk_index=int(chunk_id[-1]),
    )


class StaticRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        return self.results[:top_k]


def make_result(chunk: Chunk, rank: int, strategy: str) -> RetrievalResult:
    return RetrievalResult(
        chunk=chunk,
        score=1.0 / rank,
        rank=rank,
        strategy=strategy,
        vector_rank=rank if strategy == "vector" else None,
        bm25_rank=rank if strategy == "bm25" else None,
    )


def test_bm25_returns_keyword_match_first() -> None:
    chunks = [
        make_chunk("c0", "操作系统负责进程管理。"),
        make_chunk("c1", "TCP 使用三次握手建立连接。"),
    ]

    results = BM25Retriever(chunks).retrieve("TCP 三次握手", top_k=2)

    assert results[0].chunk.chunk_id == "c1"
    assert results[0].bm25_rank == 1


def test_bm25_returns_empty_for_unmatched_query() -> None:
    chunks = [make_chunk("c0", "数据库事务具有原子性。")]

    assert BM25Retriever(chunks).retrieve("天文学星系", top_k=3) == []


def test_hybrid_rrf_rewards_results_present_in_both_lists() -> None:
    chunks = [make_chunk(f"c{i}", f"片段{i}") for i in range(3)]
    vector = StaticRetriever(
        [make_result(chunks[0], 1, "vector"), make_result(chunks[1], 2, "vector")]
    )
    bm25 = StaticRetriever(
        [make_result(chunks[2], 1, "bm25"), make_result(chunks[1], 2, "bm25")]
    )

    results = HybridRetriever(vector, bm25, rrf_k=60).retrieve("问题", top_k=3)

    assert results[0].chunk.chunk_id == "c1"
    assert results[0].vector_rank == 2
    assert results[0].bm25_rank == 2


def test_hybrid_order_is_deterministic_for_ties() -> None:
    chunks = [make_chunk("c0", "片段0"), make_chunk("c1", "片段1")]
    vector = StaticRetriever([make_result(chunks[1], 1, "vector")])
    bm25 = StaticRetriever([make_result(chunks[0], 1, "bm25")])
    retriever = HybridRetriever(vector, bm25)

    first = retriever.retrieve("问题", top_k=2)
    second = retriever.retrieve("问题", top_k=2)

    assert [item.chunk.chunk_id for item in first] == ["c0", "c1"]
    assert [item.chunk.chunk_id for item in first] == [item.chunk.chunk_id for item in second]
