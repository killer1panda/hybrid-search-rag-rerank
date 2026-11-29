"""API integration tests using FastAPI TestClient."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.bm25_index import BM25Index
from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.pipeline import HybridRAGPipeline
from rag.reranker import LexicalOverlapReranker
from rag.vector_store import ChromaVectorStore


def test_api_endpoints_end_to_end(tmp_path: Path) -> None:
    bench_file = tmp_path / "results.json"
    bench_file.write_text(json.dumps({"modes": {}, "reranker_delta_vs_hybrid": {}}), encoding="utf-8")

    settings = Settings(
        chroma_persist_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        collection_name="api_test_kb",
        benchmark_results_path=bench_file,
        openai_api_key="",
    )
    pipeline = HybridRAGPipeline(
        settings=settings,
        embedder=HashEmbedder(dimension=384),
        vector_store=ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.collection_name,
        ),
        bm25_index=BM25Index(persist_path=settings.bm25_index_path),
        reranker=LexicalOverlapReranker(),
    )
    app = create_app(pipeline=pipeline, settings=settings, auto_ingest_sample=False)

    with TestClient(app) as client:
        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "RerankLab" in r_dash.text

        r_ingest = client.post(
            "/ingest",
            json={
                "documents": [
                    {
                        "doc_id": "auth-1",
                        "title": "Auth Standards",
                        "category": "security",
                        "content": "## Webhook HMAC\nVerify X-Signature-256 using hmac.compare_digest.",
                    }
                ]
            },
        )
        assert r_ingest.status_code == 200
        assert r_ingest.json()["chunks_indexed"] == 1

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["indexed_chunks"] == 1

        r_docs = client.get("/documents")
        assert r_docs.status_code == 200
        assert r_docs.json()[0]["doc_id"] == "auth-1"

        r_doc_detail = client.get("/documents/auth-1")
        assert r_doc_detail.status_code == 200
        assert r_doc_detail.json()["chunk_count"] == 1
        assert r_doc_detail.json()["chunks"][0]["section"] == "Webhook HMAC"

        r_doc_missing = client.get("/documents/nonexistent")
        assert r_doc_missing.status_code == 404

        r_search = client.post(
            "/search",
            json={"query": "X-Signature-256 hmac.compare_digest", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["doc_id"] == "auth-1"

        r_cmp = client.post(
            "/compare",
            json={"query": "X-Signature-256", "top_k": 3, "candidate_k": 5},
        )
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["after_rerank"]) == 1

        r_ans = client.post("/rag/answer", json={"query": "How should webhooks verify signatures?"})
        assert r_ans.status_code == 200
        assert "[1]" in r_ans.json()["answer"]

        r_bench = client.get("/benchmarks")
        assert r_bench.status_code == 200
