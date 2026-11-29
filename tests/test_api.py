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


def _make_client_app(tmp_path: Path, auth_token: str = "", rpm: int = 120):
    bench_file = tmp_path / "results.json"
    bench_file.write_text(json.dumps({"modes": {}, "reranker_delta_vs_hybrid": {}}), encoding="utf-8")

    settings = Settings(
        chroma_persist_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        collection_name="api_test_kb",
        benchmark_results_path=bench_file,
        openai_api_key="",
        api_auth_token=auth_token,
        rate_limit_rpm=rpm,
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
    return create_app(pipeline=pipeline, settings=settings, auto_ingest_sample=False)


def test_api_endpoints_end_to_end(tmp_path: Path) -> None:
    app = _make_client_app(tmp_path)

    with TestClient(app) as client:
        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "RerankLab" in r_dash.text
        assert "X-Request-ID" in r_dash.headers
        assert r_dash.headers["X-Content-Type-Options"] == "nosniff"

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

        r_file = client.post(
            "/ingest/file",
            files={"file": ("notes.md", b"## Section A\nStreamed upload test.", "text/markdown")},
            data={"category": "uploaded"},
        )
        assert r_file.status_code == 200
        assert r_file.json()["chunks_indexed"] == 1

        r_bad_file = client.post(
            "/ingest/file",
            files={"file": ("malware.exe", b"binary", "application/octet-stream")},
        )
        assert r_bad_file.status_code == 400

        r_ssrf = client.post(
            "/ingest/url",
            json={"url": "http://169.254.169.254/latest/meta-data/"},
        )
        assert r_ssrf.status_code == 400

        r_health = client.get("/health?deep=true")
        assert r_health.status_code == 200
        assert r_health.json()["indexed_chunks"] == 2
        assert r_health.json()["index_in_sync"] is True

        assert client.head("/health").status_code == 200
        assert client.get("/categories").json() == {"security": 1, "uploaded": 1}

        r_doc_detail = client.get("/documents/auth-1")
        assert r_doc_detail.status_code == 200
        assert r_doc_detail.json()["chunks"][0]["section"] == "Webhook HMAC"

        r_raw = client.get("/documents/auth-1/raw")
        assert r_raw.status_code == 200
        assert "# Auth Standards" in r_raw.text

        assert client.get("/documents/nonexistent").status_code == 404

        r_search = client.post(
            "/search",
            json={"query": "X-Signature-256 hmac.compare_digest", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert r_search.status_code == 200
        assert r_search.json()["results"][0]["doc_id"] == "auth-1"
        assert r_search.json()["cache_hit"] is False

        # Second identical call hits LRU cache
        r_search_cached = client.post(
            "/search",
            json={"query": "X-Signature-256 hmac.compare_digest", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert r_search_cached.json()["cache_hit"] is True

        r_cmp = client.post(
            "/compare",
            json={"query": "X-Signature-256", "top_k": 3, "candidate_k": 5},
        )
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["after_rerank"]) >= 1

        r_ans = client.post("/rag/answer", json={"query": "How should webhooks verify signatures?"})
        assert r_ans.status_code == 200
        assert "[1]" in r_ans.json()["answer"]
        assert 1 in r_ans.json()["verified_citations"]

        assert len(client.get("/history").json()) >= 2
        assert "rag_indexed_chunks 2" in client.get("/metrics").text
        assert client.get("/metrics/json").status_code == 200
        assert client.get("/benchmarks").status_code == 200

        r_proj = client.get("/corpus/projection?query=X-Signature-256")
        assert r_proj.status_code == 200
        proj = r_proj.json()
        assert len(proj["points"]) == 2
        assert "x" in proj["points"][0] and "y" in proj["points"][0] and "z" in proj["points"][0]
        assert proj["query_point"] is not None

        r_del = client.delete("/documents/auth-1")
        assert r_del.status_code == 200
        assert r_del.json()["chunks_removed"] == 1
        assert client.get("/documents/auth-1").status_code == 404


def test_api_auth_and_rate_limit(tmp_path: Path) -> None:
    app = _make_client_app(tmp_path, auth_token="secret-token", rpm=4)
    with TestClient(app) as client:
        unauth = client.post(
            "/ingest",
            json={"documents": [{"title": "T", "content": "Body"}]},
        )
        assert unauth.status_code == 401

        auth_ok = client.post(
            "/ingest",
            headers={"Authorization": "Bearer secret-token"},
            json={"documents": [{"title": "T", "content": "Body"}]},
        )
        assert auth_ok.status_code == 200

        # 2 requests used; 2 more allowed, 5th hits 429
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        limited = client.get("/health")
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
