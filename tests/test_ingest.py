"""Exercise URL ingestion without a network request or embedding-model download."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.rag.ingestion.ingest import DocumentIngestionPipeline


def _pipeline(embeddings):
    pipeline = DocumentIngestionPipeline.__new__(DocumentIngestionPipeline)
    pipeline.source_detector = SimpleNamespace(detect=lambda _: "html")
    pipeline.url_fetcher = SimpleNamespace(fetch=lambda url: {
        "content": b"<p>Grounded fixture</p>", "content_type": "text/html", "final_url": url,
    })
    pipeline.content_extractor = SimpleNamespace(extract=lambda **_: "Grounded fixture")
    pipeline.text_cleaner = SimpleNamespace(clean=lambda text: text)
    pipeline.chunker = SimpleNamespace(chunk=lambda text: [text])
    pipeline.embedding_model = SimpleNamespace(embed_documents=lambda _: embeddings)
    return pipeline


def test_url_ingestion_emits_text_vector_and_provenance():
    url = "https://example.test/guide"
    rows = _pipeline([np.ones(384)]).process_url("fixture", "Guide", url, "Publisher")
    assert len(rows) == 1 and rows[0]["text"] == "Grounded fixture"
    assert len(rows[0]["embedding"]) == 384
    assert rows[0]["metadata"] == {
        "document_id": "fixture", "document_title": "Guide", "document_type": "html",
        "document_url": url, "final_url": url, "publisher": "Publisher", "chunk_id": 1,
    }


@pytest.mark.parametrize(("embeddings", "message"), [([], "chunk count"), ([np.ones(64)], "Expected 384")])
def test_url_ingestion_rejects_invalid_embedding_shape(embeddings, message):
    with pytest.raises(RuntimeError, match=message):
        _pipeline(embeddings).process_url("fixture", "Guide", "https://example.test/guide")
