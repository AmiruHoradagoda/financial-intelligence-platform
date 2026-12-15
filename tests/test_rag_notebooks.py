"""Offline checks for the imported indexing/retrieval notebook boundaries."""

import ast
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pandas as pd
import pytest
from IPython.core.inputtransformer2 import TransformerManager

FOLDER = Path(__file__).resolve().parents[1] / "notebooks/03_rag_librarian"


def source_cell(index):
    notebook = nbformat.read(FOLDER / "02_hybrid_retrieval.ipynb", 4)
    return next(
        c.source
        for c in notebook.cells
        if c.metadata.get("imported_source_cell") == index
    )


def define_function(index, namespace):
    nodes = [
        node
        for node in ast.parse(source_cell(index)).body
        if isinstance(node, ast.FunctionDef)
    ]
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "imported-retrieval", "exec"),
        namespace,
    )


@pytest.mark.parametrize(
    "filename,headings",
    [
        (
            "01_document_indexing.ipynb",
            [
                "Environment & Weaviate setup",
                "Document metadata preparation",
                "Embedding generation",
                "Database indexing and verification",
            ],
        ),
        (
            "02_hybrid_retrieval.ipynb",
            [
                "Dense vector retrieval",
                "BM25 retrieval",
                "Reciprocal Rank Fusion",
                "Retrieval comparison and diagnostics",
            ],
        ),
    ],
)
def test_notebook_phases_syntax_and_saved_results(filename, headings):
    notebook = nbformat.read(FOLDER / filename, 4)
    nbformat.validate(notebook)
    actual = [
        c.source.splitlines()[0]
        for c in notebook.cells
        if c.cell_type == "markdown" and c.source.startswith("## ")
    ]
    assert actual == [
        f"## {index}. {heading}" for index, heading in enumerate(headings, 1)
    ]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(TransformerManager().transform_cell(cell.source))
    assert sum(len(c.get("outputs", [])) for c in notebook.cells) > 0
    assert not any(
        output.get("output_type") == "error"
        for c in notebook.cells
        for output in c.get("outputs", [])
    )


def test_rrf_matches_original_mathematical_example():
    namespace = {"pd": pd, "display": lambda value: None}
    define_function(96, namespace)
    exec(source_cell(98), namespace)
    assert [r["chunk_id"] for r in namespace["sample_results"]] == ["B", "A", "D", "C"]


@pytest.mark.parametrize("k,top_k", [(0, 20), (60, 0), (-1, 20)])
def test_rrf_rejects_invalid_limits(k, top_k):
    namespace = {}
    define_function(96, namespace)
    with pytest.raises(ValueError, match="positive"):
        namespace["reciprocal_rank_fusion"]([], [], k=k, top_k=top_k)


def test_rrf_rejects_duplicate_candidates_and_preserves_inputs():
    namespace = {}
    define_function(96, namespace)
    fuse = namespace["reciprocal_rank_fusion"]
    with pytest.raises(ValueError, match="Duplicate chunk"):
        fuse([{"chunk_id": "A"}, {"chunk_id": "A"}], [])
    dense = [{"chunk_id": "A", "text": "source text", "dense_similarity": 0.9}]
    bm25 = [{"chunk_id": "A", "text": "source text", "bm25_score": 3.0}]
    result = fuse(dense, bm25)[0]
    assert result["rrf_score"] == pytest.approx(2 / 61)
    assert result["dense_rank"] == result["bm25_rank"] == 1
    assert result["dense_similarity"] == 0.9 and result["bm25_score"] == 3.0
    assert "rrf_score" not in dense[0] and "rrf_score" not in bm25[0]


def test_dense_bm25_and_hybrid_use_the_expected_query_interfaces():
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1
    calls = []

    def near_vector(**kwargs):
        calls.append(("dense", kwargs))
        return SimpleNamespace(
            objects=[
                SimpleNamespace(
                    properties={"chunk_id": "A", "text": "Uber"},
                    uuid="uuid-A",
                    metadata=SimpleNamespace(distance=0.1),
                )
            ]
        )

    def bm25(**kwargs):
        calls.append(("bm25", kwargs))
        return SimpleNamespace(
            objects=[
                SimpleNamespace(
                    properties={"chunk_id": "A", "text": "Uber"},
                    uuid="uuid-A",
                    metadata=SimpleNamespace(score=2.0),
                )
            ]
        )

    namespace = {
        "embed_query": lambda question: vector,
        "MetadataQuery": lambda **kwargs: kwargs,
        "collection": SimpleNamespace(
            query=SimpleNamespace(near_vector=near_vector, bm25=bm25)
        ),
        "RAG_CONFIG": {"dense_top_k": 20, "bm25_top_k": 20, "rrf_k": 60},
    }
    for index in (62, 77, 96, 100):
        define_function(index, namespace)
    result = namespace["hybrid_retrieve"]("Uber revenue", top_k=5)
    assert [name for name, _ in calls] == ["dense", "bm25"]
    assert calls[0][1]["near_vector"] == vector.tolist()
    assert calls[1][1]["query_properties"] == ["text"]
    assert result[0]["rrf_score"] == pytest.approx(2 / 61)
    assert result[0]["dense_similarity"] == pytest.approx(0.9)
    assert result[0]["bm25_score"] == 2.0
