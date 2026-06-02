"""Evaluate the router against baselines on the full 60-pair labeled set."""

import json
import os
import sys

import weaviate
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(__file__))

from retrieval_helpers import bm25_search, dense_search, hybrid_search, index_corpus_if_needed
from router import classify_query, routed_search

WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
DATA_DIR = "data"
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
EVAL_PATH = os.path.join(DATA_DIR, "retrieval_eval.jsonl")


def evaluate_retriever(rows: list[dict], search_fn, k: int = 5) -> dict:
    """Evaluate a retriever on recall@k and MRR."""
    hits_at_k = 0
    mrr_sum = 0.0
    num_queries = len(rows)

    for row in rows:
        gold_doc_id = row["gold_doc_id"]
        results = search_fn(row["query"], k)

        if gold_doc_id in results:
            hits_at_k += 1
            rank = results.index(gold_doc_id) + 1
            mrr_sum += 1.0 / rank

    recall_at_k = hits_at_k / num_queries if num_queries > 0 else 0
    mrr = mrr_sum / num_queries if num_queries > 0 else 0

    return {
        "recall@k": recall_at_k,
        "mrr": mrr,
        "hits": hits_at_k,
        "total": num_queries
    }


def main():
    print("Connecting to Weaviate...")
    client = weaviate.Client(WEAVIATE_URL)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Ensuring corpus is indexed...")
    count = index_corpus_if_needed(client, CORPUS_PATH, embedder)
    print(f"Corpus has {count} documents")

    print("\nLoading evaluation set...")
    rows = []
    with open(EVAL_PATH) as f:
        for line in f:
            rows.append(json.loads(line))

    print(f"Loaded {len(rows)} evaluation pairs")

    # Split into train/test for classifier evaluation
    train_size = int(0.8 * len(rows))
    train_rows = rows[:train_size]
    test_rows = rows[train_size:]

    print(f"\nClassifier evaluation (held-out {len(test_rows)} queries):")
    correct = 0
    for row in test_rows:
        predicted = classify_query(row["query"])
        expected = row.get("query_type", "unknown")
        # Map query_type values to our classes
        if expected == "paraphrastic":
            expected = "semantic"
        if predicted == expected:
            correct += 1

    classifier_accuracy = correct / len(test_rows) if test_rows else 0
    print(f"Classifier accuracy: {classifier_accuracy:.2%} ({correct}/{len(test_rows)})")

    # Test with some sample queries
    print("\nSample classifications:")
    for row in test_rows[:5]:
        predicted = classify_query(row["query"])
        expected = row.get("query_type", "unknown")
        if expected == "paraphrastic":
            expected = "semantic"
        match = "✓" if predicted == expected else "✗"
        print(f"  {match} Query: {row['query'][:60]}...")
        print(f"    Expected: {expected}, Predicted: {predicted}")

    # Evaluate all retrievers on full set
    print(f"\nRetriever evaluation on {len(rows)} pairs:")

    # BM25 baseline
    bm25_results = evaluate_retriever(
        rows,
        lambda q, k: bm25_search(client, q, k),
        5
    )
    print(f"BM25:   recall@5={bm25_results['recall@k']:.2%}, MRR={bm25_results['mrr']:.4f}")

    # Dense baseline
    dense_results = evaluate_retriever(
        rows,
        lambda q, k: dense_search(client, q, k, embedder),
        5
    )
    print(f"Dense:  recall@5={dense_results['recall@k']:.2%}, MRR={dense_results['mrr']:.4f}")

    # Hybrid baseline
    hybrid_results = evaluate_retriever(
        rows,
        lambda q, k: hybrid_search(client, q, k, embedder, alpha=0.5),
        5
    )
    print(f"Hybrid: recall@5={hybrid_results['recall@k']:.2%}, MRR={hybrid_results['mrr']:.4f}")

    # Routed retriever
    routed_results = evaluate_retriever(
        rows,
        lambda q, k: routed_search(client, q, k, embedder),
        5
    )
    print(f"Routed: recall@5={routed_results['recall@k']:.2%}, MRR={routed_results['mrr']:.4f}")

    best_single = max(
        bm25_results['recall@k'],
        dense_results['recall@k'],
        hybrid_results['recall@k']
    )
    print(f"\nBest single retriever: {best_single:.2%}")
    print(f"Routed retriever: {routed_results['recall@k']:.2%}")

    if routed_results['recall@k'] >= best_single:
        print("✓ Routed beats or matches best single retriever")
    else:
        print(f"✗ Routed underperforms by {best_single - routed_results['recall@k']:.2%}")

    # Detailed results table
    print("\n" + "="*70)
    print(f"{'Retriever':<15} {'Recall@5':<12} {'MRR':<12} {'Hits':<8}")
    print("="*70)
    print(f"{'BM25':<15} {bm25_results['recall@k']:>10.2%}  {bm25_results['mrr']:>10.4f}  {bm25_results['hits']:>6}")
    print(f"{'Dense':<15} {dense_results['recall@k']:>10.2%}  {dense_results['mrr']:>10.4f}  {dense_results['hits']:>6}")
    print(f"{'Hybrid':<15} {hybrid_results['recall@k']:>10.2%}  {hybrid_results['mrr']:>10.4f}  {hybrid_results['hits']:>6}")
    print(f"{'Routed':<15} {routed_results['recall@k']:>10.2%}  {routed_results['mrr']:>10.4f}  {routed_results['hits']:>6}")
    print("="*70)

    # Query-type breakdown for routed
    print("\nBreakdown by query type (routed retriever):")
    factoid_rows = [r for r in rows if r.get("query_type") == "factoid"]
    semantic_rows = [r for r in rows if r.get("query_type") == "paraphrastic"]

    if factoid_rows:
        factoid_results = evaluate_retriever(factoid_rows, lambda q, k: routed_search(client, q, k, embedder), 5)
        print(f"  Factoid ({len(factoid_rows)} queries):  recall@5={factoid_results['recall@k']:.2%}")

    if semantic_rows:
        semantic_results = evaluate_retriever(semantic_rows, lambda q, k: routed_search(client, q, k, embedder), 5)
        print(f"  Semantic ({len(semantic_rows)} queries): recall@5={semantic_results['recall@k']:.2%}")

    return {
        "classifier_accuracy": classifier_accuracy,
        "bm25": bm25_results,
        "dense": dense_results,
        "hybrid": hybrid_results,
        "routed": routed_results,
    }


if __name__ == "__main__":
    results = main()
