"""Analyze classifier errors and routing decisions."""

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


def main():
    client = weaviate.Client(WEAVIATE_URL)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index_corpus_if_needed(client, CORPUS_PATH, embedder)

    rows = []
    with open(EVAL_PATH) as f:
        for line in f:
            rows.append(json.loads(line))

    print("Analysis of query classifications and routing decisions:\n")
    print("="*80)

    # Check classification correctness
    factoid_queries = [r for r in rows if r.get("query_type") == "factoid"]
    semantic_queries = [r for r in rows if r.get("query_type") == "paraphrastic"]

    print(f"\nFactoid queries ({len(factoid_queries)}):")
    factoid_correct = sum(1 for r in factoid_queries if classify_query(r["query"]) == "factoid")
    print(f"  Correctly classified as factoid: {factoid_correct}/{len(factoid_queries)} ({100*factoid_correct/len(factoid_queries):.1f}%)")

    factoid_misclassified = [r for r in factoid_queries if classify_query(r["query"]) != "factoid"]
    if factoid_misclassified:
        print(f"  Misclassified factoid queries ({len(factoid_misclassified)}):")
        for r in factoid_misclassified[:3]:
            pred = classify_query(r["query"])
            print(f"    - {r['query'][:60]}... -> {pred}")

    print(f"\nSemantic/Paraphrastic queries ({len(semantic_queries)}):")
    semantic_correct = sum(1 for r in semantic_queries if classify_query(r["query"]) == "semantic")
    print(f"  Correctly classified as semantic: {semantic_correct}/{len(semantic_queries)} ({100*semantic_correct/len(semantic_queries):.1f}%)")

    semantic_misclassified = [r for r in semantic_queries if classify_query(r["query"]) != "semantic"]
    if semantic_misclassified:
        print(f"  Misclassified semantic queries ({len(semantic_misclassified)}):")
        for r in semantic_misclassified[:5]:
            pred = classify_query(r["query"])
            print(f"    - {r['query'][:60]}... -> {pred}")

    # Check routing effectiveness
    print("\n" + "="*80)
    print("\nRouting effectiveness analysis:\n")

    factoid_routed_hits = 0
    factoid_dense_hits = 0
    for r in factoid_queries:
        gold = r["gold_doc_id"]
        routed = routed_search(client, r["query"], 5, embedder)
        dense = dense_search(client, r["query"], 5, embedder)
        if gold in routed:
            factoid_routed_hits += 1
        if gold in dense:
            factoid_dense_hits += 1

    print(f"Factoid queries:")
    print(f"  Routed recall@5:  {100*factoid_routed_hits/len(factoid_queries):.1f}%")
    print(f"  Dense recall@5:   {100*factoid_dense_hits/len(factoid_queries):.1f}%")
    print(f"  → Routing helps: {factoid_routed_hits >= factoid_dense_hits}")

    semantic_routed_hits = 0
    semantic_dense_hits = 0
    for r in semantic_queries:
        gold = r["gold_doc_id"]
        routed = routed_search(client, r["query"], 5, embedder)
        dense = dense_search(client, r["query"], 5, embedder)
        if gold in routed:
            semantic_routed_hits += 1
        if gold in dense:
            semantic_dense_hits += 1

    print(f"\nSemantic queries:")
    print(f"  Routed recall@5:  {100*semantic_routed_hits/len(semantic_queries):.1f}%")
    print(f"  Dense recall@5:   {100*semantic_dense_hits/len(semantic_queries):.1f}%")
    print(f"  → Routing helps: {semantic_routed_hits >= semantic_dense_hits}")

    # Identify queries where routing fails
    print("\n" + "="*80)
    print("\nQueries where routed < dense:\n")

    loss_count = 0
    for r in rows:
        gold = r["gold_doc_id"]
        routed = routed_search(client, r["query"], 5, embedder)
        dense = dense_search(client, r["query"], 5, embedder)

        routed_hit = gold in routed
        dense_hit = gold in dense
        if dense_hit and not routed_hit:
            loss_count += 1
            if loss_count <= 5:
                pred = classify_query(r["query"])
                print(f"Query type: {r.get('query_type')}, Routed as: {pred}")
                print(f"  Query: {r['query'][:70]}...")
                print(f"  Dense found, Routed didn't. Routed returned: {routed}")
                print()


if __name__ == "__main__":
    main()
