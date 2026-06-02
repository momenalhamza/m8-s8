"""Module 8 — Tuesday Stretch (Honors Track): Query Router.

Build a routing layer that classifies an incoming query into one of three
types and dispatches it to a different retrieval pipeline:
    factoid (rare entity, date, figure) -> BM25
    semantic (paraphrastic, descriptive) -> dense
    mixed / unknown -> hybrid (alpha=0.5)
"""

from __future__ import annotations

import re
import weaviate

from retrieval_helpers import bm25_search, dense_search, hybrid_search


def classify_query(query: str) -> str:
    """Return one of "factoid", "semantic", "mixed".

    Rule-based classifier using heuristics:
    - Factoid: hex codes, version numbers, IP addresses, error codes, specific class/method names
    - Semantic: open-ended, descriptive questions
    - Mixed: borderline cases (default for uncertain classifications)
    """
    factoid_indicators = 0
    semantic_indicators = 0

    # STRONG FACTOID SIGNALS (weight=2)
    # Hex codes (0x...)
    if re.search(r'\b0x[0-9a-fA-F]+\b', query):
        factoid_indicators += 2

    # IP addresses
    if re.search(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', query):
        factoid_indicators += 2

    # Quoted strings (exact phrase search is typically factoid)
    if '"' in query:
        factoid_indicators += 2

    # MEDIUM FACTOID SIGNALS (weight=1)
    # Error codes in ALL_CAPS_WITH_UNDERSCORES pattern (strict)
    if re.search(r'\b[A-Z]{2,}[A-Z0-9_]*\b', query) and re.search(r'_', query):
        factoid_indicators += 1

    # CamelCase class/method names (two+ consecutive capitals)
    camel_case = re.findall(r'\b[A-Z][a-zA-Z0-9]*(?:[A-Z][a-zA-Z0-9]*){1,}\b', query)
    if len(camel_case) >= 2:  # Need at least 2 to be confident
        factoid_indicators += 1

    # SEMANTIC INDICATORS (weight=1 each)
    # Question words indicating open-ended queries
    semantic_keywords = [
        r'\bhow can\b', r'\bwhat kind\b', r'\bwhy\b', r'\bshould\b',
        r'\bcustomer\b', r'\borganizations\b', r'\bdevelopers\b',
        r'\bpedagogical\b', r'\befficiently\b', r'\bimprove\b',
        r'\boverwhelmed\b', r'\btips\b', r'\bdrawback\b', r'\bpenalize\b',
        r'\bbest\b', r'\bhow to\b'
    ]
    for pattern in semantic_keywords:
        if re.search(pattern, query, re.IGNORECASE):
            semantic_indicators += 1

    # Longer queries tend to be semantic
    word_count = len(query.split())
    if word_count > 10:
        semantic_indicators += 1

    # Colon without following digit often indicates semantic topic
    if ':' in query and not re.search(r':\s*\d', query):
        semantic_indicators += 1

    # DECISION LOGIC
    # Only classify as factoid if factoid signals clearly outweigh semantic signals
    if factoid_indicators >= 2 and factoid_indicators > semantic_indicators:
        return "factoid"
    # Only classify as semantic if semantic signals clearly outweigh factoid signals
    elif semantic_indicators >= 2 and semantic_indicators > factoid_indicators:
        return "semantic"
    # Default to mixed when uncertain
    else:
        return "mixed"


def routed_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dispatch to BM25 / dense / hybrid based on classify_query(query).

    Return the ordered list of doc_id strings, length <= k.
    """
    kind = classify_query(query)

    if kind == "factoid":
        return bm25_search(client, query, k)
    elif kind == "semantic":
        return dense_search(client, query, k, embedder)
    else:  # mixed
        return hybrid_search(client, query, k, embedder, alpha=0.5)
