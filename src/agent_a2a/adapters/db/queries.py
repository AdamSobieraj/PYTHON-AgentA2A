"""SQL statements for the metrics adapter.

Kept out of the repository class so queries are reviewable in one place. Every
statement parameterizes user values — nothing is built by string concatenation
of data.
"""

from __future__ import annotations

#: Retrieval-phase reads. ``{where}`` is replaced with a parameterized clause.
#:
#: Every read orders by ``(timestamp DESC, id DESC)`` and takes both ``LIMIT``
#: and ``OFFSET``: ties on the timestamp are broken by the sequence, so paging
#: through a window is stable rather than reshuffling equal rows between pages.
RETRIEVAL_METRICS_SQL = """
    SELECT id, query, collection_name, num_results, top_scores, avg_score,
           latency_ms, embedding_latency_ms, search_latency_ms,
           strategy, retrieved_ids, timestamp
    FROM rag_retrieval_metrics
    WHERE {where}
    ORDER BY timestamp DESC, id DESC
    LIMIT %s OFFSET %s
"""

#: One retrieval record by primary key — the only way to answer "give me id N"
#: without scanning the whole window.
RETRIEVAL_METRICS_BY_ID_SQL = """
    SELECT id, query, collection_name, num_results, top_scores, avg_score,
           latency_ms, embedding_latency_ms, search_latency_ms,
           strategy, retrieved_ids, timestamp
    FROM rag_retrieval_metrics
    WHERE id = %s
"""

GENERATION_METRICS_SQL = """
    SELECT id, retrieval_id, query, answer, context_length, tokens_used,
           latency_ms, cost, timestamp
    FROM rag_generation_metrics
    WHERE {where}
    ORDER BY timestamp DESC, id DESC
    LIMIT %s OFFSET %s
"""

RETRIEVAL_INSERT_SQL = """
    INSERT INTO rag_retrieval_metrics
        (query, collection_name, num_results, top_scores, avg_score,
         latency_ms, embedding_latency_ms, search_latency_ms,
         strategy, retrieved_ids, timestamp)
    VALUES (%(query)s, %(collection_name)s, %(num_results)s, %(top_scores)s,
            %(avg_score)s, %(latency_ms)s, %(embedding_latency_ms)s,
            %(search_latency_ms)s, %(strategy)s, %(retrieved_ids)s,
            %(timestamp)s)
    RETURNING id
"""

GENERATION_INSERT_SQL = """
    INSERT INTO rag_generation_metrics
        (retrieval_id, query, answer, context_length, tokens_used,
         latency_ms, cost, timestamp)
    VALUES (%(retrieval_id)s, %(query)s, %(answer)s, %(context_length)s,
            %(tokens_used)s, %(latency_ms)s, %(cost)s, %(timestamp)s)
    RETURNING id
"""

FULL_METRICS_INSERT_SQL = """
    INSERT INTO rag_full_metrics (retrieval_id, generation_id, total_latency_ms)
    VALUES (%s, %s, %s)
    RETURNING id
"""

CHUNKING_METRICS_SQL = """
    INSERT INTO rag_chunking_metrics
        (experiment_id, strategy, source, num_chunks, category,
         chunk_size, chunk_overlap, batch_size, force_refresh,
         embedding_model, llm_model, python_version,
         avg_chunk_len, max_chunk_len, std_chunk_len,
         empty_chunks, too_short_chunks, over_limit_chunks, over_limit_ratio,
         coverage, coherence,
         embedding_http_requests, texts_embedded, llm_calls, fallbacks,
         chunking_ms, embedding_ms, storage_ms, total_ms, timestamp)
    VALUES (
        %(experiment_id)s, %(strategy)s, %(source)s, %(num_chunks)s, %(category)s,
        %(chunk_size)s, %(chunk_overlap)s, %(batch_size)s, %(force_refresh)s,
        %(embedding_model)s, %(llm_model)s, %(python_version)s,
        %(avg_chunk_len)s, %(max_chunk_len)s, %(std_chunk_len)s,
        %(empty_chunks)s, %(too_short_chunks)s,
        %(over_limit_chunks)s, %(over_limit_ratio)s,
        %(coverage)s, %(coherence)s,
        %(embedding_http_requests)s, %(texts_embedded)s, %(llm_calls)s, %(fallbacks)s,
        %(chunking_ms)s, %(embedding_ms)s, %(storage_ms)s, %(total_ms)s, %(timestamp)s
    )
    RETURNING id
"""

CHUNKING_METRICS_MANUAL_SQL = CHUNKING_METRICS_SQL.replace(
    'rag_chunking_metrics', 'rag_chunking_metrics_manual'
)

COST_INSERT_SQL = """
    INSERT INTO rag_cost_metrics
        (model, section, input_tokens, output_tokens, total_tokens,
         cost_input, cost_output, cost_total, provider, metadata, timestamp)
    VALUES (
        %(model)s, %(section)s, %(input_tokens)s, %(output_tokens)s, %(total_tokens)s,
        %(cost_input)s, %(cost_output)s, %(cost_total)s, %(provider)s,
        %(metadata)s, %(timestamp)s
    )
    RETURNING id
"""

COST_METRICS_SQL = """
    SELECT id, model, section, input_tokens, output_tokens, total_tokens,
           cost_input, cost_output, cost_total, provider, metadata, timestamp
    FROM rag_cost_metrics
    WHERE {where}
    ORDER BY timestamp DESC, id DESC
    LIMIT %s OFFSET %s
"""

#: Chunking reads. ``{table}`` is one of the two fixed relation names below —
#: never user input — so it is the only value formatted into a statement.
_CHUNKING_COLUMNS = """
    id, experiment_id, strategy, source, num_chunks, category,
    chunk_size, chunk_overlap, batch_size, force_refresh,
    embedding_model, llm_model, python_version,
    avg_chunk_len, max_chunk_len, std_chunk_len,
    empty_chunks, too_short_chunks, over_limit_chunks, over_limit_ratio,
    coverage, coherence,
    embedding_http_requests, texts_embedded, llm_calls, fallbacks,
    chunking_ms, embedding_ms, storage_ms, total_ms, timestamp
"""


#: The only relations the chunking read may target.
_CHUNKING_TABLES = frozenset({'rag_chunking_metrics', 'rag_chunking_metrics_manual'})


def chunking_metrics_sql(table: str, where: str) -> str:
    """A chunking read for one of the two chunking relations.

    The column list is the whole record, so a chunking row read from Postgres
    carries the same fields as the same row read from the JSONL file or the
    in-memory fake — a swap of backend cannot drop data. ``table`` is looked up
    against a fixed set, never taken from a request.
    """
    if table not in _CHUNKING_TABLES:
        raise ValueError(f'Unknown chunking table {table!r}.')
    manual = 'true AS manual' if table.endswith('_manual') else 'false AS manual'
    return f"""
        SELECT {manual}, {_CHUNKING_COLUMNS}
        FROM {table}
        WHERE {where}
        ORDER BY timestamp DESC, id DESC
        LIMIT %s OFFSET %s
    """


AGGREGATED_STATS_SQL = """
    SELECT COUNT(*)                                        AS total_queries,
           AVG(latency_ms)                                    AS avg_latency,
           PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50_latency,
           PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency,
           PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_latency,
           AVG(avg_score)                                        AS avg_score,
           AVG(num_results)                                        AS avg_results,
           COUNT(*) FILTER (WHERE num_results = 0)             AS queries_no_results
    FROM rag_retrieval_metrics
    WHERE {where}
"""
