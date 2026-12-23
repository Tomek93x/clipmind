"""Evaluation of the RAG retrieval (hit rate@k, MRR) and of answer faithfulness (LLM as judge).

``clipmind eval`` runs it on a database with the demo videos; ``eval/`` holds the questions,
the cache of model calls and a snapshot of the demo chunks for the offline CI variant.
"""
