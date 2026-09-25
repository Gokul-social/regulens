"""Downloads and caches BAAI/bge-reranker-base at image build time, so a
cold Cloud Run instance never pays a Hugging Face download (or its failure
mode) on its first /query request."""

from sentence_transformers import CrossEncoder

CrossEncoder("BAAI/bge-reranker-base")
print("Cross-encoder cached.")
