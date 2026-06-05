# utils/retriever_bm25.py
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import yaml

def load_config(path="config.yaml"):
    return yaml.safe_load(open(path, "r"))

class BM25Retriever:
    def __init__(self, documents: List[Document], config=None):
        self.config = config or load_config()

        # Extract plain text for BM25
        self.docs = documents
        corpus = [doc.page_content for doc in documents]

        # Tokenize
        self.tokenized_corpus = [doc.lower().split() for doc in corpus]

        # Initialize BM25
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.config["bm25"]["k1"],
            b=self.config["bm25"]["b"]
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Sort and select top-k
        scored_docs = sorted(
            zip(self.docs, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return scored_docs