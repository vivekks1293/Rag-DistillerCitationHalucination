# utils/retriever_sqlite.py
import sqlite3
import yaml
from langchain_core.documents import Document

def load_config(path="config.yaml"):
    return yaml.safe_load(open(path, "r"))


class SQLiteRetriever:
    def __init__(self, config=None):
        self.config = config or load_config()
        self.db_path = self.config["sqlite"]["db_path"]
        self.table = self.config["sqlite"]["table"]

    def _fetch_rows(self):
        """Fetch all question-answer rows from SQLite."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(f"SELECT question, answer FROM {self.table};")
        rows = cursor.fetchall()
        conn.close()
        return rows

    def _score(self, query: str, question: str, answer: str):
        """
        Simple lexical overlap scoring:
        Count how many query words appear in the question+answer.
        """
        q_tokens = set(query.lower().split())
        text_tokens = set((question + " " + answer).lower().split())
        overlap = q_tokens.intersection(text_tokens)
        return len(overlap)  # integer score

    def retrieve(self, query: str, top_k: int = 3):
        """
        Return (Document, score) pairs sorted by lexical match.
        """
        rows = self._fetch_rows()
        scored = []

        for question, answer in rows:
            score = self._score(query, question, answer)
            if score > 0:  # If no overlap, skip to reduce noise
                doc = Document(
                    page_content=f"Q: {question}\nA: {answer}",
                    metadata={"source": "sqlite"}
                )
                scored.append((doc, float(score)))

        # Sort by score desc & slice top-K
        scored = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

        return scored