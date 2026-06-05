import re 
import yaml
from typing import List
from langchain_core.documents import Document

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def load_config(path="config.yaml"):
    return yaml.safe_load(open(path))

def _split_sentences(text:str):
    # Splits the input text into sentences using punctuation (., ?, !) as delimiters,
    # then returns a list of sentences longer than 20 characters (after stripping whitespace).
    # Input -> "This is a short sentence. This is a much longer sentence that should be included! Another valid sentence? Tiny."

    # Output -> ["This is a much longer sentence that should be included!", "Another valid sentence?"]
    sentences = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


class Distiller:
    """
    Distiller supports two modes:
      - 'extractive': local TF-IDF sentence selection (fast, offline)
      - 'llm': ask the LLM to merge & compress retrieved chunks
    """

    def __init__(self, config=None, llm=None):
        self.config = config or load_config()
        self.mode = self.config.get("distillation", {}).get("mode", "llm")
        self.max_output_tokens = self.config.get("distillation", {}).get("max_tokens", 256)

        self.llm = llm  # expected to be ChatOpenAI or ChatGoogleGenerativeAI

        # fallback prompt params
        self.max_output_tokens = self.config.get("distill", {}).get("max_tokens", 256)

    def extractive_distill(self, docs: List[Document], top_n_sentences: int = 5) -> str:
        """
        Simple extractive distillation:
        - split docs into sentences
        - compute TF-IDF over sentences
        - pick top-N sentences by TF-IDF score
        - return a short merged text (ordered by original doc order)
        """
        # gather sentences
        sent_list = []

        for d in docs:
            sents = _split_sentences(d.page_content)
            for s in sents:
                sent_list.append(s)

        if not sent_list:
            return ""
        
         # TF-IDF on sentences
        # TF-IDF gives a high score to words that are frequent in one document but rare in others. So, if "cat" is common in Doc1 but not in most other docs, it gets a higher score in Doc1.
        # In short: TF-IDF helps computers find which words are most unique and important in each document, ignoring common words like "the" or "on".
        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        X = vec.fit_transform(sent_list)

        # Calculate the importance score for each sentence by summing its TF-IDF values across all terms.
        # Example: If X is a 3x4 matrix:
                                # [[0.1, 0.0, 0.2, 0.3],
                                # [0.0, 0.5, 0.0, 0.1],
                                # [0.2, 0.1, 0.0, 0.0]]
        # scores = [0.6, 0.6, 0.3]
        scores = np.asarray(X.sum(axis=1)).ravel()

        # sent_list = ["A", "B", "C", "D"]
        # top_idx = [2, 0, 3] # highest scoring sentences

        top_idx = np.argsort(scores)[::-1][:top_n_sentences]

        # Explaining below code block
        # top_idx_sorted = [0, 2, 3]
        # selected = ["A", "C", "D"]
        # Output: "A\nC\nD"
        top_idx_sorted = sorted(top_idx.tolist())
        selected = [sent_list[i] for i in top_idx_sorted]
        return "\n".join(selected)
    
    def llm_distill(self, query: str, docs: List[Document], summary_size: str = "short") -> str:
        """
        Ask the LLM to read numbered retrieved chunks and produce a concise merged summary
        with optional fact list and citation hints.
        """
        if self.llm is None:
            raise ValueError("LLM not provided. Pass a ChatOpenAI or ChatGoogleGenerativeAI instance to Distiller(llm=...)")

        # For each document, create a numbered header with its source, clean up the text,
        # truncate it to 2000 characters, and add it to a list. This prepares the context chunks that will be shown to the LLM for summarization.
        pieces = []
        
        for d in docs:
            text = d.page_content.replace("\n", " ").strip()[:2000]
            pieces.append(text)

        joined = "\n\n".join(pieces)

        
        # Prompt: ask for distilled summary + key facts with citation indices
        prompt = f"""
            You are a concise summarization assistant. You are given a user's query and numbered context chunks.
            Your job:
            1) Produce a SHORT, factual, and unambiguous summary answering the query using ONLY the provided chunks.
            2) Append a short "Key facts" list; for each fact include the chunk index(es) that support it, e.g. [1], [2,4].
            3) If the context doesn't contain an answer, reply exactly: "NOT_FOUND_IN_CONTEXT".

            User Query: {query}

            Context chunks:
            {joined}

            Respond in plain text. Keep the summary <= {self.max_output_tokens} tokens. Start with "SUMMARY:" on the first line.
            """
        # Call LLM
        resp = self.llm.invoke(prompt)
        
        # different LLM wrappers might return .content or .text; handle both
        text = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)
        return text.strip()
    
    # --------------------------
    # Unified API
    # --------------------------
    def distill(self, query: str, docs: List[Document], method: str = None, **kwargs) -> str:
        """
        Main entrypoint:
        - method overrides default mode (extractive | llm)
        - returns distilled text (string)
        """
        method = method or self.mode or "llm"
        if method == "extractive":
            top_n = kwargs.get("top_n_sentences", 5)
            return self.extractive_distill(docs, top_n_sentences=top_n)
        elif method == "llm":
            return self.llm_distill(query, docs)
        else:
            raise ValueError("Unsupported distillation method. Choose 'extractive' or 'llm'.")
