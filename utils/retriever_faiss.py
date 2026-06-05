# utils/retriever_faiss.py
import os
import yaml
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


def load_config(path="config.yaml"):
    return yaml.safe_load(open(path, "r"))


def get_embedding_model(provider: str, config: dict):
    """Returns correct embedding model for FAISS."""
    if provider == "openai":
        return OpenAIEmbeddings(model=config["embedding"]["openai_model"])
    elif provider == "gemini":
        return GoogleGenerativeAIEmbeddings(model=config["embedding"]["gemini_model"])
    else:
        raise ValueError("Provider must be 'openai' or 'gemini'")


def get_index_path(provider: str, config: dict):
    """FAISS index path based on provider."""
    if provider == "openai":
        return config["vectordb"]["faiss_openai"]
    else:
        return config["vectordb"]["faiss_gemini"]


def create_retriever(chunks, provider: str, config: dict):
    """Create FAISS index + retriever."""
    index_path = get_index_path(provider, config)
    embedding_model = get_embedding_model(provider, config)

    os.makedirs(index_path, exist_ok=True)

    vectorstore = FAISS.from_documents(chunks, embedding_model)
    vectorstore.save_local(index_path)

    print(f"✅ Created FAISS index ({provider}) at: {index_path}")
    return vectorstore


def load_retriever(provider: str, config: dict):
    """Load FAISS index into vectorstore."""
    index_path = get_index_path(provider, config)
    embedding_model = get_embedding_model(provider, config)

    vectorstore = FAISS.load_local(
        index_path,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    print(f"✅ Loaded FAISS index ({provider}) from: {index_path}")
    return vectorstore


def get_retriever(config: dict, chunks_if_needed=None):
    """Returns a FAISS vectorstore with scoring capability."""
    provider = config["llm"]["provider"]
    index_path = get_index_path(provider, config)

    # If FAISS index missing → build it
    if not os.path.exists(index_path):
        print(f"⚠️ No FAISS index found at {index_path}. Creating one...")

        if chunks_if_needed is None:
            raise RuntimeError("Chunks must be provided when creating a new index.")

        return create_retriever(chunks_if_needed, provider, config)

    # Otherwise load index
    return load_retriever(provider, config)