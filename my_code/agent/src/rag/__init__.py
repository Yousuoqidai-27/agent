"""
RAG 模块 - 使用 LangChain + ChromaDB 实现
"""

from src.rag.vectorstore import VectorStoreManager
from src.rag.document_processor import DocumentProcessor, Chunk
from src.rag.embedding import (
    EmbeddingModel,
    DummyEmbedding,
    HuggingFaceEmbedding,
    get_embedding_model,
    set_embedding_model
)
from src.rag.retriever import Retriever, get_retriever
from src.rag.rag import RAGSystem, get_rag_system, reset_rag_system

__all__ = [
    'VectorStoreManager',
    'DocumentProcessor',
    'Chunk',
    'EmbeddingModel',
    'DummyEmbedding',
    'HuggingFaceEmbedding',
    'get_embedding_model',
    'set_embedding_model',
    'Retriever',
    'get_retriever',
    'RAGSystem',
    'get_rag_system',
    'reset_rag_system'
]
