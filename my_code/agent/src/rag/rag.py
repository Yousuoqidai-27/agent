"""
RAG 主模块
提供完整的 RAG 检索功能
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from src.rag.vectorstore import VectorStoreManager, get_vector_store, reset_vector_store
from src.rag.document_processor import DocumentProcessor
from src.rag.embedding import (
    EmbeddingModel, 
    get_embedding_model, 
    set_embedding_model,
    reset_embedding_model,
    DummyEmbedding,
    HuggingFaceEmbedding
)
from src.rag.retriever import Retriever, get_retriever, reset_retriever


class RAGSystem:
    """
    RAG 系统
    
    完整的检索增强生成系统，支持：
    - 文档加载和分块
    - 向量存储和检索
    - 上下文获取
    """
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "documents",
        embedding_model: Optional[EmbeddingModel] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 5
    ):
        """
        初始化 RAG 系统
        
        Args:
            persist_directory: 向量数据库持久化目录
            collection_name: 集合名称
            embedding_model: 嵌入模型（默认使用虚拟嵌入）
            chunk_size: 分块大小
            chunk_overlap: 分块重叠大小
            top_k: 默认检索结果数
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # 初始化嵌入模型
        self.embedding_model = embedding_model or get_embedding_model("dummy")
        
        # 初始化文档处理器
        self.doc_processor = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # 初始化向量存储
        self.vector_store = VectorStoreManager(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=self.embedding_model.embed
        )
        
        # 初始化检索器
        self.retriever = Retriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
            top_k=top_k
        )
        
        self.top_k = top_k
    
    def ingest_file(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        show_progress: bool = True
    ) -> int:
        """
        摄入文件到 RAG 系统
        
        Args:
            file_path: 文件路径
            metadata: 额外元数据
            show_progress: 是否显示进度
            
        Returns:
            摄入的文档块数量
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if show_progress:
            print(f"正在处理文件: {path.name}")
        
        # 根据文件类型处理
        if path.suffix.lower() == '.txt':
            documents = self.doc_processor.load_txt_as_documents(
                str(path),
                metadata=metadata
            )
        else:
            raise ValueError(f"不支持的文件类型: {path.suffix}")
        
        if show_progress:
            print(f"分块完成，共 {len(documents)} 个块")
        
        # 添加到向量存储
        texts = [doc["content"] for doc in documents]
        metadatas = [doc["metadata"] for doc in documents]
        ids = [f"{path.stem}_{i}" for i in range(len(documents))]
        
        self.vector_store.add_documents(
            texts=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        if show_progress:
            print(f"已添加 {len(documents)} 个文档块到向量数据库")
        
        return len(documents)
    
    def ingest_directory(
        self,
        directory: str,
        file_pattern: str = "*.txt",
        recursive: bool = True,
        show_progress: bool = True
    ) -> Dict[str, int]:
        """
        摄入目录下的所有文件
        
        Args:
            directory: 目录路径
            file_pattern: 文件匹配模式
            recursive: 是否递归搜索子目录
            show_progress: 是否显示进度
            
        Returns:
            每个文件的摄入块数
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")
        
        if recursive:
            files = list(dir_path.rglob(file_pattern))
        else:
            files = list(dir_path.glob(file_pattern))
        
        results = {}
        for file_path in files:
            try:
                count = self.ingest_file(
                    str(file_path),
                    metadata={"category": "documents"},
                    show_progress=show_progress
                )
                results[str(file_path)] = count
            except Exception as e:
                if show_progress:
                    print(f"处理文件失败 {file_path}: {e}")
        
        return results
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数
            filter_metadata: 元数据过滤条件
            
        Returns:
            检索结果列表
        """
        return self.retriever.retrieve(
            query=query,
            top_k=top_k or self.top_k,
            filter_metadata=filter_metadata
        )
    
    def get_context(
        self,
        query: str,
        max_length: int = 2000,
        top_k: Optional[int] = None
    ) -> str:
        """
        获取检索上下文（用于 RAG 回答）
        
        Args:
            query: 查询文本
            max_length: 最大上下文长度
            top_k: 检索结果数
            
        Returns:
            合并的上下文字符串
        """
        return self.retriever.get_relevant_context(
            query=query,
            max_context_length=max_length,
            top_k=top_k or self.top_k
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        return {
            "collection_name": self.collection_name,
            "document_count": self.vector_store.count(),
            "persist_directory": str(self.persist_directory),
            "embedding_model": self.embedding_model.model_name,
            "chunk_size": self.doc_processor.chunk_size,
            "chunk_overlap": self.doc_processor.chunk_overlap
        }
    
    def clear(self) -> None:
        """清空所有文档"""
        self.vector_store.delete_all()
        print("已清空所有文档")


# 全局 RAG 系统实例
_rag_system: Optional[RAGSystem] = None


def get_rag_system(
    persist_directory: str = "data/chroma_db",
    collection_name: str = "documents",
    embedding_type: str = "dummy",
    **kwargs
) -> RAGSystem:
    """
    获取 RAG 系统实例
    
    Args:
        persist_directory: 向量数据库目录
        collection_name: 集合名称
        embedding_type: 嵌入模型类型 ('dummy', 'huggingface', 'openai', 'zhipuai')
        **kwargs: 其他参数
        
    Returns:
        RAG 系统实例
    """
    global _rag_system
    
    # 获取嵌入模型
    embedding_model = get_embedding_model(embedding_type)
    
    if _rag_system is None:
        _rag_system = RAGSystem(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
            **kwargs
        )
    return _rag_system


def reset_rag_system() -> None:
    """重置 RAG 系统"""
    global _rag_system
    _rag_system = None
    reset_retriever()
    reset_vector_store()
    reset_embedding_model()
