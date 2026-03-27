"""
向量数据库管理器
使用 ChromaDB 存储文档向量
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
import numpy as np


class VectorStoreManager:
    """向量数据库管理器"""
    
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "documents",
        embedding_function: Optional[Callable] = None
    ):
        """
        初始化向量存储管理器
        
        Args:
            persist_directory: 数据库持久化目录
            collection_name: 集合名称
            embedding_function: 嵌入函数，接收文本列表，返回嵌入向量
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        
        # 初始化 ChromaDB 客户端
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Document collection for RAG"}
        )
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        添加文档到向量数据库
        
        Args:
            texts: 文档文本列表
            metadatas: 元数据列表
            ids: 文档ID列表
            
        Returns:
            添加的文档ID列表
        """
        if ids is None:
            ids = [f"doc_{i}_{hash(text) % 100000}" for i, text in enumerate(texts)]
        
        if metadatas is None:
            metadatas = [{"index": i} for i in range(len(texts))]
        
        # 计算嵌入向量
        if self.embedding_function:
            embeddings = self.embedding_function(texts)
        else:
            embeddings = None  # ChromaDB 会使用默认嵌入
        
        # 添加到集合
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        return ids
    
    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        相似性搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            
        Returns:
            检索结果列表
        """
        # 计算查询向量
        if self.embedding_function:
            query_embedding = self.embedding_function([query])[0]
        else:
            query_embedding = None
        
        # 执行查询
        results = self.collection.query(
            query_texts=[query],
            query_embeddings=[query_embedding.tolist()] if query_embedding is not None else None,
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"]
        )
        
        # 格式化结果
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0
                })
        
        return formatted_results
    
    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.8
    ) -> List[Dict[str, Any]]:
        """
        带分数的相似性搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值 (0-1，越高越相似)
            
        Returns:
            过滤后的检索结果
        """
        results = self.similarity_search(query, top_k)
        
        # 转换距离为相似度分数
        filtered = []
        for result in results:
            # ChromaDB 的 distance 是 L2 距离，转换为相似度
            distance = result.get("distance", 0)
            score = 1 / (1 + distance)  # 转换为 0-1 的相似度分数
            
            if score >= threshold:
                result["score"] = score
                filtered.append(result)
        
        return filtered
    
    def delete_by_id(self, ids: List[str]) -> None:
        """根据ID删除文档"""
        self.collection.delete(ids=ids)
    
    def delete_all(self) -> None:
        """删除所有文档"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Document collection for RAG"}
        )
    
    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()
    
    def get_collection_info(self) -> Dict[str, Any]:
        """获取集合信息"""
        return {
            "name": self.collection_name,
            "count": self.count(),
            "persist_directory": str(self.persist_directory)
        }


# 全局实例
_vector_store: Optional[VectorStoreManager] = None


def get_vector_store(
    persist_directory: str = "data/chroma_db",
    collection_name: str = "documents"
) -> VectorStoreManager:
    """获取向量存储实例"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreManager(
            persist_directory=persist_directory,
            collection_name=collection_name
        )
    return _vector_store


def reset_vector_store() -> None:
    """重置向量存储实例"""
    global _vector_store
    _vector_store = None
