"""
检索器
整合向量检索和重排序
"""

from typing import List, Dict, Any, Optional, Callable
from pathlib import Path

from src.rag.vectorstore import VectorStoreManager, get_vector_store
from src.rag.embedding import EmbeddingModel, get_embedding_model, DummyEmbedding


class Retriever:
    """检索器"""
    
    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        top_k: int = 5,
        score_threshold: float = 0.0
    ):
        """
        初始化检索器
        
        Args:
            vector_store: 向量存储实例
            embedding_model: 嵌入模型实例
            top_k: 检索返回的结果数
            score_threshold: 相似度阈值
        """
        self.vector_store = vector_store or get_vector_store()
        self.embedding_model = embedding_model or get_embedding_model("dummy")
        self.top_k = top_k
        self.score_threshold = score_threshold
        
        # 更新 vector_store 的嵌入函数
        self.vector_store.embedding_function = self.embedding_model.embed
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        score_threshold: float = -1.0
    ) -> List[Dict[str, Any]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            score_threshold: 相似度阈值（-1表示不过滤）
            
        Returns:
            检索结果列表
        """
        k = top_k or self.top_k
        
        results = self.vector_store.similarity_search(
            query=query,
            top_k=k,
            filter_metadata=filter_metadata
        )
        
        # 转换距离为相似度分数并过滤
        filtered_results = []
        for result in results:
            distance = result.get("distance", 0)
            score = 1 / (1 + distance)  # 转换为 0-1 的相似度分数
            
            if score >= score_threshold:
                result["score"] = round(score, 4)
                del result["distance"]  # 移除原始距离
                filtered_results.append(result)
        
        return filtered_results
    
    def retrieve_with_rerank(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank_top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        检索并重排序
        
        Args:
            query: 查询文本
            top_k: 最终返回结果数
            rerank_top_k: 重排序前检索的结果数
            
        Returns:
            重排序后的结果列表
        """
        k = top_k or self.top_k
        
        # 初步检索
        results = self.vector_store.similarity_search(
            query=query,
            top_k=rerank_top_k
        )
        
        if not results:
            return []
        
        # 简单的相关性重排序（基于查询与文档的关键词重叠）
        scored_results = []
        query_keywords = set(query.lower().split())
        
        for result in results:
            content = result.get("content", "").lower()
            content_keywords = set(content.split())
            
            # 计算 Jaccard 相似度
            overlap = len(query_keywords & content_keywords)
            union = len(query_keywords | content_keywords)
            jaccard = overlap / union if union > 0 else 0
            
            # 结合向量相似度和关键词相似度
            distance = result.get("distance", 0)
            vector_score = 1 / (1 + distance)
            combined_score = 0.7 * vector_score + 0.3 * jaccard
            
            result["score"] = round(combined_score, 4)
            del result["distance"]
            scored_results.append(result)
        
        # 排序
        scored_results.sort(key=lambda x: x["score"], reverse=True)
        
        return scored_results[:k]
    
    def get_relevant_context(
        self,
        query: str,
        max_context_length: int = 2000,
        top_k: Optional[int] = None
    ) -> str:
        """
        获取相关上下文（用于 RAG 回答）
        
        Args:
            query: 查询文本
            max_context_length: 最大上下文长度
            top_k: 检索结果数
            
        Returns:
            合并的上下文字符串
        """
        results = self.retrieve(query, top_k=top_k)
        
        contexts = []
        current_length = 0
        
        for result in results:
            content = result.get("content", "")
            score = result.get("score", 0)
            
            # 检查添加后是否超过最大长度
            if current_length + len(content) + 1 <= max_context_length:
                contexts.append(f"[相关度: {score:.2f}]\n{content}")
                current_length += len(content) + 1
            else:
                break
        
        return "\n\n".join(contexts)


# 全局检索器实例
_retriever: Optional[Retriever] = None


def get_retriever(
    vector_store: Optional[VectorStoreManager] = None,
    embedding_model: Optional[EmbeddingModel] = None,
    top_k: int = 5
) -> Retriever:
    """
    获取检索器实例
    
    Args:
        vector_store: 向量存储实例
        embedding_model: 嵌入模型实例
        top_k: 默认检索结果数
        
    Returns:
        检索器实例
    """
    global _retriever
    if _retriever is None:
        _retriever = Retriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            top_k=top_k
        )
    return _retriever


def reset_retriever() -> None:
    """重置检索器实例"""
    global _retriever
    _retriever = None
