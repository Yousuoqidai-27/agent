"""
嵌入模型
支持本地模型和 API 模型
"""

import os
from typing import List, Optional, Union
import numpy as np


class EmbeddingModel:
    """嵌入模型基类"""
    
    def __init__(self, model_name: str = "default"):
        self.model_name = model_name
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        获取文本的嵌入向量
        
        Args:
            texts: 单个文本或文本列表
            
        Returns:
            嵌入向量数组
        """
        raise NotImplementedError
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        获取查询文本的嵌入向量
        
        Args:
            query: 查询文本
            
        Returns:
            嵌入向量
        """
        return self.embed(query)


class DummyEmbedding(EmbeddingModel):
    """简单的基于内容的嵌入模型（用于测试）"""
    
    def __init__(self, dimension: int = 384):
        super().__init__("dummy")
        self.dimension = dimension
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = []
        for text in texts:
            # 使用字符的 Unicode 值创建简单的特征向量
            # 这提供了一个基于内容的稳定表示
            features = np.zeros(self.dimension)
            for i, char in enumerate(text):
                if i >= self.dimension:
                    break
                features[i] = ord(char) / 255.0  # 归一化到 0-1
            
            # 添加基于词汇的特征
            words = text.lower().split()
            for idx, word in enumerate(words[:self.dimension]):
                features[idx % self.dimension] += len(word) / 100.0
            
            # 归一化
            norm = np.linalg.norm(features)
            if norm > 0:
                features = features / norm
            
            embeddings.append(features)
        
        return np.array(embeddings)


class HuggingFaceEmbedding(EmbeddingModel):
    """HuggingFace 嵌入模型"""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu",
        normalize: bool = True
    ):
        """
        初始化 HuggingFace 嵌入模型
        
        Args:
            model_name: 模型名称
            device: 设备 ('cpu', 'cuda', 'mps')
            normalize: 是否归一化向量
        """
        super().__init__(model_name)
        self.device = device
        self.normalize = normalize
        self._model = None
        self._tokenizer = None
    
    def _load_model(self):
        """懒加载模型"""
        if self._model is None:
            try:
                from transformers import AutoTokenizer, AutoModel
                import torch
                
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)
                self._model.to(self.device)
                self._model.eval()
            except ImportError:
                raise ImportError("请安装 transformers: pip install transformers torch")
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """获取嵌入向量"""
        self._load_model()
        
        if isinstance(texts, str):
            texts = [texts]
        
        import torch
        
        with torch.no_grad():
            # Tokenize
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            # 获取模型输出
            output = self._model(**encoded)
            
            # 使用 mean pooling 作为句子嵌入
            attention_mask = encoded['attention_mask']
            token_embeddings = output.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            
            if self.normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
            return embeddings.cpu().numpy()


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI 嵌入模型"""
    
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None
    ):
        """
        初始化 OpenAI 嵌入模型
        
        Args:
            model: 模型名称
            api_key: API 密钥
            base_url: API 基础 URL
        """
        super().__init__(model)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """获取嵌入向量"""
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        
        if not self.api_key:
            raise ValueError("请设置 OPENAI_API_KEY 环境变量或传入 api_key")
        
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        
        response = client.embeddings.create(
            model=self.model_name,
            input=texts
        )
        
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings)


class ZhipuAIEmbedding(EmbeddingModel):
    """智谱 AI 嵌入模型"""
    
    def __init__(
        self,
        model: str = "embedding-3",
        api_key: Optional[str] = None
    ):
        """
        初始化智谱 AI 嵌入模型
        
        Args:
            model: 模型名称
            api_key: API 密钥
        """
        super().__init__(model)
        self.api_key = api_key or os.getenv("ZHIPUAI_API_KEY")
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """获取嵌入向量"""
        if isinstance(texts, str):
            texts = [texts]
        
        if not self.api_key:
            raise ValueError("请设置 ZHIPUAI_API_KEY 环境变量或传入 api_key")
        
        try:
            from zhipuai import ZhipuAI
        except ImportError:
            raise ImportError("请安装 zhipuai: pip install zhipuai")
        
        client = ZhipuAI(api_key=self.api_key)
        
        response = client.embeddings.create(
            model=self.model_name,
            input=texts
        )
        
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings)


# 全局嵌入模型实例
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model(
    model_type: str = "dummy",
    **kwargs
) -> EmbeddingModel:
    """
    获取嵌入模型实例
    
    Args:
        model_type: 模型类型 ('dummy', 'huggingface', 'openai', 'zhipuai')
        **kwargs: 其他参数
        
    Returns:
        嵌入模型实例
    """
    global _embedding_model
    
    if _embedding_model is not None:
        return _embedding_model
    
    if model_type == "dummy":
        _embedding_model = DummyEmbedding(**kwargs)
    elif model_type == "huggingface":
        _embedding_model = HuggingFaceEmbedding(**kwargs)
    elif model_type == "openai":
        _embedding_model = OpenAIEmbedding(**kwargs)
    elif model_type == "zhipuai":
        _embedding_model = ZhipuAIEmbedding(**kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    return _embedding_model


def set_embedding_model(model: EmbeddingModel) -> None:
    """设置全局嵌入模型"""
    global _embedding_model
    _embedding_model = model


def reset_embedding_model() -> None:
    """重置全局嵌入模型"""
    global _embedding_model
    _embedding_model = None
