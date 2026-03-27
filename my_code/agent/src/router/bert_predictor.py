# -*- coding: utf-8 -*-
"""
BERT Tiny Router Predictor (6 分类版本)

使用训练好的 BERT Tiny Router 模型进行路由预测
支持两种模式：
1. 本地模型加载（直接加载 models/bert_tiny_router）
2. API 调用（通过 FastAPI 服务）

与 agent 系统完美对接，输出 RouterOutput 格式

模型为 6 分类单标签分类：
- DIRECT (0) → direct
- RETRIEVAL (1) → retrieval  
- TOOL (2) → skill
- CLARIFY (3) → clarify
- RECOVERY (4) → recovery
- REJECT (5) → reject
"""

import os
import torch
from typing import Dict, Optional, List
from dataclasses import dataclass
from pathlib import Path

# 尝试导入 requests（用于 API 调用）
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


@dataclass
class RouterOutput:
    """路由输出（与 agent 系统一致）"""
    route_type: str  # 'direct' | 'skill' | 'retrieval' | 'clarify' | 'recovery' | 'reject'
    confidence: float
    all_probs: Dict[str, float]  # 所有类别的概率
    label_id: int  # 原始标签 ID


class BERTTinyRouterPredictor:
    """
    BERT Tiny Router Predictor (6 分类版本)
    
    支持本地模型加载和 API 调用两种方式
    """
    
    # 路由标签映射（与训练时一致，6 分类）
    ROUTE2ID = {
        "DIRECT": 0,
        "RETRIEVAL": 1,
        "TOOL": 2,
        "CLARIFY": 3,
        "RECOVERY": 4,
        "REJECT": 5,
    }
    ID2ROUTE = {v: k for k, v in ROUTE2ID.items()}
    
    def __init__(
        self, 
        model_path: Optional[str] = None,
        api_url: Optional[str] = None,
        use_api: bool = False
    ):
        """
        初始化 Predictor
        
        Args:
            model_path: 本地模型路径，默认 "../../models/bert_tiny_router"
            api_url: API 服务地址，默认 "http://localhost:8002/router/predict"
            use_api: 是否使用 API 模式，默认 False（本地模式）
        """
        self.use_api = use_api
        self.api_url = api_url or "http://localhost:8002/router/predict"
        
        if not use_api:
            # 本地模式：加载模型
            self.model_path = model_path or "../../models/bert_tiny_router"
            self._load_local_model()
        else:
            # API 模式
            if not HAS_REQUESTS:
                raise ImportError("使用 API 模式需要安装 requests: pip install requests")
            self.model_path = None
            self.tokenizer = None
            self.model = None
            self.device = None
    
    def _load_local_model(self):
        """加载本地模型"""
        from transformers import BertTokenizer, BertForSequenceClassification
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载 tokenizer 和模型
        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
        self.model = BertForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, query: str) -> RouterOutput:
        """
        预测路由
        
        Args:
            query: 用户输入
            
        Returns:
            RouterOutput: 路由输出
        """
        if self.use_api:
            return self._predict_api(query)
        else:
            return self._predict_local(query)
    
    def _predict_local(self, query: str) -> RouterOutput:
        """本地模型预测（6 分类）"""
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
            add_special_tokens=True
        )
        
        # 移动到相同设备
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            pred_label = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_label].item()
            all_probs = probs[0].cpu().tolist()
        
        # 转换为 RouterOutput
        return self._convert_to_router_output(pred_label, confidence, all_probs)
    
    def _predict_api(self, query: str) -> RouterOutput:
        """API 调用预测"""
        try:
            response = requests.post(
                self.api_url,
                json={"text": query},
                headers={"Content-Type": "application/json"},
                timeout=5.0
            )
            response.raise_for_status()
            result = response.json()
            
            return RouterOutput(
                route_type=result["route_type"],
                confidence=result["confidence"],
                all_probs=result.get("all_probs", {}),
                label_id=result.get("label_id", -1)
            )
        except Exception as e:
            # API 调用失败时，降级为默认路由
            print(f"API 调用失败：{e}，使用默认路由")
            return RouterOutput(
                route_type="direct",
                confidence=0.5,
                all_probs={"direct": 0.5, "skill": 0.1, "retrieval": 0.1, "clarify": 0.1, "recovery": 0.1, "reject": 0.1},
                label_id=0
            )
    
    def _convert_to_router_output(self, pred_label: int, confidence: float, all_probs: List[float]) -> RouterOutput:
        """将模型预测结果转换为 RouterOutput"""
        route_label = self.ID2ROUTE[pred_label]
        route_type = route_label.lower()
        
        # 特殊映射：TOOL → skill（与 agent 系统一致）
        if route_type == "tool":
            route_type = "skill"
        
        # 构建所有类别的概率字典
        prob_dict = {}
        for i, prob in enumerate(all_probs):
            label_name = self.ID2ROUTE.get(i, f"LABEL_{i}")
            label_name_lower = label_name.lower()
            if label_name_lower == "tool":
                label_name_lower = "skill"
            prob_dict[label_name_lower] = prob
        
        return RouterOutput(
            route_type=route_type,
            confidence=confidence,
            all_probs=prob_dict,
            label_id=pred_label
        )
    
    def get_route_type(self, query: str) -> str:
        """
        便捷方法：只返回路由类型
        
        Args:
            query: 用户输入
            
        Returns:
            str: 路由类型
        """
        output = self.predict(query)
        return output.route_type
    
    def get_top_k_routes(self, query: str, k: int = 3) -> List[tuple]:
        """
        获取前 K 个最可能的路由
        
        Args:
            query: 用户输入
            k: 返回前 K 个
            
        Returns:
            List[tuple]: [(route_type, probability), ...]
        """
        output = self.predict(query)
        sorted_probs = sorted(output.all_probs.items(), key=lambda x: x[1], reverse=True)
        return sorted_probs[:k]


# 全局 predictor 实例（懒加载）
_predictor: Optional[BERTTinyRouterPredictor] = None


def get_predictor(
    model_path: Optional[str] = None,
    api_url: Optional[str] = None,
    use_api: bool = False
) -> BERTTinyRouterPredictor:
    """
    获取全局 predictor 实例
    
    Args:
        model_path: 本地模型路径
        api_url: API 服务地址
        use_api: 是否使用 API 模式
        
    Returns:
        BERTTinyRouterPredictor 实例
    """
    global _predictor
    if _predictor is None:
        _predictor = BERTTinyRouterPredictor(
            model_path=model_path,
            api_url=api_url,
            use_api=use_api
        )
    return _predictor


def predict_route(query: str) -> str:
    """
    便捷函数：预测路由
    
    Args:
        query: 用户输入
        
    Returns:
        str: 路由类型
    """
    predictor = get_predictor()
    output = predictor.predict(query)
    return output.route_type


def predict_with_confidence(query: str) -> RouterOutput:
    """
    便捷函数：预测路由并返回完整输出
    
    Args:
        query: 用户输入
        
    Returns:
        RouterOutput: 路由输出
    """
    predictor = get_predictor()
    return predictor.predict(query)


def get_top_k_routes(query: str, k: int = 3) -> List[tuple]:
    """
    便捷函数：获取前 K 个最可能的路由
    
    Args:
        query: 用户输入
        k: 返回前 K 个
        
    Returns:
        List[tuple]: [(route_type, probability), ...]
    """
    predictor = get_predictor()
    return predictor.get_top_k_routes(query, k)


# 重置全局 predictor（用于测试）
def reset_predictor():
    """重置全局 predictor"""
    global _predictor
    _predictor = None
