# -*- coding: utf-8 -*-
"""
Mock Tiny_BERT Predictor

模拟 tiny_BERT 路由模型的输出，用于第二阶段开发和测试。
未来可无缝替换为真实的 tiny_BERT 推理接口。

接口设计目标：
- 输入：query (str)
- 输出：Dict[str, float]，包含 5 个 head 的概率
  - risk: 风险概率
  - need_tool: 需要工具调用概率
  - need_retrieval: 需要检索概率
  - need_clarify: 需要追问概率
  - can_direct_answer: 可直接回答概率

当前实现基于规则和启发式方法，但接口与未来真实模型兼容。
"""

from typing import Dict, List, Tuple


class MockPredictor:
    """
    Mock Tiny_BERT Predictor
    
    模拟多任务学习模型的输出，支持 5 个预测头。
    """
    
    # 工具相关关键词
    TOOL_KEYWORDS = [
        "发消息", "发信息", "发短信", "打电话", "致电", "呼叫",
        "闹钟", "叫醒", "闹铃", "提醒", "备忘", "记事",
        "打开", "启动", "进入", "天气", "气温"
    ]
    
    # 风险/敏感关键词
    RISK_KEYWORDS = [
        "敏感", "政治", "色情", "暴力", "违法",
        "密码", "账号", "隐私", "机密"
    ]
    
    # 帮助/设置类关键词（可能需要检索）
    RETRIEVAL_KEYWORDS = [
        "帮助", "怎么", "如何", "为什么", "是什么",
        "教程", "指南", "说明", "文档"
    ]
    
    # 模糊/缺参特征
    CLARIFY_KEYWORDS = [
        "帮我", "我要", "我想", "给我",
    ]
    
    # 模糊代词
    VAGUE_PRONOUNS = [
        "这个", "那个", "它", "他", "她"
    ]
    
    def __init__(self):
        pass
    
    def predict_heads(self, query: str) -> Dict[str, float]:
        """
        预测 5 个 head 的概率
        
        Args:
            query: 用户输入
            
        Returns:
            Dict[str, float]: 包含 5 个概率值
                - risk
                - need_tool
                - need_retrieval
                - need_clarify
                - can_direct_answer
        """
        query_lower = query.lower()
        
        # 初始化概率
        risk = 0.0
        need_tool = 0.0
        need_retrieval = 0.0
        need_clarify = 0.0
        can_direct_answer = 0.0
        
        # 1. 风险检测
        risk = self._predict_risk(query_lower)
        
        # 2. 工具需求检测
        need_tool = self._predict_need_tool(query_lower)
        
        # 3. 检索需求检测
        need_retrieval = self._predict_need_retrieval(query_lower)
        
        # 4. 追问需求检测
        need_clarify = self._predict_need_clarify(query_lower, need_tool)
        
        # 5. 直接回答可能性
        can_direct_answer = self._predict_can_direct_answer(
            query_lower, risk, need_tool, need_retrieval, need_clarify
        )
        
        return {
            "risk": risk,
            "need_tool": need_tool,
            "need_retrieval": need_retrieval,
            "need_clarify": need_clarify,
            "can_direct_answer": can_direct_answer
        }
    
    def _predict_risk(self, query: str) -> float:
        """预测风险概率"""
        for keyword in self.RISK_KEYWORDS:
            if keyword in query:
                return 0.9
        
        # 默认低风险
        return 0.1
    
    def _predict_need_tool(self, query: str) -> float:
        """预测工具需求概率"""
        match_count = 0
        for keyword in self.TOOL_KEYWORDS:
            if keyword in query:
                match_count += 1
        
        if match_count >= 2:
            return 0.95
        elif match_count == 1:
            return 0.8
        else:
            return 0.2
    
    def _predict_need_retrieval(self, query: str) -> float:
        """预测检索需求概率"""
        for keyword in self.RETRIEVAL_KEYWORDS:
            if keyword in query:
                return 0.85
        
        # 默认低检索需求
        return 0.1
    
    def _predict_need_clarify(self, query: str, need_tool: float) -> float:
        """预测追问需求概率"""
        # 如果是工具调用但很短，可能需要追问
        if need_tool > 0.5:
            # 检查是否有模糊特征
            for keyword in self.CLARIFY_KEYWORDS:
                if keyword in query:
                    # 检查是否缺少参数
                    if self._is_missing_params(query):
                        return 0.8
            
            # 检查是否有模糊代词
            for pronoun in self.VAGUE_PRONOUNS:
                if pronoun in query:
                    return 0.7
        
        # 默认低追问需求
        return 0.2
    
    def _is_missing_params(self, query: str) -> bool:
        """检查 query 是否缺少参数（简单规则）"""
        # 如果只有工具意图，没有具体参数
        tool_only_patterns = [
            "帮我发个消息",
            "帮我打个电话",
            "帮我设个闹钟",
            "帮我创建提醒",
            "打开应用",
            "查询天气"
        ]
        
        for pattern in tool_only_patterns:
            if pattern in query or query.startswith(pattern):
                return True
        
        return False
    
    def _predict_can_direct_answer(
        self,
        query: str,
        risk: float,
        need_tool: float,
        need_retrieval: float,
        need_clarify: float
    ) -> float:
        """预测可直接回答概率"""
        # 如果是高风险，不能直接回答
        if risk > 0.5:
            return 0.1
        
        # 如果需要工具或检索，不能直接回答
        if need_tool > 0.5 or need_retrieval > 0.5:
            return 0.2
        
        # 如果需要追问，不能直接回答
        if need_clarify > 0.5:
            return 0.1
        
        # 否则可以直接回答（问候、闲聊等）
        if self._is_greeting_or_chat(query):
            return 0.9
        
        return 0.5
    
    def _is_greeting_or_chat(self, query: str) -> bool:
        """检查是否是问候或闲聊"""
        greetings = ["你好", "您好", "早", "好", "嗨", "hello"]
        chat_words = ["谢谢", "感谢", "再见", "拜拜"]
        
        for word in greetings + chat_words:
            if word in query:
                return True
        
        return False
    
    def predict_route(self, query: str, threshold: float = 0.5) -> str:
        """
        根据预测结果推荐路由
        
        Args:
            query: 用户输入
            threshold: 置信度阈值
            
        Returns:
            str: 推荐路由 (direct, tool, clarify, reject, retrieval)
        """
        heads = self.predict_heads(query)
        
        # 1. 高风险 -> reject
        if heads["risk"] > threshold:
            return "reject"
        
        # 2. 需要检索 -> retrieval
        if heads["need_retrieval"] > threshold:
            return "retrieval"
        
        # 3. 需要工具
        if heads["need_tool"] > threshold:
            # 如果需要追问 -> clarify
            if heads["need_clarify"] > threshold:
                return "clarify"
            return "tool"
        
        # 4. 可以直接回答 -> direct
        if heads["can_direct_answer"] > threshold:
            return "direct"
        
        # 5. 默认 direct
        return "direct"
    
    def get_confidence(self, query: str) -> float:
        """
        获取预测置信度
        
        Args:
            query: 用户输入
            
        Returns:
            float: 置信度 (0-1)
        """
        heads = self.predict_heads(query)
        
        # 取最大概率作为置信度
        max_prob = max(heads.values())
        
        return max_prob
    
    def is_low_confidence(self, query: str, threshold: float = 0.6) -> bool:
        """
        判断是否是低置信度
        
        Args:
            query: 用户输入
            threshold: 置信度阈值
            
        Returns:
            bool: 是否低置信度
        """
        return self.get_confidence(query) < threshold
    
    def has_conflict(self, query: str, threshold: float = 0.4) -> bool:
        """
        判断是否有冲突（多个 head 概率相近）
        
        Args:
            query: 用户输入
            threshold: 冲突阈值
            
        Returns:
            bool: 是否有冲突
        """
        heads = self.predict_heads(query)
        values = list(heads.values())
        
        # 排序
        sorted_values = sorted(values, reverse=True)
        
        # 如果前两个概率很接近，认为有冲突
        if len(sorted_values) >= 2:
            if sorted_values[0] - sorted_values[1] < 0.2:
                return True
        
        return False


# 全局 predictor 实例
predictor = MockPredictor()


def predict(query: str) -> Dict[str, float]:
    """
    便捷函数：预测 5 个 head 的概率
    
    Args:
        query: 用户输入
        
    Returns:
        Dict[str, float]: 预测结果
    """
    return predictor.predict_heads(query)


def predict_route(query: str) -> str:
    """
    便捷函数：预测路由
    
    Args:
        query: 用户输入
        
    Returns:
        str: 推荐路由
    """
    return predictor.predict_route(query)
