"""
LangGraph AgentState 定义

统一的图状态管理，包含：
- query 信息
- 路由决策
- skill 信息
- slots 信息
- memory
- 执行结果
"""

from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class RouterOutput:
    """路由输出"""
    route_type: str  # 'direct' | 'skill' | 'retrieval' | 'reject'
    confidence: float
    need_tool: bool
    need_retrieval: bool
    need_clarify: bool
    can_direct_answer: bool


@dataclass
class SkillOutput:
    """Skill 执行结果"""
    skill_name: str
    tool_name: str
    slots: Dict[str, Any]
    success: bool
    result: Any
    clarify_needed: bool
    clarify_question: Optional[str] = None


@dataclass
class MemoryData:
    """记忆数据"""
    working_memory: Dict[str, Any] = field(default_factory=dict)
    preferences: Dict[str, Any] = field(default_factory=dict)


class AgentState(TypedDict):
    """
    LangGraph Agent 状态
    
    所有节点共享的状态结构
    """
    # 输入
    query: str
    
    # 路由信息
    router_output: Optional[RouterOutput]
    route_type: Optional[str]
    
    # Skill 信息
    skill_name: Optional[str]
    skill_output: Optional[SkillOutput]
    
    # Slot 信息
    slots: Dict[str, Any]
    missing_slots: List[str]
    
    # 澄清信息
    clarify_needed: bool
    clarify_question: Optional[str]
    clarify_history: List[str]
    
    # Memory
    memory: MemoryData
    
    # Retrieval
    retrieval_docs: Optional[List[Dict[str, Any]]]
    retrieval_query: Optional[str]
    
    # 执行结果
    execution_result: Optional[Any]
    success: bool
    error_message: Optional[str]
    
    # Trace（用于调试）
    trace: List[Dict[str, Any]]
