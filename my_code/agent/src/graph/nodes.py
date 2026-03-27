"""
LangGraph Agent 节点实现

每个节点是一个独立的函数，负责特定的处理逻辑
"""

from typing import Dict, Any, List
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.state import AgentState, RouterOutput, SkillOutput, MemoryData

# 可配置：使用 BERT 模型或 Mock 模型
# 使用方法：设置环境变量 USE_BERT_ROUTER=1 或修改此处
import os
if os.getenv("USE_BERT_ROUTER", "0") == "1":
    from src.router.bert_predictor import predict_with_confidence as predict_route
else:
    from src.router.mock_predictor import predict_route

from src.skills.skill_router import route_to_skill
from src.skills.base import SkillResult


def add_trace(state: AgentState, node_name: str, info: Dict[str, Any]) -> List[Dict]:
    """添加 trace 记录"""
    trace = state.get("trace", [])
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": node_name,
        "info": info
    }
    trace.append(trace_entry)
    return trace


def route_node(state: AgentState) -> AgentState:
    """
    路由决策节点
    
    输入：query
    输出：route_type
    """
    query = state["query"]
    trace = state.get("trace", [])
    
    # 调用路由预测器
    router_output = predict_route(query)
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "route",
        "info": {
            "query": query,
            "route_type": router_output.route_type,
            "confidence": router_output.confidence
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "router_output": router_output,
        "route_type": router_output.route_type,
        "trace": trace
    }


def skill_router_node(state: AgentState) -> AgentState:
    """
    Skill 分发节点
    
    输入：query, route_type='skill'
    输出：skill_name
    """
    query = state["query"]
    trace = state.get("trace", [])
    
    # 路由到具体 skill
    skill_name = route_to_skill(query)
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "skill_router",
        "info": {
            "skill_name": skill_name
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "skill_name": skill_name,
        "trace": trace
    }


def slot_parse_node(state: AgentState) -> AgentState:
    """
    Slot 解析节点
    
    输入：query, skill_name
    输出：slots, missing_slots, clarify_needed
    """
    query = state["query"]
    skill_name = state.get("skill_name")
    memory = state.get("memory", MemoryData())
    trace = state.get("trace", [])
    
    # 导入具体 skill 的 parse 函数
    from src.skills import get_skill_parser
    
    parser = get_skill_parser(skill_name)
    if parser:
        parse_result = parser(query, memory)
        slots = parse_result.get("slots", {})
        missing_slots = parse_result.get("missing_slots", [])
        clarify_needed = len(missing_slots) > 0
    else:
        slots = {}
        missing_slots = []
        clarify_needed = False
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "slot_parse",
        "info": {
            "skill_name": skill_name,
            "slots": slots,
            "missing_slots": missing_slots
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "slots": slots,
        "missing_slots": missing_slots,
        "clarify_needed": clarify_needed,
        "trace": trace
    }


def clarify_node(state: AgentState) -> AgentState:
    """
    澄清节点
    
    输入：query, missing_slots
    输出：clarify_question
    """
    missing_slots = state.get("missing_slots", [])
    skill_name = state.get("skill_name")
    trace = state.get("trace", [])
    
    # 生成澄清问题
    from src.skills import get_clarifier
    
    clarifier = get_clarifier(skill_name)
    if clarifier:
        clarify_question = clarifier(missing_slots)
    else:
        clarify_question = f"请问需要提供以下信息：{', '.join(missing_slots)}"
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "clarify",
        "info": {
            "clarify_question": clarify_question
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "clarify_question": clarify_question,
        "trace": trace
    }


def tool_execute_node(state: AgentState) -> AgentState:
    """
    工具执行节点
    
    输入：skill_name, slots
    输出：execution_result, success
    """
    skill_name = state.get("skill_name")
    slots = state.get("slots", {})
    trace = state.get("trace", [])
    
    # 导入具体 skill 的 execute 函数
    from src.skills import get_skill_executor
    
    executor = get_skill_executor(skill_name)
    if executor:
        try:
            result = executor(slots)
            success = True
            execution_result = result
            error_message = None
        except Exception as e:
            success = False
            execution_result = None
            error_message = str(e)
    else:
        success = False
        execution_result = None
        error_message = f"Skill not found: {skill_name}"
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "tool_execute",
        "info": {
            "skill_name": skill_name,
            "slots": slots,
            "success": success,
            "error_message": error_message
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "execution_result": execution_result,
        "success": success,
        "error_message": error_message,
        "trace": trace
    }


def recovery_node(state: AgentState) -> AgentState:
    """
    错误恢复节点
    
    输入：error_message
    输出：recovery_action
    """
    error_message = state.get("error_message")
    skill_name = state.get("skill_name")
    trace = state.get("trace", [])
    
    # 尝试恢复策略
    from src.skills import get_skill_recovery
    
    recovery = get_skill_recovery(skill_name)
    if recovery:
        recovery_result = recovery(error_message)
        # 更新 slots 或其他状态
        if recovery_result.get("retry", False):
            state["slots"].update(recovery_result.get("updated_slots", {}))
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "recovery",
        "info": {
            "error_message": error_message,
            "recovery_action": "retry"
        }
    }
    trace.append(trace_entry)
    
    return state


def retrieval_node(state: AgentState) -> AgentState:
    """
    检索节点
    
    输入：query
    输出：retrieval_docs
    """
    query = state["query"]
    trace = state.get("trace", [])
    
    # 调用检索模块
    from src.rag.retriever import retrieve_docs
    
    docs = retrieve_docs(query, top_k=3)
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "retrieval",
        "info": {
            "query": query,
            "num_docs": len(docs)
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "retrieval_docs": docs,
        "trace": trace
    }


def memory_update_node(state: AgentState) -> AgentState:
    """
    记忆更新节点
    
    输入：slots, execution_result
    输出：updated memory
    """
    slots = state.get("slots", {})
    execution_result = state.get("execution_result")
    memory = state.get("memory", MemoryData())
    trace = state.get("trace", [])
    
    # 更新 working memory
    working_memory = memory.get("working_memory", {})
    
    # 提取重要信息到 memory
    if "contact" in slots:
        working_memory["recent_contact"] = slots["contact"]
    if "time" in slots:
        working_memory["recent_time"] = slots["time"]
    if "city" in slots:
        working_memory["recent_city"] = slots["city"]
    
    memory["working_memory"] = working_memory
    
    # 添加 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "memory_update",
        "info": {
            "updated_memory": working_memory
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "memory": memory,
        "trace": trace
    }


def final_node(state: AgentState) -> AgentState:
    """
    最终节点
    
    汇总所有结果，生成最终响应
    """
    trace = state.get("trace", [])
    
    # 添加最终 trace
    trace_entry = {
        "timestamp": datetime.now().isoformat(),
        "node": "final",
        "info": {
            "success": state.get("success", False),
            "route_type": state.get("route_type")
        }
    }
    trace.append(trace_entry)
    
    return {
        **state,
        "trace": trace
    }
