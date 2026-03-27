"""
LangGraph Agent 图构建

使用 LangGraph 构建完整的 Agent 状态流
"""

from langgraph.graph import StateGraph, END
from typing import Dict, Any
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.state import AgentState, RouterOutput, SkillOutput, MemoryData

# 导入各个节点函数
from src.graph.nodes import (
    route_node,
    skill_router_node,
    slot_parse_node,
    clarify_node,
    tool_execute_node,
    recovery_node,
    retrieval_node,
    memory_update_node,
    final_node
)


def create_agent_graph() -> StateGraph:
    """
    创建 Agent LangGraph
    
    节点流程：
    1. route_node: 路由决策
    2. skill_router_node: Skill 分发
    3. slot_parse_node: Slot 解析
    4. clarify_node: 澄清（如果需要）
    5. tool_execute_node: 工具执行
    6. recovery_node: 错误恢复
    7. retrieval_node: 检索（如果需要）
    8. memory_update_node: 记忆更新
    9. final_node: 最终处理
    """
    
    # 创建图
    workflow = StateGraph(AgentState)
    
    # 添加所有节点
    workflow.add_node("route", route_node)
    workflow.add_node("skill_router", skill_router_node)
    workflow.add_node("slot_parse", slot_parse_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("tool_execute", tool_execute_node)
    workflow.add_node("recovery", recovery_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("memory_update", memory_update_node)
    workflow.add_node("final", final_node)
    
    # 设置入口点
    workflow.set_entry_point("route")
    
    # 定义边
    # 路由节点后根据 route_type 分发
    workflow.add_conditional_edges(
        "route",
        route_decision,
        {
            "skill": "skill_router",
            "retrieval": "retrieval",
            "direct": "final",
            "reject": "final"
        }
    )
    
    # Skill router 到 slot parse
    workflow.add_edge("skill_router", "slot_parse")
    
    # Slot parse 后判断是否需要澄清
    workflow.add_conditional_edges(
        "slot_parse",
        clarify_decision,
        {
            "clarify": "clarify",
            "execute": "tool_execute"
        }
    )
    
    # 澄清后重新 slot parse 或直接执行
    workflow.add_edge("clarify", "slot_parse")
    
    # 工具执行后判断是否成功
    workflow.add_conditional_edges(
        "tool_execute",
        success_decision,
        {
            "success": "memory_update",
            "error": "recovery"
        }
    )
    
    # 恢复后重试或结束
    workflow.add_conditional_edges(
        "recovery",
        recovery_decision,
        {
            "retry": "tool_execute",
            "end": "final"
        }
    )
    
    # Retrieval 到最终
    workflow.add_edge("retrieval", "final")
    
    # Memory update 到最终
    workflow.add_edge("memory_update", "final")
    
    # 编译图
    app = workflow.compile()
    
    return app


def route_decision(state: AgentState) -> str:
    """路由决策函数"""
    route_type = state.get("route_type")
    if route_type is None:
        router_output = state.get("router_output")
        if router_output:
            route_type = router_output.route_type
    
    return route_type if route_type in ["skill", "retrieval", "direct", "reject"] else "skill"


def clarify_decision(state: AgentState) -> str:
    """澄清决策函数"""
    clarify_needed = state.get("clarify_needed", False)
    if clarify_needed:
        return "clarify"
    return "execute"


def success_decision(state: AgentState) -> str:
    """成功决策函数"""
    success = state.get("success", False)
    if success:
        return "success"
    return "error"


def recovery_decision(state: AgentState) -> str:
    """恢复决策函数"""
    # 如果恢复成功，重试执行
    return "retry"


# 导出编译后的图
def get_agent_app() -> StateGraph:
    """获取 Agent 应用实例"""
    return create_agent_graph()


if __name__ == "__main__":
    # 测试图创建
    app = get_agent_app()
    print("✓ LangGraph Agent 创建成功")
    print(f"图节点：{list(app.nodes.keys())}")
