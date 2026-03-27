#!/usr/bin/env python3
"""
测试第三阶段架构完整性
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """测试所有模块导入"""
    print("="*60)
    print("测试模块导入...")
    print("="*60)
    
    try:
        from src.graph.state import AgentState, RouterOutput, SkillOutput, MemoryData
        print("✓ src.graph.state")
    except Exception as e:
        print(f"✗ src.graph.state: {e}")
    
    try:
        from src.graph.graph import get_agent_app
        print("✓ src.graph.graph")
    except Exception as e:
        print(f"✗ src.graph.graph: {e}")
    
    try:
        from src.skills import get_skill_parser, get_skill_executor
        print("✓ src.skills")
    except Exception as e:
        print(f"✗ src.skills: {e}")
    
    try:
        from src.skills.skill_router import route_to_skill
        print("✓ src.skills.skill_router")
    except Exception as e:
        print(f"✗ src.skills.skill_router: {e}")
    
    try:
        from src.memory.memory_manager import get_memory_manager
        print("✓ src.memory")
    except Exception as e:
        print(f"✗ src.memory: {e}")
    
    try:
        from src.rag.retriever import get_retriever, retrieve_docs
        print("✓ src.rag")
    except Exception as e:
        print(f"✗ src.rag: {e}")
    
    try:
        from src.router.mock_predictor import predict_route
        print("✓ src.router.mock_predictor")
    except Exception as e:
        print(f"✗ src.router.mock_predictor: {e}")
    
    print("\n")


def test_skill_router():
    """测试 Skill Router"""
    print("="*60)
    print("测试 Skill Router...")
    print("="*60)
    
    from src.skills.skill_router import route_to_skill
    
    test_cases = [
        ("给张三发消息", "communication"),
        ("明天早上叫我起床", "schedule"),
        ("打开微信", "device"),
        ("北京天气", "info"),
    ]
    
    for query, expected in test_cases:
        result = route_to_skill(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} {query} -> {result} (expected: {expected})")
    
    print("\n")


def test_memory():
    """测试 Memory Manager"""
    print("="*60)
    print("测试 Memory Manager...")
    print("="*60)
    
    from src.memory.memory_manager import get_memory_manager
    
    manager = get_memory_manager()
    
    # 测试写入
    manager.update_working_memory("test_key", "test_value")
    
    # 测试读取
    value = manager.get_working_memory().get("test_key")
    status = "✓" if value == "test_value" else "✗"
    print(f"{status} Memory write/read: {value}")
    
    print("\n")


def test_state():
    """测试 AgentState"""
    print("="*60)
    print("测试 AgentState...")
    print("="*60)
    
    from src.graph.state import AgentState, MemoryData
    
    state = AgentState(
        query="测试 query",
        router_output=None,
        route_type=None,
        skill_name=None,
        skill_output=None,
        slots={},
        missing_slots=[],
        clarify_needed=False,
        clarify_question=None,
        clarify_history=[],
        memory=MemoryData(),
        retrieval_docs=None,
        retrieval_query=None,
        execution_result=None,
        success=False,
        error_message=None,
        trace=[]
    )
    
    print(f"✓ AgentState 创建成功")
    print(f"  query: {state['query']}")
    print(f"  memory: {state['memory']}")
    
    print("\n")


def main():
    """主测试函数"""
    print("\n")
    print("*"*60)
    print("第三阶段架构完整性测试")
    print("*"*60)
    print("\n")
    
    test_imports()
    test_skill_router()
    test_memory()
    test_state()
    
    print("="*60)
    print("测试完成！")
    print("="*60)
    print("\n")
    print("项目结构已创建完成，请查看 README.md 了解使用方法")
    print("\n")


if __name__ == "__main__":
    main()
