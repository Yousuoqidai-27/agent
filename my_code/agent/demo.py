#!/usr/bin/env python3
"""
快速演示脚本

展示第三阶段架构的核心功能
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def demo_skill_router():
    """演示 Skill Router"""
    print("\n" + "="*60)
    print("演示 1: Skill Router")
    print("="*60)
    
    from src.skills.skill_router import route_to_skill
    
    test_queries = [
        "给张三发消息说我晚点到",
        "明天早上 8 点叫我起床",
        "打开微信",
        "北京天气怎么样",
        "提醒我下午 3 点开会",
    ]
    
    for query in test_queries:
        skill = route_to_skill(query)
        print(f"\nQuery: {query}")
        print(f"  → Skill: {skill}")
    
    print()


def demo_slot_parsing():
    """演示 Slot Parsing"""
    print("\n" + "="*60)
    print("演示 2: Slot Parsing")
    print("="*60)
    
    from src.skills import get_skill_parser
    from src.graph.state import MemoryData
    
    memory = MemoryData()
    
    test_cases = [
        ("communication", "给张三发消息说你好"),
        ("schedule", "明天早上 8 点叫我起床"),
        ("device", "打开微信"),
        ("info", "北京天气怎么样"),
    ]
    
    for skill_name, query in test_cases:
        parser = get_skill_parser(skill_name)
        if parser:
            result = parser(query, memory)
            print(f"\nSkill: {skill_name}")
            print(f"  Query: {query}")
            print(f"  Slots: {result.slots}")
            print(f"  Missing: {result.missing_slots}")
    
    print()


def demo_memory():
    """演示 Memory Manager"""
    print("\n" + "="*60)
    print("演示 3: Memory Manager")
    print("="*60)
    
    from src.memory.memory_manager import get_memory_manager
    
    manager = get_memory_manager()
    
    # 写入记忆
    print("\n写入记忆:")
    manager.update_working_memory("recent_contact", "张三")
    manager.update_working_memory("recent_city", "北京")
    print(f"  recent_contact = 张三")
    print(f"  recent_city = 北京")
    
    # 读取记忆
    print("\n读取记忆:")
    print(f"  recent_contact = {manager.get_recent_contact()}")
    print(f"  recent_city = {manager.get_recent_city()}")
    
    print()


def demo_state():
    """演示 AgentState"""
    print("\n" + "="*60)
    print("演示 4: AgentState 创建")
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
    
    print(f"\nAgentState 字段:")
    for key, value in state.items():
        if value is not None and value != [] and value != {}:
            print(f"  {key}: {type(value).__name__}")
        else:
            print(f"  {key}: {type(value).__name__} (empty)")
    
    print()


def demo_tools():
    """演示 Tools"""
    print("\n" + "="*60)
    print("演示 5: Mock Tools")
    print("="*60)
    
    from src.tools.send_message import send_message
    from src.tools.make_call import make_call
    from src.tools.set_alarm import set_alarm
    from src.tools.open_app import open_app
    from src.tools.get_weather import get_weather
    
    print("\n调用 Mock Tools:")
    
    result = send_message("张三", "你好")
    print(f"  send_message: {result}")
    
    result = make_call("李四")
    print(f"  make_call: {result}")
    
    result = set_alarm("08:00")
    print(f"  set_alarm: {result}")
    
    result = open_app("微信")
    print(f"  open_app: {result}")
    
    result = get_weather("北京")
    print(f"  get_weather: {result}")
    
    print()


def main():
    """主函数"""
    print("\n")
    print("*"*60)
    print("Mobile Agent 第三阶段架构演示")
    print("*"*60)
    
    demo_skill_router()
    demo_slot_parsing()
    demo_memory()
    demo_state()
    demo_tools()
    
    print("="*60)
    print("演示完成！")
    print("="*60)
    print("\n")
    print("下一步:")
    print("  1. 查看 README.md 了解完整文档")
    print("  2. 运行 python cli.py 进入交互模式")
    print("  3. 运行 python test_architecture.py 测试架构")
    print("  4. 查看 IMPLEMENTATION_SUMMARY.md 了解实现细节")
    print("\n")


if __name__ == "__main__":
    main()
