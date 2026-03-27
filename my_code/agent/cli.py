#!/usr/bin/env python3
"""
CLI 工具

Agent 交互入口，支持：
- 单条 query 测试
- Debug trace
- Benchmark
"""

import sys
import json
from pathlib import Path
from typing import Optional

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from src.graph.graph import get_agent_app
from src.graph.state import AgentState, MemoryData
from src.memory.memory_manager import get_memory_manager


class AgentCLI:
    """Agent CLI"""
    
    def __init__(self, debug: bool = False):
        self.debug = debug
        self.app = get_agent_app()
        self.memory_manager = get_memory_manager()
    
    def run_query(self, query: str) -> dict:
        """运行单条 query"""
        # 初始化状态
        initial_state = AgentState(
            query=query,
            router_output=None,
            route_type=None,
            skill_name=None,
            skill_output=None,
            slots={},
            missing_slots=[],
            clarify_needed=False,
            clarify_question=None,
            clarify_history=[],
            memory=MemoryData(
                working_memory=self.memory_manager.get_working_memory(),
                preferences={}
            ),
            retrieval_docs=None,
            retrieval_query=None,
            execution_result=None,
            success=False,
            error_message=None,
            trace=[]
        )
        
        # 运行图
        result = self.app.invoke(initial_state)
        
        # 更新 memory
        if 'memory' in result:
            self.memory_manager.working_memory = result['memory'].get('working_memory', {})
        
        return result
    
    def print_trace(self, result: dict):
        """打印 trace"""
        trace = result.get('trace', [])
        
        print("\n" + "="*60)
        print("执行 Trace:")
        print("="*60)
        
        for entry in trace:
            node = entry.get('node', 'unknown')
            info = entry.get('info', {})
            timestamp = entry.get('timestamp', '')
            
            print(f"\n[{node.upper()}]")
            for key, value in info.items():
                if value is not None:
                    print(f"  {key}: {value}")
        
        print("\n" + "="*60)
        print(f"最终结果：{'成功' if result.get('success') else '失败'}")
        print(f"路由类型：{result.get('route_type')}")
        if result.get('execution_result'):
            print(f"执行结果：{result['execution_result']}")
        print("="*60)
    
    def interactive_mode(self):
        """交互模式"""
        print("="*60)
        print("Agent CLI 交互模式")
        print("输入 query 开始对话，输入 'quit' 退出")
        print("="*60)
        
        while True:
            try:
                query = input("\n[USER] ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("再见！")
                    break
                
                if not query:
                    continue
                
                # 运行 query
                result = self.run_query(query)
                
                # 打印结果
                if self.debug:
                    self.print_trace(result)
                
                # 检查是否需要澄清
                if result.get('clarify_needed'):
                    clarify_question = result.get('clarify_question')
                    print(f"[CLARIFY] {clarify_question}")
                else:
                    print(f"[RESPONSE] 处理完成")
                    if result.get('execution_result'):
                        print(f"[RESULT] {result['execution_result']}")
                
            except KeyboardInterrupt:
                print("\n再见！")
                break
            except Exception as e:
                print(f"[ERROR] {e}")
                if self.debug:
                    import traceback
                    traceback.print_exc()


def main():
    """CLI 入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Agent CLI')
    parser.add_argument('--debug', action='store_true', help='Debug 模式')
    parser.add_argument('--query', type=str, help='单条 query')
    parser.add_argument('--benchmark', action='store_true', help='运行 benchmark')
    
    args = parser.parse_args()
    
    cli = AgentCLI(debug=args.debug)
    
    if args.benchmark:
        # 运行 benchmark
        from src.eval.eval_e2e import run_benchmark
        run_benchmark()
    elif args.query:
        # 单条 query
        result = cli.run_query(args.query)
        cli.print_trace(result)
    else:
        # 交互模式
        cli.interactive_mode()


if __name__ == "__main__":
    main()
