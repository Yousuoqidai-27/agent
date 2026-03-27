# -*- coding: utf-8 -*-
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from agent.state import AgentState
from agent.router import Router
from agent.executor import Executor
from agent.clarifier import Clarifier
from agent.recovery import Recovery
from tools.registry import ToolRegistry

# 导入工具并注册
from tools.send_message import send_message
from tools.make_call import make_call
from tools.set_alarm import set_alarm
from tools.create_reminder import create_reminder
from tools.open_app import open_app
from tools.get_weather import get_weather


class MobileAgent:
    """
    移动端语音助手 Agent
    
    核心流程：
    1. 用户输入 query
    2. Router 判断 route（direct/tool/clarify/reject）
    3. direct -> 返回简单文本结果
    4. tool -> Executor 执行工具
       - 参数齐全 -> 执行工具 -> 返回结果
       - 参数缺失 -> Clarifier 追问
       - 执行失败 -> Recovery 恢复
    5. clarify -> 输出追问
    6. reject -> 直接拒答
    """
    
    def __init__(self):
        # 初始化工具注册表
        self.registry = ToolRegistry()
        
        # 注册工具
        self.registry.register("send_message", send_message)
        self.registry.register("make_call", make_call)
        self.registry.register("set_alarm", set_alarm)
        self.registry.register("create_reminder", create_reminder)
        self.registry.register("open_app", open_app)
        self.registry.register("get_weather", get_weather)
        
        # 初始化模块
        self.router = Router()
        self.executor = Executor(self.registry)
        self.clarifier = Clarifier(self.registry)
        self.recovery = Recovery()
        
        # 初始化状态
        self.state = AgentState()
    
    def process(self, query: str) -> str:
        """
        处理用户输入
        
        Args:
            query: 用户输入
            
        Returns:
            Agent 响应
        """
        # 重置状态（保留对话历史）
        self.state.reset()
        
        # 设置当前 query
        self.state.current_query = query
        
        # 添加到对话历史
        self.state.add_dialog_turn("user", query)
        
        # 1. 路由决策
        route = self.router.route(self.state)
        
        print(f"[Route] {route}")
        print(f"[Candidate Tools] {self.state.candidate_tools}")
        
        # 2. 根据路由执行
        if route == "reject":
            response = self._handle_reject()
        elif route == "direct":
            response = self._handle_direct()
        elif route == "tool":
            response = self._handle_tool()
        else:
            response = "抱歉，我没有理解您的意思。"
        
        # 添加到对话历史
        self.state.add_dialog_turn("assistant", response)
        
        return response
    
    def _handle_reject(self) -> str:
        """处理拒答"""
        response = "抱歉，这个问题我暂时无法回答。"
        self.state.final_response = response
        return response
    
    def _handle_direct(self) -> str:
        """处理直接回复"""
        # 第一阶段简单 mock 回复
        query = self.state.current_query
        
        # 简单匹配
        if any(kw in query for kw in ["你好", "您好", "早"]):
            response = "您好！我是您的智能助手，有什么可以帮您的吗？"
        elif any(kw in query for kw in ["谢谢", "感谢"]):
            response = "不客气！有其他需要帮助的吗？"
        elif any(kw in query for kw in ["再见", "拜拜"]):
            response = "再见！祝您有愉快的一天！"
        elif any(kw in query for kw in ["帮助", "帮忙"]):
            response = "我可以帮助您发消息、打电话、设闹钟、创建提醒、打开应用、查询天气等。请告诉我您需要什么帮助？"
        else:
            response = "我明白了。这是一个很好的问题，我会尽力为您提供帮助。"
        
        self.state.final_response = response
        return response
    
    def _handle_tool(self) -> str:
        """处理工具调用"""
        # 执行工具
        success, result = self.executor.execute(self.state)
        
        print(f"[Executor Result] success={success}, result={result}")
        print(f"[Filled Slots] {self.state.filled_slots}")
        print(f"[Missing Slots] {self.state.missing_slots}")
        
        if result == "missing_slots":
            # 需要追问
            return self._handle_clarify()
        elif result == "error":
            # 执行失败，需要恢复
            return self._handle_recovery()
        elif success:
            # 成功执行
            return self.state.final_response
        else:
            # 其他情况
            return "抱歉，操作失败了。"
    
    def _handle_clarify(self) -> str:
        """处理追问"""
        response = self.clarifier.clarify(self.state)
        
        if not response:
            response = "抱歉，我没有理解您的意思。"
        
        print(f"[Clarify] {response}")
        return response
    
    def _handle_recovery(self) -> str:
        """处理恢复"""
        action, response = self.recovery.recover(self.state)
        
        print(f"[Recovery] action={action}, response={response}")
        return response


def main():
    """主函数 - 演示最小可运行流程"""
    print("=" * 60)
    print("移动端语音助手 Agent - 第一阶段 MVP")
    print("=" * 60)
    print()
    
    agent = MobileAgent()
    
    # 演示 case
    test_cases = [
        # Case 1: 成功执行
        "给张三发消息说我晚十分钟到",
        
        # Case 2: 缺参追问
        "帮我发个消息",
        
        # Case 3: 恢复场景（应用未安装）
        "打开飞书",
        
        # Case 4: 直接回复
        "你好",
        
        # Case 5: 打电话
        "给李四打电话",
        
        # Case 6: 设闹钟
        "明天早上 7 点叫我起床",
        
        # Case 7: 查天气
        "北京今天天气怎么样"
    ]
    
    for i, query in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Case {i}: {query}")
        print(f"{'='*60}")
        
        response = agent.process(query)
        
        print(f"\n[Response] {response}")
        print()
    
    print("=" * 60)
    print("演示完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
