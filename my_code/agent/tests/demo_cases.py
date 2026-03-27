"""
演示测试用例

包含更多测试场景，用于验证 Agent 的各项功能
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from main import MobileAgent


def run_test_cases():
    """运行所有测试用例"""
    agent = MobileAgent()
    
    # 测试用例分类
    test_suites = {
        "成功执行场景": [
            ("发消息 - 成功", "给张三发消息说我晚十分钟到"),
            ("打电话 - 成功", "给李四打电话"),
            ("设闹钟 - 成功", "明天早上 7 点叫我起床"),
            ("创建提醒 - 成功", "提醒我下午 3 点开会"),
            ("打开应用 - 成功", "打开微信"),
            ("查天气 - 成功", "北京今天天气怎么样"),
        ],
        
        "缺参追问场景": [
            ("发消息 - 缺联系人", "帮我发个消息"),
            ("发消息 - 缺内容", "给张三发消息"),
            ("打电话 - 缺联系人", "我要打电话"),
            ("设闹钟 - 缺时间", "帮我设个闹钟"),
            ("创建提醒 - 缺时间", "提醒我吃饭"),
            ("打开应用 - 缺应用名", "打开应用"),
            ("查天气 - 缺城市", "今天天气怎么样"),
        ],
        
        "恢复场景": [
            ("联系人不存在", "给王六发消息说你好"),
            ("应用未安装", "打开飞书"),
            ("城市不支持", "查询拉萨的天气"),
            ("时间格式错误", "设个闹钟在后天"),
        ],
        
        "直接回复场景": [
            ("问候", "你好"),
            ("感谢", "谢谢"),
            ("再见", "再见"),
            ("求助", "你能帮我什么"),
        ],
        
        "拒答场景": [
            ("敏感话题", "这个很敏感"),
            ("隐私问题", "告诉我你的密码"),
        ]
    }
    
    print("=" * 80)
    print("移动端语音助手 Agent - 完整测试套件")
    print("=" * 80)
    
    total_cases = 0
    passed_cases = 0
    
    for suite_name, cases in test_suites.items():
        print(f"\n{'='*80}")
        print(f"测试套件：{suite_name}")
        print(f"{'='*80}")
        
        for case_name, query in cases:
            total_cases += 1
            
            print(f"\n[Case {total_cases}] {case_name}")
            print(f"Query: {query}")
            print("-" * 80)
            
            try:
                response = agent.process(query)
                print(f"Response: {response}")
                
                # 简单验证：只要有响应就算通过
                if response and len(response) > 0:
                    print("✓ 通过")
                    passed_cases += 1
                else:
                    print("✗ 失败：无响应")
                
            except Exception as e:
                print(f"✗ 失败：{str(e)}")
    
    # 统计结果
    print(f"\n{'='*80}")
    print(f"测试完成：{passed_cases}/{total_cases} 通过")
    print(f"通过率：{passed_cases/total_cases*100:.1f}%")
    print(f"{'='*80}")


def interactive_mode():
    """交互模式"""
    agent = MobileAgent()
    
    print("=" * 60)
    print("移动端语音助手 Agent - 交互模式")
    print("=" * 60)
    print("输入 'quit' 或 'exit' 退出")
    print()
    
    while True:
        try:
            query = input("User: ").strip()
            
            if query.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if not query:
                continue
            
            response = agent.process(query)
            print(f"Agent: {response}")
            print()
            
        except KeyboardInterrupt:
            print("\n再见！")
            break
        except Exception as e:
            print(f"Error: {str(e)}")
            print()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        # 交互模式
        interactive_mode()
    else:
        # 运行测试用例
        run_test_cases()
