"""
E2E Benchmark

端到端评估脚本
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.graph import get_agent_app
from src.graph.state import AgentState, MemoryData


def load_eval_cases(file_path: str = "data/eval_cases/e2e_cases.jsonl") -> List[Dict[str, Any]]:
    """加载评估用例"""
    cases = []
    path = Path(file_path)
    
    if not path.exists():
        print(f"警告：评估文件不存在：{file_path}")
        return cases
    
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                case = json.loads(line)
                cases.append(case)
    
    return cases


def evaluate_case(case: Dict[str, Any], app) -> Dict[str, Any]:
    """评估单个用例"""
    query = case['query']
    expected_skill = case.get('expected_skill')
    expected_success = case.get('expected_success', True)
    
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
        memory=MemoryData(),
        retrieval_docs=None,
        retrieval_query=None,
        execution_result=None,
        success=False,
        error_message=None,
        trace=[]
    )
    
    # 运行
    result = app.invoke(initial_state)
    
    # 评估
    success = result.get('success', False)
    actual_skill = result.get('skill_name')
    
    # 判断是否正确
    skill_correct = (expected_skill is None or actual_skill == expected_skill)
    success_correct = (success == expected_success)
    
    return {
        'query': query,
        'expected_skill': expected_skill,
        'actual_skill': actual_skill,
        'skill_correct': skill_correct,
        'expected_success': expected_success,
        'actual_success': success,
        'success_correct': success_correct,
        'clarify_turns': len(result.get('clarify_history', []))
    }


def run_benchmark():
    """运行 benchmark"""
    print("="*60)
    print("E2E Benchmark")
    print("="*60)
    
    # 加载用例
    cases = load_eval_cases()
    if not cases:
        print("没有评估用例")
        return
    
    print(f"评估用例数：{len(cases)}")
    
    # 创建 app
    app = get_agent_app()
    
    # 评估所有用例
    results = []
    for case in tqdm(cases, desc="评估中"):
        result = evaluate_case(case, app)
        results.append(result)
    
    # 计算指标
    total = len(results)
    skill_accuracy = sum(1 for r in results if r['skill_correct']) / total
    success_accuracy = sum(1 for r in results if r['success_correct']) / total
    avg_clarify_turns = sum(r['clarify_turns'] for r in results) / total
    
    # 打印结果
    print("\n" + "="*60)
    print("评估结果:")
    print("="*60)
    print(f"用例总数：{total}")
    print(f"Skill 准确率：{skill_accuracy:.2%}")
    print(f"成功率：{success_accuracy:.2%}")
    print(f"平均澄清轮数：{avg_clarify_turns:.2f}")
    print("="*60)
    
    # 保存结果
    output_path = Path("data/eval_cases/e2e_results.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'total': total,
            'skill_accuracy': skill_accuracy,
            'success_accuracy': success_accuracy,
            'avg_clarify_turns': avg_clarify_turns,
            'results': results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到：{output_path}")
    
    return results


if __name__ == "__main__":
    run_benchmark()
