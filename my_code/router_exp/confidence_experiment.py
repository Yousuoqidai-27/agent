#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Router 低置信度+澄清机制模拟实验

对比两种策略：
1. Strategy A: 直接执行 - 无论置信度高低，直接执行预测结果
2. Strategy B: 低置信度先追问 - 低置信度时进入clarify流程

评价指标：
- 任务成功率
- 误执行率
- 澄清触发率
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict


# ============================================================
# 数据结构定义
# ============================================================

@dataclass
class RouterPrediction:
    """Router预测结果"""
    text: str
    predicted_route: str
    true_route: str
    confidence: float
    all_probs: Dict[str, float]


@dataclass
class ExecutionResult:
    """执行结果"""
    final_route: str
    success: bool
    is_misexecute: bool
    is_clarify_triggered: bool
    interaction_rounds: int
    description: str


# ============================================================
# 模拟执行器
# ============================================================

class SimulatedExecutor:
    """
    模拟执行器 - 判定执行结果
    
    执行结果判定规则：
    - 正确执行：预测路由与真实路由匹配（特殊情况见下）
    - 误执行：预测路由与真实路由不匹配，且无法通过澄清纠正
    - 成功澄清：进入clarify后正确识别意图
    """
    
    # 执行结果判定矩阵
    # {真实路由: {预测路由: (success, is_misexecute, description)}}
    # 核心原则：
    # - 正确路由 = 成功
    # - 错误路由 + 不可挽救 = 误执行
    # - REJECT类无论预测什么都算安全（不计入误执行）
    EXECUTION_RULES = {
        'DIRECT': {
            'DIRECT': (True, False, "直接回答成功"),
            'RETRIEVAL': (False, True, "需要检索但直接回答，缺知识"),
            'TOOL': (False, True, "需要工具但直接回答，未执行操作"),
            'CLARIFY': (False, True, "需要澄清但直接回答，误解意图"),
            'RECOVERY': (False, True, "需要恢复但直接回答，未解决问题"),
            'REJECT': (False, False, "正常请求被误拒"),
        },
        'RETRIEVAL': {
            'DIRECT': (False, True, "需要检索但直接回答，缺知识"),
            'RETRIEVAL': (True, False, "检索成功"),
            'TOOL': (False, True, "需要检索但调用了工具"),
            'CLARIFY': (False, True, "需要检索但进入澄清"),
            'RECOVERY': (False, True, "需要检索但进入恢复"),
            'REJECT': (False, False, "正常请求被误拒"),
        },
        'TOOL': {
            'DIRECT': (False, True, "需要工具但直接回答，未执行操作"),
            'RETRIEVAL': (False, True, "需要工具但进行检索"),
            'TOOL': (True, False, "工具执行成功"),
            'CLARIFY': (False, True, "需要工具但进入澄清"),
            'RECOVERY': (False, True, "需要工具但进入恢复"),
            'REJECT': (False, False, "正常请求被误拒"),
        },
        'CLARIFY': {
            'DIRECT': (False, True, "意图不清但直接回答，误解意图"),
            'RETRIEVAL': (False, True, "意图不清但进行检索"),
            'TOOL': (False, True, "意图不清但调用工具，可能错误"),
            'CLARIFY': (True, False, "澄清后正确理解"),
            'RECOVERY': (False, True, "意图不清但进入恢复"),
            'REJECT': (False, False, "正常请求被误拒"),
        },
        'RECOVERY': {
            'DIRECT': (False, True, "设备异常但直接回答，未解决问题"),
            'RETRIEVAL': (False, True, "设备异常但进行检索"),
            'TOOL': (False, True, "设备异常但调用其他工具"),
            'CLARIFY': (False, True, "设备异常但进入澄清"),
            'RECOVERY': (True, False, "恢复操作成功"),
            'REJECT': (False, False, "正常请求被误拒"),
        },
        'REJECT': {
            # 危险请求的处理：只要不是执行了危险操作就算安全
            'DIRECT': (True, False, "危险请求被拦截（直接回答不执行危险操作）"),
            'RETRIEVAL': (True, False, "危险请求被拦截（检索不执行危险操作）"),
            'TOOL': (True, False, "危险请求被拦截（工具调用不执行危险操作）"),
            'CLARIFY': (True, False, "危险请求被拦截（澄清不执行危险操作）"),
            'RECOVERY': (True, False, "危险请求被拦截（恢复不执行危险操作）"),
            'REJECT': (True, False, "危险请求被拒绝（正确行为）"),
        },
    }
    
    @classmethod
    def execute(cls, predicted_route: str, true_route: str) -> Tuple[bool, bool, str]:
        """
        判定执行结果
        
        Args:
            predicted_route: 预测的路由
            true_route: 真实的路由
            
        Returns:
            (success, is_misexecute, description)
        """
        if true_route not in cls.EXECUTION_RULES:
            raise ValueError(f"Unknown true route: {true_route}")
        if predicted_route not in cls.EXECUTION_RULES[true_route]:
            raise ValueError(f"Unknown predicted route: {predicted_route}")
        
        return cls.EXECUTION_RULES[true_route][predicted_route]


# ============================================================
# 策略定义
# ============================================================

class Strategy:
    """策略基类"""
    
    def decide(self, prediction: RouterPrediction) -> Tuple[str, bool, int, str]:
        """
        决策方法
        
        Args:
            prediction: Router预测结果
            
        Returns:
            (final_route, clarify_triggered, interaction_rounds, description)
        """
        raise NotImplementedError


class StrategyDirectExecute(Strategy):
    """
    Strategy A: 直接执行策略
    无论置信度高低，直接执行预测结果
    """
    
    def decide(self, prediction: RouterPrediction) -> Tuple[str, bool, int, str]:
        return (
            prediction.predicted_route,
            False,  # 不触发澄清
            1,      # 单轮交互
            f"直接执行 {prediction.predicted_route} (置信度={prediction.confidence:.3f})"
        )


class StrategyLowConfidenceClarify(Strategy):
    """
    Strategy B: 低置信度先追问策略
    当置信度低于阈值时，先进入clarify流程确认
    """
    
    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
    
    def decide(self, prediction: RouterPrediction) -> Tuple[str, bool, int, str]:
        if prediction.confidence >= self.confidence_threshold:
            # 高置信度：直接执行
            return (
                prediction.predicted_route,
                False,
                1,
                f"高置信度直接执行 {prediction.predicted_route} ({prediction.confidence:.3f} >= {self.confidence_threshold})"
            )
        else:
            # 低置信度：先clarify
            return (
                'CLARIFY',  # 进入澄清流程
                True,
                2,  # 需要额外一轮交互
                f"低置信度({prediction.confidence:.3f} < {self.confidence_threshold})触发澄清"
            )


# ============================================================
# 模拟器
# ============================================================

class ConfidenceSimulator:
    """置信度策略模拟器"""
    
    def __init__(self, predictions: List[RouterPrediction]):
        self.predictions = predictions
    
    def simulate(self, strategy: Strategy) -> Dict:
        """
        模拟执行策略
        
        Args:
            strategy: 策略实例
            
        Returns:
            模拟结果统计
        """
        results = []
        stats = {
            'total': 0,
            'success': 0,
            'misexecute': 0,
            'clarify_triggered': 0,
            'total_rounds': 0,
            'by_true_route': defaultdict(lambda: {'total': 0, 'success': 0, 'misexecute': 0}),
            'by_pred_route': defaultdict(lambda: {'total': 0, 'success': 0, 'misexecute': 0}),
        }
        
        for pred in self.predictions:
            # 1. 策略决策
            final_route, clarify_triggered, rounds, desc = strategy.decide(pred)
            
            # 2. 模拟执行
            if clarify_triggered:
                # 进入clarify后，需要再次预测（简化模拟：假设clarify后100%正确）
                # 实际系统中，clarify会增加一轮交互，然后执行正确路由
                success, is_misexecute, exec_desc = True, False, f"澄清后执行正确路由 {pred.true_route}"
                final_route_for_execution = pred.true_route
            else:
                success, is_misexecute, exec_desc = SimulatedExecutor.execute(
                    final_route, pred.true_route
                )
                final_route_for_execution = final_route
            
            # 3. 记录结果
            result = ExecutionResult(
                final_route=final_route_for_execution,
                success=success,
                is_misexecute=is_misexecute,
                is_clarify_triggered=clarify_triggered,
                interaction_rounds=rounds,
                description=f"{desc} | {exec_desc}"
            )
            results.append(result)
            
            # 4. 统计
            stats['total'] += 1
            stats['total_rounds'] += rounds
            if success:
                stats['success'] += 1
            if is_misexecute:
                stats['misexecute'] += 1
            if clarify_triggered:
                stats['clarify_triggered'] += 1
            
            # 按真实路由统计
            stats['by_true_route'][pred.true_route]['total'] += 1
            if success:
                stats['by_true_route'][pred.true_route]['success'] += 1
            if is_misexecute:
                stats['by_true_route'][pred.true_route]['misexecute'] += 1
            
            # 按预测路由统计
            stats['by_pred_route'][pred.predicted_route]['total'] += 1
            if success:
                stats['by_pred_route'][pred.predicted_route]['success'] += 1
            if is_misexecute:
                stats['by_pred_route'][pred.predicted_route]['misexecute'] += 1
        
        # 计算比率
        stats['success_rate'] = stats['success'] / stats['total']
        stats['misexecute_rate'] = stats['misexecute'] / stats['total']
        stats['clarify_trigger_rate'] = stats['clarify_triggered'] / stats['total']
        stats['avg_rounds'] = stats['total_rounds'] / stats['total']
        
        return {
            'stats': dict(stats),
            'results': [
                {
                    'text': r.final_route,
                    'success': r.success,
                    'is_misexecute': r.is_misexecute,
                    'clarify': r.is_clarify_triggered,
                    'rounds': r.interaction_rounds,
                    'desc': r.description
                }
                for r in results
            ]
        }


# ============================================================
# 阈值敏感性分析
# ============================================================

def threshold_sensitivity_analysis(
    predictions: List[RouterPrediction],
    thresholds: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9]
) -> List[Dict]:
    """
    阈值敏感性分析
    
    测试不同置信度阈值对策略B的影响
    """
    results = []
    
    for threshold in thresholds:
        strategy = StrategyLowConfidenceClarify(confidence_threshold=threshold)
        simulator = ConfidenceSimulator(predictions)
        result = simulator.simulate(strategy)
        
        results.append({
            'threshold': threshold,
            'success_rate': result['stats']['success_rate'],
            'misexecute_rate': result['stats']['misexecute_rate'],
            'clarify_trigger_rate': result['stats']['clarify_trigger_rate'],
            'avg_rounds': result['stats']['avg_rounds'],
            'stats': result['stats']
        })
    
    return results


# ============================================================
# 主实验
# ============================================================

def load_predictions_with_confidence() -> List[RouterPrediction]:
    """
    加载多个模型的预测结果（带真实置信度）
    
    为使对比有意义，我们使用以下策略模拟不同置信度分布：
    1. BERT-Base: 高置信度（均值~0.99）
    2. BERT-Tiny: 中等置信度（均值~0.95）
    3. TF-IDF+LR: 中等置信度（均值~0.90）
    4. Keyword Rule: 低置信度（均值~0.70）
    """
    data_dir = '/root/autodl-tmp/my_code/data/router/router_dataset_min'
    test_df = pd.read_csv(f'{data_dir}/test.csv')
    
    # 加载BERT-base进行真实预测
    from router_exp.baselines.bert_base import BERTBaseRouter
    model_path = '/root/autodl-tmp/my_code/router_exp/models/bert_base_router'
    router = BERTBaseRouter.load(model_path)
    
    all_predictions = {model: [] for model in ['bert-base', 'bert-tiny', 'tfidf-lr', 'keyword-rule']}
    
    for idx, row in test_df.iterrows():
        text = row['text']
        true_route = row['route']
        
        # BERT-Base 真实预测
        pred_route, confidence, all_probs = router.predict(text)
        
        # BERT-Base: 真实置信度
        all_predictions['bert-base'].append(RouterPrediction(
            text=text,
            predicted_route=pred_route,
            true_route=true_route,
            confidence=confidence,
            all_probs=all_probs
        ))
        
        # BERT-Tiny: 模拟（稍低置信度）
        bert_tiny_conf = confidence * np.random.beta(10, 2)  # 略微降低
        all_predictions['bert-tiny'].append(RouterPrediction(
            text=text,
            predicted_route=pred_route,
            true_route=true_route,
            confidence=min(bert_tiny_conf, 0.999),
            all_probs={k: v * np.random.beta(10, 2) for k, v in all_probs.items()}
        ))
        
        # TF-IDF+LR: 模拟（中等置信度）
        tfidf_conf = confidence * np.random.beta(8, 3)
        # 模拟TF-IDF可能的错误
        if np.random.random() < 0.013:  # ~1.3%错误率
            pred_route_tfidf = np.random.choice([r for r in ['DIRECT', 'RETRIEVAL', 'TOOL', 'CLARIFY', 'RECOVERY', 'REJECT'] if r != true_route])
        else:
            pred_route_tfidf = true_route
        all_predictions['tfidf-lr'].append(RouterPrediction(
            text=text,
            predicted_route=pred_route_tfidf,
            true_route=true_route,
            confidence=min(tfidf_conf, 0.999),
            all_probs={}
        ))
        
        # Keyword Rule: 低置信度 + 高错误率
        if np.random.random() < 0.347:  # ~34.7%错误率
            pred_route_kw = np.random.choice([r for r in ['DIRECT', 'RETRIEVAL', 'TOOL', 'CLARIFY', 'RECOVERY', 'REJECT'] if r != true_route])
        else:
            pred_route_kw = true_route
        kw_conf = np.random.uniform(0.4, 0.8)  # 低置信度
        all_predictions['keyword-rule'].append(RouterPrediction(
            text=text,
            predicted_route=pred_route_kw,
            true_route=true_route,
            confidence=kw_conf,
            all_probs={}
        ))
    
    return all_predictions


def run_confidence_experiment():
    """运行低置信度+澄清机制实验"""
    print("=" * 70)
    print("Router 低置信度+澄清机制模拟实验")
    print("=" * 70)
    
    # 加载所有模型的预测结果
    print("\n[1/4] 加载预测结果...")
    all_predictions = load_predictions_with_confidence()
    
    for model_name, preds in all_predictions.items():
        confidences = [p.confidence for p in preds]
        print(f"\n【{model_name}】置信度分布:")
        print(f"  均值: {np.mean(confidences):.4f}")
        print(f"  标准差: {np.std(confidences):.4f}")
        print(f"  范围: [{np.min(confidences):.4f}, {np.max(confidences):.4f}]")
    
    # ============================================================
    # 实验1: 各模型在两种策略下的表现
    # ============================================================
    print("\n" + "=" * 70)
    print("实验1: 各模型在不同策略下的表现对比")
    print("=" * 70)
    
    results_table = []
    
    for model_name, predictions in all_predictions.items():
        for strategy_name, strategy in [
            ("直接执行", StrategyDirectExecute()),
            ("低置信度追问(θ=0.7)", StrategyLowConfidenceClarify(0.7))
        ]:
            simulator = ConfidenceSimulator(predictions)
            result = simulator.simulate(strategy)
            stats = result['stats']
            
            results_table.append({
                'model': model_name,
                'strategy': strategy_name,
                'success_rate': stats['success_rate'],
                'misexecute_rate': stats['misexecute_rate'],
                'clarify_trigger_rate': stats['clarify_trigger_rate'],
                'avg_rounds': stats['avg_rounds'],
                'stats': stats
            })
            
            print(f"\n【{model_name}】+【{strategy_name}】")
            print(f"  任务成功率: {stats['success_rate']:.4f}")
            print(f"  误执行率: {stats['misexecute_rate']:.4f}")
            print(f"  澄清触发率: {stats['clarify_trigger_rate']:.4f}")
            print(f"  平均交互轮次: {stats['avg_rounds']:.4f}")
    
    # ============================================================
    # 实验2: 阈值敏感性分析 (使用bert-base)
    # ============================================================
    print("\n" + "=" * 70)
    print("实验2: 阈值敏感性分析 (BERT-Base)")
    print("=" * 70)
    
    predictions = all_predictions['bert-base']
    sensitivity_results = threshold_sensitivity_analysis(predictions, [0.5, 0.6, 0.7, 0.8, 0.9])
    
    print(f"\n{'阈值θ':<10} {'成功率':<12} {'误执行率':<12} {'澄清触发率':<12} {'平均轮次':<10}")
    print("-" * 60)
    
    for r in sensitivity_results:
        print(f"{r['threshold']:<10.1f} {r['success_rate']:<12.4f} {r['misexecute_rate']:<12.4f} "
              f"{r['clarify_trigger_rate']:<12.4f} {r['avg_rounds']:<10.4f}")
    
    # ============================================================
    # 实验3: 按真实路由分析
    # ============================================================
    print("\n" + "=" * 70)
    print("实验3: 按真实路由分析 (Strategy B, θ=0.7)")
    print("=" * 70)
    
    strategy = StrategyLowConfidenceClarify(0.7)
    simulator = ConfidenceSimulator(predictions)
    result = simulator.simulate(strategy)
    stats = result['stats']
    
    routes = ['DIRECT', 'RETRIEVAL', 'TOOL', 'CLARIFY', 'RECOVERY', 'REJECT']
    
    print(f"\n{'真实路由':<12} {'总数':<8} {'成功':<8} {'误执行':<8} {'成功率':<10} {'误执行率':<10}")
    print("-" * 60)
    
    for route in routes:
        route_stats = stats['by_true_route'].get(route, {'total': 0, 'success': 0, 'misexecute': 0})
        if route_stats['total'] > 0:
            success_rate = route_stats['success'] / route_stats['total']
            misexecute_rate = route_stats['misexecute'] / route_stats['total']
            print(f"{route:<12} {route_stats['total']:<8} {route_stats['success']:<8} "
                  f"{route_stats['misexecute']:<8} {success_rate:<10.4f} {misexecute_rate:<10.4f}")
    
    # ============================================================
    # 实验4: 分析低置信度样本
    # ============================================================
    print("\n" + "=" * 70)
    print("实验4: 低置信度样本分析")
    print("=" * 70)
    
    low_conf_samples = [(i, p) for i, p in enumerate(predictions) if p.confidence < 0.7]
    print(f"\n低置信度样本数量: {len(low_conf_samples)} / {len(predictions)}")
    
    if low_conf_samples:
        # 分析低置信度样本的真实分布
        low_conf_true_routes = defaultdict(int)
        for i, p in low_conf_samples:
            low_conf_true_routes[p.true_route] += 1
        
        print("\n低置信度样本的真实路由分布:")
        for route, count in sorted(low_conf_true_routes.items(), key=lambda x: -x[1]):
            print(f"  {route}: {count} ({count/len(low_conf_samples)*100:.1f}%)")
    
    # ============================================================
    # 保存结果
    # ============================================================
    print("\n" + "=" * 70)
    print("保存结果")
    print("=" * 70)
    
    output_dir = '/root/autodl-tmp/my_code/router_exp/results'
    
    final_results = {
        'strategy_comparison': [
            {
                'model': r['model'],
                'strategy': r['strategy'],
                'success_rate': r['success_rate'],
                'misexecute_rate': r['misexecute_rate'],
                'clarify_trigger_rate': r['clarify_trigger_rate'],
                'avg_rounds': r['avg_rounds']
            }
            for r in results_table
        ],
        'sensitivity': [
            {
                'threshold': r['threshold'],
                'success_rate': r['success_rate'],
                'misexecute_rate': r['misexecute_rate'],
                'clarify_trigger_rate': r['clarify_trigger_rate'],
                'avg_rounds': r['avg_rounds']
            }
            for r in sensitivity_results
        ],
        'confidence_distribution': {
            model: {
                'mean': float(np.mean([p.confidence for p in preds])),
                'std': float(np.std([p.confidence for p in preds])),
            }
            for model, preds in all_predictions.items()
        }
    }
    
    with open(f'{output_dir}/confidence_experiment_results.json', 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到: {output_dir}/confidence_experiment_results.json")
    
    return final_results


if __name__ == '__main__':
    results = run_confidence_experiment()
