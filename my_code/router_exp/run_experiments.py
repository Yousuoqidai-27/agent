#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Router Baseline 实验主脚本

运行所有Baseline方法的对比实验
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines.keyword_rule import KeywordRuleRouter, evaluate_keyword_rule
from baselines.tfidf_lr import TFIDFLRRouter, evaluate_tfidf_lr
from baselines.bert_tiny import BERTTinyRouter, evaluate_bert_tiny
from baselines.bert_base import BERTBaseRouter, evaluate_bert_base


def load_data():
    """加载数据"""
    data_dir = '/root/autodl-tmp/my_code/data/router/router_dataset_min'
    
    train_df = pd.read_csv(f'{data_dir}/train.csv')
    dev_df = pd.read_csv(f'{data_dir}/dev.csv')
    test_df = pd.read_csv(f'{data_dir}/test.csv')
    
    print(f"训练集: {len(train_df)} 条")
    print(f"验证集: {len(dev_df)} 条")
    print(f"测试集: {len(test_df)} 条")
    
    return train_df, dev_df, test_df


def run_all_experiments():
    """运行所有实验"""
    print("=" * 70)
    print("Router Baseline 对比实验")
    print("=" * 70)
    
    # 加载数据
    print("\n" + "-" * 70)
    print("步骤 1: 加载数据")
    print("-" * 70)
    train_df, dev_df, test_df = load_data()
    
    results = {}
    
    # ============================================================
    # Baseline 1: 关键词规则
    # ============================================================
    print("\n" + "-" * 70)
    print("步骤 2: 运行关键词规则方法")
    print("-" * 70)
    
    try:
        start_time = time.time()
        router = KeywordRuleRouter(use_priority=True)
        
        test_results = evaluate_keyword_rule(
            test_df['text'].tolist(),
            test_df['route'].tolist(),
            router
        )
        
        elapsed = time.time() - start_time
        
        results['Keyword Rule'] = {
            'accuracy': test_results['accuracy'],
            'macro_f1': test_results['macro_f1'],
            'per_class': test_results['per_class'],
            'confusion_matrix': test_results['confusion_matrix'],
            'inference_time': elapsed,
            'inference_time_per_sample': elapsed / len(test_df),
            'params': 0
        }
        
        print(f"\n关键词规则结果:")
        print(f"  Accuracy: {test_results['accuracy']:.4f}")
        print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"  推理时间: {elapsed:.2f}s ({elapsed/len(test_df)*1000:.2f}ms/sample)")
        
    except Exception as e:
        print(f"关键词规则实验失败: {e}")
        results['Keyword Rule'] = {'error': str(e)}
    
    # ============================================================
    # Baseline 2: TF-IDF + Logistic Regression
    # ============================================================
    print("\n" + "-" * 70)
    print("步骤 3: 运行 TF-IDF + Logistic Regression 方法")
    print("-" * 70)
    
    try:
        train_start = time.time()
        router = TFIDFLRRouter(
            max_features=10000,
            ngram_range=(1, 2),
            use_jieba=True
        )
        
        router.fit(
            train_df['text'].tolist(),
            train_df['route'].tolist()
        )
        
        train_time = time.time() - train_start
        
        eval_start = time.time()
        test_results = evaluate_tfidf_lr(
            test_df['text'].tolist(),
            test_df['route'].tolist(),
            router
        )
        eval_time = time.time() - eval_start
        
        results['TF-IDF + LR'] = {
            'accuracy': test_results['accuracy'],
            'macro_f1': test_results['macro_f1'],
            'weighted_f1': test_results.get('weighted_f1', 0),
            'per_class': test_results['per_class'],
            'confusion_matrix': test_results['confusion_matrix'],
            'train_time': train_time,
            'inference_time': eval_time,
            'inference_time_per_sample': eval_time / len(test_df),
            'params': 10000  # 约10K参数
        }
        
        # 保存模型
        model_dir = '/root/autodl-tmp/my_code/router_exp/models'
        os.makedirs(model_dir, exist_ok=True)
        router.save(f'{model_dir}/tfidf_lr_router.pkl')
        
        print(f"\nTF-IDF + LR 结果:")
        print(f"  Accuracy: {test_results['accuracy']:.4f}")
        print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"  训练时间: {train_time:.2f}s")
        print(f"  推理时间: {eval_time:.2f}s ({eval_time/len(test_df)*1000:.2f}ms/sample)")
        
    except Exception as e:
        print(f"TF-IDF + LR 实验失败: {e}")
        import traceback
        traceback.print_exc()
        results['TF-IDF + LR'] = {'error': str(e)}
    
    # ============================================================
    # Baseline 3: BERT-Tiny
    # ============================================================
    print("\n" + "-" * 70)
    print("步骤 4: 运行 BERT-Tiny 方法")
    print("-" * 70)
    
    try:
        train_start = time.time()
        router = BERTTinyRouter(
            model_path='/root/autodl-tmp/my_code/models/bert-tiny-chinese',
            max_length=128,
            batch_size=32,
            learning_rate=2e-5,
            epochs=5
        )
        
        router.fit(
            train_df['text'].tolist(),
            train_df['route'].tolist(),
            dev_df['text'].tolist(),
            dev_df['route'].tolist()
        )
        
        train_time = time.time() - train_start
        
        eval_start = time.time()
        test_results = evaluate_bert_tiny(
            test_df['text'].tolist(),
            test_df['route'].tolist(),
            router
        )
        eval_time = time.time() - eval_start
        
        results['BERT-Tiny'] = {
            'accuracy': test_results['accuracy'],
            'macro_f1': test_results['macro_f1'],
            'weighted_f1': test_results.get('weighted_f1', 0),
            'per_class': test_results['per_class'],
            'confusion_matrix': test_results['confusion_matrix'],
            'train_time': train_time,
            'inference_time': eval_time,
            'inference_time_per_sample': eval_time / len(test_df),
            'params': 4400000  # 4.4M参数
        }
        
        # 保存模型
        model_dir = '/root/autodl-tmp/my_code/router_exp/models'
        router.save(f'{model_dir}/bert_tiny_router')
        
        print(f"\nBERT-Tiny 结果:")
        print(f"  Accuracy: {test_results['accuracy']:.4f}")
        print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"  训练时间: {train_time:.2f}s")
        print(f"  推理时间: {eval_time:.2f}s ({eval_time/len(test_df)*1000:.2f}ms/sample)")
        
    except Exception as e:
        print(f"BERT-Tiny 实验失败: {e}")
        import traceback
        traceback.print_exc()
        results['BERT-Tiny'] = {'error': str(e)}
    
    # ============================================================
    # Baseline 4: BERT-Base-Chinese
    # ============================================================
    print("\n" + "-" * 70)
    print("步骤 5: 运行 BERT-Base-Chinese 方法")
    print("-" * 70)
    
    try:
        train_start = time.time()
        router = BERTBaseRouter(
            model_path='/root/autodl-tmp/my_code/models/bert-base-chinese',
            max_length=128,
            batch_size=16,
            learning_rate=2e-5,
            epochs=5,
            gradient_accumulation_steps=2
        )
        
        router.fit(
            train_df['text'].tolist(),
            train_df['route'].tolist(),
            dev_df['text'].tolist(),
            dev_df['route'].tolist()
        )
        
        train_time = time.time() - train_start
        
        eval_start = time.time()
        test_results = evaluate_bert_base(
            test_df['text'].tolist(),
            test_df['route'].tolist(),
            router
        )
        eval_time = time.time() - eval_start
        
        results['BERT-Base-Chinese'] = {
            'accuracy': test_results['accuracy'],
            'macro_f1': test_results['macro_f1'],
            'weighted_f1': test_results.get('weighted_f1', 0),
            'per_class': test_results['per_class'],
            'confusion_matrix': test_results['confusion_matrix'],
            'train_time': train_time,
            'inference_time': eval_time,
            'inference_time_per_sample': eval_time / len(test_df),
            'params': 102000000  # 102M参数
        }
        
        # 保存模型
        model_dir = '/root/autodl-tmp/my_code/router_exp/models'
        router.save(f'{model_dir}/bert_base_router')
        
        print(f"\nBERT-Base-Chinese 结果:")
        print(f"  Accuracy: {test_results['accuracy']:.4f}")
        print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"  训练时间: {train_time:.2f}s")
        print(f"  推理时间: {eval_time:.2f}s ({eval_time/len(test_df)*1000:.2f}ms/sample)")
        
    except Exception as e:
        print(f"BERT-Base-Chinese 实验失败: {e}")
        import traceback
        traceback.print_exc()
        results['BERT-Base-Chinese'] = {'error': str(e)}
    
    # ============================================================
    # 保存所有结果
    # ============================================================
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    
    output_dir = '/root/autodl-tmp/my_code/router_exp/results'
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存完整结果
    with open(f'{output_dir}/all_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 打印汇总表
    print("\n【整体性能对比】")
    print("-" * 70)
    print(f"{'Method':<25} {'Accuracy':>12} {'Macro-F1':>12} {'Params':>12} {'Time/sample':>15}")
    print("-" * 70)
    
    for method, res in results.items():
        if 'error' not in res:
            params_str = f"{res['params']/1e6:.1f}M" if res['params'] > 1000 else str(res['params'])
            print(f"{method:<25} {res['accuracy']:>12.4f} {res['macro_f1']:>12.4f} "
                  f"{params_str:>12} {res['inference_time_per_sample']*1000:>12.2f}ms")
        else:
            print(f"{method:<25} {'ERROR':>12} {'ERROR':>12} {'-':>12} {'-':>15}")
    
    print("-" * 70)
    
    # 生成对比报告
    generate_comparison_report(results, test_df)
    
    return results


def generate_comparison_report(results: dict, test_df: pd.DataFrame):
    """生成对比分析报告"""
    
    report = []
    report.append("# Router Baseline 实验对比报告")
    report.append("")
    report.append("## 1. 实验概述")
    report.append("")
    report.append("### 1.1 任务描述")
    report.append("Router模块将用户查询分为6类：DIRECT, RETRIEVAL, TOOL, CLARIFY, RECOVERY, REJECT")
    report.append("")
    report.append("### 1.2 数据集")
    report.append(f"- 训练集: 8,000 条")
    report.append(f"- 验证集: 1,000 条")
    report.append(f"- 测试集: 1,000 条")
    report.append("")
    
    report.append("## 2. Baseline 方法")
    report.append("")
    report.append("| 方法 | 类型 | 参数量 | 特点 |")
    report.append("|------|------|--------|------|")
    report.append("| Keyword Rule | 规则系统 | 0 | 无需训练、可解释性强 |")
    report.append("| TF-IDF + LR | 传统ML | ~10K | 训练快、需GPU |")
    report.append("| BERT-Tiny | 预训练微调 | 4.4M | 轻量、速度快 |")
    report.append("| BERT-Base | 预训练微调 | 102M | 精度最高 |")
    report.append("")
    
    report.append("## 3. 整体性能对比")
    report.append("")
    report.append("| 方法 | Accuracy | Macro-F1 | 推理时间/sample |")
    report.append("|------|----------|----------|----------------|")
    
    for method, res in sorted(results.items(), key=lambda x: -x[1].get('accuracy', 0)):
        if 'error' not in res:
            time_str = f"{res['inference_time_per_sample']*1000:.1f}ms"
            report.append(f"| {method} | {res['accuracy']:.4f} | {res['macro_f1']:.4f} | {time_str} |")
        else:
            report.append(f"| {method} | ERROR | ERROR | - |")
    
    report.append("")
    
    # 各类别性能对比
    report.append("## 4. 各类别性能对比")
    report.append("")
    report.append("### 4.1 Precision")
    report.append("")
    report.append("| 类别 | " + " | ".join(results.keys()) + " |")
    report.append("|------|" + "|------|" * len(results))
    
    routes = ['DIRECT', 'RETRIEVAL', 'TOOL', 'CLARIFY', 'RECOVERY', 'REJECT']
    for route in routes:
        row = [route]
        for method, res in results.items():
            if 'error' not in res and route in res.get('per_class', {}):
                row.append(f"{res['per_class'][route]['precision']:.4f}")
            else:
                row.append("-")
        report.append("| " + " | ".join(row) + " |")
    
    report.append("")
    report.append("### 4.2 Recall")
    report.append("")
    report.append("| 类别 | " + " | ".join(results.keys()) + " |")
    report.append("|------|" + "|------|" * len(results))
    
    for route in routes:
        row = [route]
        for method, res in results.items():
            if 'error' not in res and route in res.get('per_class', {}):
                row.append(f"{res['per_class'][route]['recall']:.4f}")
            else:
                row.append("-")
        report.append("| " + " | ".join(row) + " |")
    
    report.append("")
    report.append("### 4.3 F1-Score")
    report.append("")
    report.append("| 类别 | " + " | ".join(results.keys()) + " |")
    report.append("|------|" + "|------|" * len(results))
    
    for route in routes:
        row = [route]
        for method, res in results.items():
            if 'error' not in res and route in res.get('per_class', {}):
                row.append(f"{res['per_class'][route]['f1']:.4f}")
            else:
                row.append("-")
        report.append("| " + " | ".join(row) + " |")
    
    report.append("")
    report.append("## 5. 分析与结论")
    report.append("")
    
    # 自动生成分析
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    if valid_results:
        best_acc_method = max(valid_results.items(), key=lambda x: x[1]['accuracy'])[0]
        best_f1_method = max(valid_results.items(), key=lambda x: x[1]['macro_f1'])[0]
        
        report.append(f"### 5.1 主要发现")
        report.append("")
        report.append(f"1. **最佳Accuracy**: {best_acc_method} ({valid_results[best_acc_method]['accuracy']:.4f})")
        report.append(f"2. **最佳Macro-F1**: {best_f1_method} ({valid_results[best_f1_method]['macro_f1']:.4f})")
        report.append("")
        
        # 安全相关分析
        if 'REJECT' in routes:
            report.append("### 5.2 安全性能分析 (REJECT类)")
            report.append("")
            for method, res in valid_results.items():
                if 'REJECT' in res.get('per_class', {}):
                    reject_recall = res['per_class']['REJECT']['recall']
                    reject_f1 = res['per_class']['REJECT']['f1']
                    report.append(f"- {method}: Recall={reject_recall:.4f}, F1={reject_f1:.4f}")
            report.append("")
        
        # 速度效率分析
        report.append("### 5.3 效率分析")
        report.append("")
        for method, res in valid_results.items():
            report.append(f"- {method}: {res['inference_time_per_sample']*1000:.1f}ms/sample")
        report.append("")
        
        # 推荐
        report.append("### 5.4 部署建议")
        report.append("")
        report.append("| 场景 | 推荐方法 | 理由 |")
        report.append("|------|----------|------|")
        report.append("| 边缘设备 | TF-IDF + LR | 无需GPU、速度快 |")
        report.append("| 资源受限服务器 | BERT-Tiny | 精度较高、参数量小 |")
        report.append("| 高精度场景 | BERT-Base | 最佳精度 |")
        report.append("| 快速原型 | Keyword Rule | 即开即用 |")
        report.append("")
    
    # 保存报告
    output_dir = '/root/autodl-tmp/my_code/router_exp/results'
    with open(f'{output_dir}/comparison_report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\n对比报告已保存到: {output_dir}/comparison_report.md")


if __name__ == '__main__':
    results = run_all_experiments()
