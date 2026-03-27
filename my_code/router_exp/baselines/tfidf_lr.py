#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Router Baseline 2: TF-IDF + Logistic Regression

使用TF-IDF特征和Logistic Regression进行路由分类
"""

import os
import time
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import jieba


class TFIDFLRRouter:
    """
    TF-IDF + Logistic Regression Router分类器
    """
    
    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        use_jieba: bool = True
    ):
        """
        初始化TF-IDF + LR Router
        
        Args:
            max_features: TF-IDF最大特征数
            ngram_range: n-gram范围
            use_jieba: 是否使用jieba分词
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_jieba = use_jieba
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range
        )
        
        self.model = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            C=1.0,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        
    def _tokenize(self, text: str) -> str:
        """分词"""
        if self.use_jieba:
            words = jieba.cut(text)
            return ' '.join(words)
        return text
    
    def _preprocess(self, texts: List[str]) -> List[str]:
        """预处理文本"""
        return [self._tokenize(text) for text in texts]
    
    def fit(self, texts: List[str], labels: List[str]) -> 'TFIDFLRRouter':
        """
        训练模型
        
        Args:
            texts: 训练文本
            labels: 训练标签
            
        Returns:
            self
        """
        # 预处理 - 先分词
        processed_texts = self._preprocess(texts)
        
        # 编码标签
        self.label_encoder.fit(labels)
        encoded_labels = self.label_encoder.transform(labels)
        
        # TF-IDF向量化
        X = self.vectorizer.fit_transform(processed_texts)
        
        # 训练模型
        self.model.fit(X, encoded_labels)
        
        self.is_fitted = True
        return self
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        预测单个样本
        
        Args:
            text: 输入文本
            
        Returns:
            (route_type, confidence, all_probs)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        processed_text = self._tokenize(text)
        X = self.vectorizer.transform([processed_text])
        
        # 预测概率
        probs = self.model.predict_proba(X)[0]
        pred_idx = np.argmax(probs)
        confidence = probs[pred_idx]
        
        route = self.label_encoder.inverse_transform([pred_idx])[0]
        
        # 构建所有类别的概率
        all_probs = {
            cls: float(probs[i])
            for i, cls in enumerate(self.label_encoder.classes_)
        }
        
        return route, float(confidence), all_probs
    
    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float, Dict[str, float]]]:
        """批量预测"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        processed_texts = self._preprocess(texts)
        X = self.vectorizer.transform(processed_texts)
        
        probs = self.model.predict_proba(X)
        preds = np.argmax(probs, axis=1)
        confs = probs[np.arange(len(preds)), preds]
        
        results = []
        for i in range(len(texts)):
            route = self.label_encoder.inverse_transform([preds[i]])[0]
            all_probs = {
                cls: float(probs[i, j])
                for j, cls in enumerate(self.label_encoder.classes_)
            }
            results.append((route, float(confs[i]), all_probs))
        
        return results
    
    def save(self, path: str):
        """保存模型"""
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model,
            'label_encoder': self.label_encoder,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'use_jieba': self.use_jieba
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load(cls, path: str) -> 'TFIDFLRRouter':
        """加载模型"""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        router = cls(
            max_features=model_data['max_features'],
            ngram_range=model_data['ngram_range'],
            use_jieba=model_data['use_jieba']
        )
        router.vectorizer = model_data['vectorizer']
        router.model = model_data['model']
        router.label_encoder = model_data['label_encoder']
        router.is_fitted = True
        
        return router


def evaluate_tfidf_lr(
    texts: List[str],
    labels: List[str],
    router: TFIDFLRRouter
) -> Dict:
    """
    评估TF-IDF+LR Router
    
    Args:
        texts: 文本列表
        labels: 真实标签列表
        router: TFIDFLRRouter实例
        
    Returns:
        评估结果字典
    """
    # 预测
    predictions, _, all_probs_list = zip(*router.predict_batch(texts))
    predictions = list(predictions)
    
    # 计算准确率
    accuracy = accuracy_score(labels, predictions)
    
    # 计算Macro-F1
    macro_f1 = f1_score(labels, predictions, average='macro')
    weighted_f1 = f1_score(labels, predictions, average='weighted')
    
    # 详细分类报告
    routes = ['CLARIFY', 'DIRECT', 'RECOVERY', 'REJECT', 'RETRIEVAL', 'TOOL']
    
    per_class_metrics = {}
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    
    for route in routes:
        if route in report:
            per_class_metrics[route] = {
                'precision': float(report[route]['precision']),
                'recall': float(report[route]['recall']),
                'f1': float(report[route]['f1-score']),
                'support': int(report[route]['support'])
            }
    
    # 混淆矩阵
    labels_sorted = sorted(set(labels))
    cm = confusion_matrix(labels, predictions, labels=labels_sorted)
    
    return {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'per_class': per_class_metrics,
        'confusion_matrix': cm.tolist(),
        'routes': labels_sorted
    }


def run_tfidf_lr_experiment():
    """运行TF-IDF+LR实验"""
    print("=" * 60)
    print("Router Baseline 2: TF-IDF + Logistic Regression")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/4] 加载数据...")
    data_dir = '/root/autodl-tmp/my_code/data/router/router_dataset_min'
    
    train_df = pd.read_csv(f'{data_dir}/train.csv')
    dev_df = pd.read_csv(f'{data_dir}/dev.csv')
    test_df = pd.read_csv(f'{data_dir}/test.csv')
    
    print(f"  训练集: {len(train_df)} 条")
    print(f"  验证集: {len(dev_df)} 条")
    print(f"  测试集: {len(test_df)} 条")
    
    # 初始化Router
    print("\n[2/4] 初始化TF-IDF+LR Router...")
    router = TFIDFLRRouter(
        max_features=10000,
        ngram_range=(1, 2),
        use_jieba=True
    )
    
    # 训练模型
    print("\n[3/4] 训练模型...")
    train_start = time.time()
    router.fit(
        train_df['text'].tolist(),
        train_df['route'].tolist()
    )
    train_time = time.time() - train_start
    print(f"  训练完成，耗时: {train_time:.2f}s")
    
    # 在测试集上评估
    print("\n[4/4] 在测试集上评估...")
    eval_start = time.time()
    
    test_results = evaluate_tfidf_lr(
        test_df['text'].tolist(),
        test_df['route'].tolist(),
        router
    )
    
    eval_time = time.time() - eval_start
    
    # 输出结果
    print("\n" + "=" * 60)
    print("实验结果")
    print("=" * 60)
    
    print(f"\n【整体指标】")
    print(f"  Accuracy: {test_results['accuracy']:.4f}")
    print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
    print(f"  Weighted-F1: {test_results['weighted_f1']:.4f}")
    print(f"  训练时间: {train_time:.2f}s")
    print(f"  推理时间: {eval_time:.2f}s ({eval_time/len(test_df)*1000:.2f}ms/sample)")
    
    print(f"\n【各类别指标】")
    print(f"{'Route':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 55)
    for route, metrics in test_results['per_class'].items():
        print(f"{route:<12} {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} "
              f"{metrics['f1']:>10.4f} {metrics['support']:>10}")
    
    # 混淆矩阵
    print(f"\n【混淆矩阵】")
    routes = test_results['routes']
    print(f"{'':>12}", end='')
    for r in routes:
        print(f"{r[:6]:>10}", end='')
    print()
    
    confusion = np.array(test_results['confusion_matrix'])
    for i, r in enumerate(routes):
        print(f"{r:<12}", end='')
        for j in range(len(routes)):
            print(f"{confusion[i, j]:>10}", end='')
        print()
    
    # 保存模型
    model_dir = '/root/autodl-tmp/my_code/router_exp/models'
    os.makedirs(model_dir, exist_ok=True)
    model_path = f'{model_dir}/tfidf_lr_router.pkl'
    router.save(model_path)
    print(f"\n模型已保存到: {model_path}")
    
    # 保存结果
    output_dir = '/root/autodl-tmp/my_code/router_exp/results'
    result = {
        'method': 'TF-IDF + Logistic Regression',
        'accuracy': test_results['accuracy'],
        'macro_f1': test_results['macro_f1'],
        'weighted_f1': test_results['weighted_f1'],
        'per_class': test_results['per_class'],
        'confusion_matrix': test_results['confusion_matrix'],
        'train_time': train_time,
        'inference_time_total': eval_time,
        'inference_time_per_sample': eval_time / len(test_df),
        'model_params': {
            'max_features': router.max_features,
            'ngram_range': router.ngram_range
        }
    }
    
    with open(f'{output_dir}/tfidf_lr_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到: {output_dir}/tfidf_lr_results.json")
    
    return result


if __name__ == '__main__':
    result = run_tfidf_lr_experiment()
