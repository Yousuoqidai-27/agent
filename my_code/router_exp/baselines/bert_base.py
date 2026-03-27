#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Router Baseline 4: BERT-Base-Chinese 分类器

基于中文BERT-Base预训练模型进行6分类路由
"""

import os
import sys
import time
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# 设置HF镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 路径配置
MODEL_DIR = '/root/autodl-tmp/my_code/models/bert-base-chinese'
DATA_DIR = '/root/autodl-tmp/my_code/data/router/router_dataset_min'
OUTPUT_DIR = '/root/autodl-tmp/my_code/router_exp'


class RouterDataset(Dataset):
    """Router数据集"""
    
    ROUTE2ID = {
        "CLARIFY": 0,
        "DIRECT": 1,
        "RECOVERY": 2,
        "REJECT": 3,
        "RETRIEVAL": 4,
        "TOOL": 5,
    }
    ID2ROUTE = {v: k for k, v in ROUTE2ID.items()}
    
    def __init__(self, texts: List[str], labels: List[str], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = [self.ROUTE2ID.get(l, 0) for l in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


class BERTBaseRouter:
    """
    BERT-Base-Chinese Router 分类器
    """
    
    ROUTE2ID = {
        "CLARIFY": 0,
        "DIRECT": 1,
        "RECOVERY": 2,
        "REJECT": 3,
        "RETRIEVAL": 4,
        "TOOL": 5,
    }
    ID2ROUTE = {v: k for k, v in ROUTE2ID.items()}
    NUM_LABELS = 6
    
    def __init__(
        self,
        model_path: str = MODEL_DIR,
        max_length: int = 128,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        epochs: int = 5,
        gradient_accumulation_steps: int = 2,
        device: Optional[str] = None
    ):
        self.model_path = model_path
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # 加载tokenizer - 使用AutoTokenizer直接加载本地文件
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True
        )
        
        # 模型（初始化时未加载）
        self.model = None
        self.is_trained = False
    
    def _build_model(self):
        """构建模型"""
        from transformers import BertConfig, BertForSequenceClassification
        
        # 创建配置
        config = BertConfig(
            hidden_size=768,
            num_attention_heads=12,
            num_hidden_layers=12,
            intermediate_size=3072,
            vocab_size=21128,
            num_labels=self.NUM_LABELS
        )
        
        # 使用配置初始化模型
        self.model = BertForSequenceClassification(config)
        self.model.to(self.device)
    
    def _create_dataloaders(self, train_dataset: Dataset, dev_dataset: Dataset) -> Tuple[DataLoader, DataLoader]:
        """创建数据加载器"""
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        return train_loader, dev_loader
    
    def fit(self, train_texts: List[str], train_labels: List[str],
            dev_texts: List[str], dev_labels: List[str]) -> 'BERTBaseRouter':
        """
        训练模型
        
        Args:
            train_texts: 训练文本
            train_labels: 训练标签
            dev_texts: 验证文本
            dev_labels: 验证标签
            
        Returns:
            self
        """
        print(f"\n设备: {self.device}")
        print(f"模型参数量: ~102M (BERT-Base-Chinese)")
        self._build_model()
        
        # 创建数据集
        train_dataset = RouterDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        dev_dataset = RouterDataset(dev_texts, dev_labels, self.tokenizer, self.max_length)
        
        train_loader, dev_loader = self._create_dataloaders(train_dataset, dev_dataset)
        
        # 优化器和学习率调度器
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * self.epochs // self.gradient_accumulation_steps
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # 训练循环
        best_dev_acc = 0.0
        best_state_dict = None
        global_step = 0
        
        for epoch in range(self.epochs):
            # 训练
            self.model.train()
            total_loss = 0.0
            optimizer.zero_grad()
            
            for step, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss / self.gradient_accumulation_steps
                total_loss += loss.item() * self.gradient_accumulation_steps
                
                loss.backward()
                
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
            
            avg_train_loss = total_loss / len(train_loader)
            
            # 验证
            dev_acc, dev_f1 = self._evaluate(dev_loader)
            
            print(f"Epoch {epoch+1}/{self.epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Dev Acc: {dev_acc:.4f} | "
                  f"Dev F1: {dev_f1:.4f}")
            
            # 保存最佳模型
            if dev_acc > best_dev_acc:
                best_dev_acc = dev_acc
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
        
        # 加载最佳模型
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
        
        self.is_trained = True
        return self
    
    def _evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """评估模型"""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                preds = torch.argmax(outputs.logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        
        return acc, f1
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        预测单个样本
        
        Args:
            text: 输入文本
            
        Returns:
            (route_type, confidence, all_probs)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")
        
        self.model.eval()
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
        
        route = self.ID2ROUTE[pred_idx]
        confidence = probs[pred_idx].item()
        
        all_probs = {self.ID2ROUTE[i]: probs[i].item() for i in range(self.NUM_LABELS)}
        
        return route, confidence, all_probs
    
    def predict_batch(self, texts: List[str], batch_size: Optional[int] = None) -> List[Tuple[str, float, Dict[str, float]]]:
        """批量预测"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")
        
        self.model.eval()
        
        if batch_size is None:
            batch_size = self.batch_size
        
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            encodings = self.tokenizer(
                batch_texts,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)
                pred_indices = torch.argmax(probs, dim=1)
            
            for j in range(len(batch_texts)):
                route = self.ID2ROUTE[pred_indices[j].item()]
                confidence = probs[j, pred_indices[j]].item()
                all_probs = {self.ID2ROUTE[k]: probs[j, k].item() for k in range(self.NUM_LABELS)}
                results.append((route, confidence, all_probs))
        
        return results
    
    def save(self, path: str):
        """保存模型"""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    @classmethod
    def load(cls, model_path: str, device: Optional[str] = None) -> 'BERTBaseRouter':
        """加载模型"""
        router = cls(model_path=model_path, device=device)
        router.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        router.model.to(router.device)
        router.is_trained = True
        return router


def evaluate_bert_base(
    texts: List[str],
    labels: List[str],
    router: BERTBaseRouter
) -> Dict:
    """评估BERT-Base Router"""
    # 预测
    predictions, _, _ = zip(*router.predict_batch(texts))
    predictions = list(predictions)
    
    # 计算指标
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average='macro')
    weighted_f1 = f1_score(labels, predictions, average='weighted')
    
    # 详细分类报告
    routes = ['CLARIFY', 'DIRECT', 'RECOVERY', 'REJECT', 'RETRIEVAL', 'TOOL']
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    
    per_class_metrics = {}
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


def run_bert_base_experiment():
    """运行BERT-Base实验"""
    print("=" * 60)
    print("Router Baseline 4: BERT-Base-Chinese 分类器")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/4] 加载数据...")
    train_df = pd.read_csv(f'{DATA_DIR}/train.csv')
    dev_df = pd.read_csv(f'{DATA_DIR}/dev.csv')
    test_df = pd.read_csv(f'{DATA_DIR}/test.csv')
    
    print(f"  训练集: {len(train_df)} 条")
    print(f"  验证集: {len(dev_df)} 条")
    print(f"  测试集: {len(test_df)} 条")
    
    # 初始化Router
    print("\n[2/4] 初始化BERT-Base-Chinese Router...")
    router = BERTBaseRouter(
        model_path=MODEL_DIR,
        max_length=128,
        batch_size=16,
        learning_rate=2e-5,
        epochs=5,
        gradient_accumulation_steps=2
    )
    
    # 训练模型
    print("\n[3/4] 训练模型...")
    train_start = time.time()
    
    router.fit(
        train_df['text'].tolist(),
        train_df['route'].tolist(),
        dev_df['text'].tolist(),
        dev_df['route'].tolist()
    )
    
    train_time = time.time() - train_start
    print(f"\n训练完成，耗时: {train_time:.2f}s")
    
    # 在测试集上评估
    print("\n[4/4] 在测试集上评估...")
    eval_start = time.time()
    
    test_results = evaluate_bert_base(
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
    model_dir = f'{OUTPUT_DIR}/models'
    os.makedirs(model_dir, exist_ok=True)
    model_path = f'{model_dir}/bert_base_router'
    router.save(model_path)
    print(f"\n模型已保存到: {model_path}")
    
    # 保存结果
    result = {
        'method': 'BERT-Base-Chinese',
        'accuracy': test_results['accuracy'],
        'macro_f1': test_results['macro_f1'],
        'weighted_f1': test_results['weighted_f1'],
        'per_class': test_results['per_class'],
        'confusion_matrix': test_results['confusion_matrix'],
        'train_time': train_time,
        'inference_time_total': eval_time,
        'inference_time_per_sample': eval_time / len(test_df),
        'model_params': {
            'model_path': MODEL_DIR,
            'max_length': router.max_length,
            'batch_size': router.batch_size,
            'learning_rate': router.learning_rate,
            'epochs': router.epochs,
            'gradient_accumulation_steps': router.gradient_accumulation_steps
        }
    }
    
    with open(f'{OUTPUT_DIR}/results/bert_base_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到: {OUTPUT_DIR}/results/bert_base_results.json")
    
    return result


if __name__ == '__main__':
    result = run_bert_base_experiment()
