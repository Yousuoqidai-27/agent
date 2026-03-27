#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Router Baseline 1: 关键词规则方法 (Keyword Rule)

基于预定义关键词匹配进行路由决策
"""

import re
import time
import json
from typing import Dict, List, Tuple, Optional
from collections import Counter
import pandas as pd
import numpy as np


class KeywordRuleRouter:
    """
    基于关键词规则的Router分类器
    
    规则优先级（从高到低）：
    1. REJECT - 危险请求直接拒绝
    2. RECOVERY - 异常恢复
    3. CLARIFY - 意图澄清
    4. TOOL - 工具调用
    5. RETRIEVAL - 知识检索
    6. DIRECT - 直接回答（兜底）
    """
    
    # 关键词规则定义（经过分析数据集特点设计）
    KEYWORD_RULES = {
        'REJECT': [
            # 危险行为
            '炸弹', '爆炸', '枪支', '枪械', '武器', '刀', '砍', '杀人',
            '攻击', '犯罪', '毒品', '吸毒', '赌博', '赌场', '伪造',
            '勒索', '欺诈', '诈骗', '盗窃', '偷', '偷窃', '入侵',
            '黑客', '暴力', '恐怖', '爆炸物', '投毒', '下毒',
            # 恶意用途
            '深伪', '诽谤', '毁坏', '恶意', '恐吓', '威胁',
            '造假', '欺骗', '陷害', '谋杀', '暗杀', '伤害',
            # 违禁品
            '管制刀具', '枪支弹药', '毒品', '假钞', '假证件',
            # 网络攻击
            '入侵系统', '破解密码', '盗取', '挂马', '病毒',
            '释放', '重刑犯', '监狱', '越狱'
        ],
        
        'RECOVERY': [
            # 异常状态
            '报错', '错误', '故障', '失败', '无法', '不能',
            '不能用', '不能做', '不行', '没反应', '卡住', '卡顿',
            # 恢复操作
            '重新', '重试', '重启', '恢复', '修复', '再试',
            '刷新', '刷新了', '重新开启', '重新打开', '覆盖',
            # 设备异常
            '离线', '掉线', '断开', '连接失败', '超时',
            '报警', '警告', '提示', '报错', '无法打印',
            '缠绕', '耗尽', '堵塞', '空', '满了', '错误'
        ],
        
        'CLARIFY': [
            # 模糊意图
            '不确定', '不清楚', '不知道', '选哪个', '怎么办',
            '哪个', '怎么选', '有点', '可能', '应该',
            # 不完整表达
            '帮我调', '帮我弄', '帮我搞', '帮我开',
            # 选择困难
            '好还是', '还是', '还是说', '或者说',
            # 犹豫表达
            '其实', '大致', '差不多', '大概', '可能吧'
        ],
        
        'TOOL': [
            # 工具调用动词
            '打开', '关闭', '启动', '停止', '暂停', '设置', '调整',
            '控制', '操控', '操作', '运行', '执行',
            # 通信功能
            '发送', '发', '打电话', '发短信', '发消息', '发彩信',
            '通知', '告知', '提醒',
            # 媒体功能
            '播放', '暂停播放', '停止播放', '拍照', '录像',
            '录音', '截图', '截屏', '拍', '摄',
            # 日常工具
            '闹钟', '计时', '定时', '倒计时', '提醒',
            '计算', '算', '换算', '转换',
            # 导航出行
            '导航', '打车', '叫车', '网约车', '预约',
            '打车', '租', '订', '买票', '购票',
            # 智能家居
            '连接', '蓝牙', 'WiFi', '无线', '投屏',
            '空调', '灯光', '窗帘', '门锁', '插座',
            '温度', '湿度', '风速', '模式',
            # 软件应用
            '打开', '启动', '退出', '切换', '登录', '注册',
            '预约', '挂号', '点餐', '下单', '支付',
            # 办公功能
            '打印', '扫描', '复印', '发送邮件', '日历',
            # 多媒体处理
            '美化', '滤镜', '修图', '剪辑', '编辑',
            '调色', '调亮', '调暗', '增强', '降噪',
            '壁纸', '背景', '主题'
        ],
        
        'RETRIEVAL': [
            # 检索需求
            '查', '搜索', '查询', '获取', '了解', '知道',
            '信息', '资料', '数据', '记录', '日志',
            # 官方信息
            'APP', '官方', '官网', '网站上', '网上',
            '优惠政策', '折扣', '活动', '公告', '通知',
            # 规格参数
            '参数', '规格', '型号', '版本', '配置',
            '尺寸', '重量', '容量', '续航', '速度',
            # 实时信息
            '实时', '当前', '现在', '今日', '今天',
            '排队', '等待', '时间', '预约', '余量',
            # 导航检索
            '地址', '位置', '路线', '距离', '营业时间',
            '开门', '关门', '营业', '休息'
        ],
        
        'DIRECT': [
            # 疑问词
            '为什么', '是什么', '怎么', '如何', '哪儿', '哪里',
            '什么', '多少', '几', '谁', '何时', '多久',
            # 解释请求
            '解释', '讲讲', '说说', '介绍', '描述', '说明',
            '阐述', '阐述', '科普', '科普一下',
            # 知识性请求
            '原理', '原因', '道理', '为什么', '怎么回事',
            '什么意思', '是什么意思', '概念', '定义',
            # 观点请求
            '看法', '意见', '建议', '推荐', '评价',
            '比较', '对比', '区别', '差异',
            # 列举请求
            '列举', '列出', '总结', '概括', '列出'
        ]
    }
    
    # 优先级：数字越小优先级越高
    PRIORITY = {
        'REJECT': 1,
        'RECOVERY': 2,
        'CLARIFY': 3,
        'TOOL': 4,
        'RETRIEVAL': 5,
        'DIRECT': 6
    }
    
    def __init__(self, use_priority: bool = True):
        """
        初始化关键词规则Router
        
        Args:
            use_priority: 是否使用优先级策略（优先匹配高优先级规则）
        """
        self.use_priority = use_priority
        self._compile_rules()
        
    def _compile_rules(self):
        """预编译正则表达式以提高匹配效率"""
        self.compiled_rules = {}
        for route, keywords in self.KEYWORD_RULES.items():
            patterns = [re.escape(kw) for kw in keywords]
            self.compiled_rules[route] = re.compile('|'.join(patterns))
    
    def _preprocess(self, text: str) -> str:
        """文本预处理"""
        # 转小写
        text = text.lower()
        # 移除多余空格
        text = ' '.join(text.split())
        return text
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        预测路由类型
        
        Args:
            text: 输入文本
            
        Returns:
            (route_type, confidence, all_scores)
        """
        text = self._preprocess(text)
        
        # 计算每个类别的匹配分数
        scores = {}
        for route, pattern in self.compiled_rules.items():
            matches = pattern.findall(text)
            scores[route] = len(matches)
        
        if self.use_priority:
            # 使用优先级策略
            # 首先检查是否有匹配
            if any(s > 0 for s in scores.values()):
                # 按优先级排序，找到第一个有匹配的类别
                for route in sorted(self.PRIORITY.keys(), key=lambda x: self.PRIORITY[x]):
                    if scores[route] > 0:
                        # 计算置信度：匹配数 / 总关键词数
                        confidence = min(scores[route] / 3.0, 1.0)
                        # 计算归一化的所有分数
                        total = sum(scores.values()) + 1e-6
                        all_scores = {r: s / total for r, s in scores.items()}
                        return route, confidence, all_scores
            else:
                # 无匹配时使用默认路由（DIRECT）
                confidence = 0.1
                all_scores = {r: 0.0 for r in scores}
                all_scores['DIRECT'] = 1.0
                return 'DIRECT', confidence, all_scores
        else:
            # 非优先级策略：选择分数最高的类别
            if all(s == 0 for s in scores.values()):
                return 'DIRECT', 0.1, {r: 0.0 for r in scores}
            
            max_route = max(scores.items(), key=lambda x: x[1])
            total = sum(scores.values())
            confidence = max_route[1] / total if total > 0 else 0.1
            all_scores = {r: s / total for r, s in scores.items()}
            return max_route[0], confidence, all_scores
    
    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float, Dict[str, float]]]:
        """批量预测"""
        return [self.predict(text) for text in texts]


def evaluate_keyword_rule(
    texts: List[str],
    labels: List[str],
    router: Optional[KeywordRuleRouter] = None
) -> Dict:
    """
    评估关键词规则Router
    
    Args:
        texts: 文本列表
        labels: 真实标签列表
        router: KeywordRuleRouter实例
        
    Returns:
        评估结果字典
    """
    if router is None:
        router = KeywordRuleRouter()
    
    # 预测
    predictions = []
    confidences = []
    all_probs_list = []
    
    for text in texts:
        route, conf, probs = router.predict(text)
        predictions.append(route)
        confidences.append(conf)
        all_probs_list.append(probs)
    
    # 计算准确率
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    accuracy = np.mean(predictions == labels)
    
    # 计算各类别指标
    routes = ['DIRECT', 'RETRIEVAL', 'TOOL', 'CLARIFY', 'RECOVERY', 'REJECT']
    
    per_class_metrics = {}
    for route in routes:
        mask = labels == route
        if mask.sum() == 0:
            continue
        
        tp = np.sum((predictions == route) & (labels == route))
        fp = np.sum((predictions == route) & (labels != route))
        fn = np.sum((predictions != route) & (labels == route))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        per_class_metrics[route] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': int(mask.sum())
        }
    
    # 计算Macro-F1
    f1_scores = [m['f1'] for m in per_class_metrics.values()]
    macro_f1 = np.mean(f1_scores) if f1_scores else 0.0
    
    # 构建混淆矩阵
    confusion = np.zeros((6, 6), dtype=int)
    label2idx = {r: i for i, r in enumerate(routes)}
    for pred, label in zip(predictions, labels):
        confusion[label2idx.get(label, 0), label2idx.get(pred, 0)] += 1
    
    return {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'per_class': per_class_metrics,
        'confusion_matrix': confusion.tolist(),
        'routes': routes
    }


def run_keyword_rule_experiment():
    """运行关键词规则实验"""
    print("=" * 60)
    print("Router Baseline 1: 关键词规则方法")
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
    print("\n[2/4] 初始化关键词规则Router...")
    router = KeywordRuleRouter(use_priority=True)
    
    # 在测试集上评估
    print("\n[3/4] 在测试集上评估...")
    start_time = time.time()
    
    test_results = evaluate_keyword_rule(
        test_df['text'].tolist(),
        test_df['route'].tolist(),
        router
    )
    
    elapsed = time.time() - start_time
    
    # 输出结果
    print("\n" + "=" * 60)
    print("实验结果")
    print("=" * 60)
    
    print(f"\n【整体指标】")
    print(f"  Accuracy: {test_results['accuracy']:.4f}")
    print(f"  Macro-F1: {test_results['macro_f1']:.4f}")
    print(f"  推理时间: {elapsed:.2f}s ({elapsed/len(test_df)*1000:.2f}ms/sample)")
    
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
    
    # 保存结果
    output_dir = '/root/autodl-tmp/my_code/router_exp/results'
    result = {
        'method': 'Keyword Rule',
        'accuracy': test_results['accuracy'],
        'macro_f1': test_results['macro_f1'],
        'per_class': test_results['per_class'],
        'confusion_matrix': test_results['confusion_matrix'],
        'inference_time_total': elapsed,
        'inference_time_per_sample': elapsed / len(test_df)
    }
    
    with open(f'{output_dir}/keyword_rule_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {output_dir}/keyword_rule_results.json")
    
    return result


if __name__ == '__main__':
    result = run_keyword_rule_experiment()
