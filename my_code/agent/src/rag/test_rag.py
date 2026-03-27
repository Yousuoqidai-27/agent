#!/usr/bin/env python3
"""
RAG 系统测试脚本
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
script_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(script_dir))

# 设置工作目录
os.chdir(script_dir / "agent")

from src.rag.rag import get_rag_system, reset_rag_system
from src.rag.vectorstore import reset_vector_store


def test_retrieval():
    """测试检索功能"""
    print("\n" + "=" * 50)
    print("测试检索功能")
    print("=" * 50)
    
    # 初始化系统
    reset_rag_system()
    rag = get_rag_system(
        persist_directory="data/chroma_db",
        collection_name="apple_iphone_manual",
        embedding_type="dummy"
    )
    
    # 测试查询
    test_queries = [
        "如何截图",
        "Siri 怎么唤醒",
        "电池耗电快怎么办",
        "如何设置闹钟",
        "Face ID 怎么设置",
        "怎么发 iMessage",
        "勿扰模式怎么开启",
        "如何连接 AirPods"
    ]
    
    for query in test_queries:
        print(f"\n>>> 查询: {query}")
        print("-" * 40)
        
        results = rag.retrieve(query, top_k=3)
        
        if not results:
            print("  未找到相关结果")
            continue
        
        for i, result in enumerate(results[:2], 1):
            score = result.get("score", 0)
            content = result.get("content", "")
            print(f"  [{i}] 相似度: {score:.4f}")
            print(f"      {content[:100]}...")
    
    print("\n" + "=" * 50)
    print("检索测试完成!")
    print("=" * 50)


def test_context():
    """测试上下文获取"""
    print("\n" + "=" * 50)
    print("测试上下文获取")
    print("=" * 50)
    
    reset_rag_system()
    rag = get_rag_system(
        persist_directory="data/chroma_db",
        collection_name="apple_iphone_manual",
        embedding_type="dummy"
    )
    
    query = "截图怎么操作"
    print(f"\n>>> 查询: {query}")
    print("-" * 40)
    
    context = rag.get_context(query, max_length=1000)
    print(f"\n检索到的上下文:\n{context}")
    
    print("\n" + "=" * 50)
    print("上下文获取测试完成!")
    print("=" * 50)


def main():
    print("=" * 50)
    print("RAG 系统测试")
    print("=" * 50)
    
    # 设置工作目录为 agent 目录
    import os
    script_dir = Path(__file__).parent.parent.parent
    os.chdir(script_dir)
    
    test_retrieval()
    test_context()
    
    print("\n所有测试完成!")


if __name__ == "__main__":
    main()
