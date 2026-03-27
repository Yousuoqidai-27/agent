#!/usr/bin/env python3
"""
数据摄入脚本
将文档摄入到 RAG 系统
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.rag.rag import RAGSystem, get_rag_system
from src.rag.vectorstore import reset_vector_store


def main():
    print("=" * 50)
    print("RAG 数据摄入脚本")
    print("=" * 50)
    
    # 重置向量存储
    print("\n初始化 RAG 系统...")
    reset_vector_store()
    
    # 初始化 RAG 系统（使用 Dummy 嵌入模型，无需额外依赖）
    rag = get_rag_system(
        persist_directory="data/chroma_db",
        collection_name="apple_iphone_manual",
        embedding_type="dummy"
    )
    
    # 文档路径 - 直接使用 agent/data/rag
    apple_manual = Path("data/rag/apple.txt")
    
    if not apple_manual.exists():
        # 尝试绝对路径
        apple_manual = project_root / "agent" / "data" / "rag" / "apple.txt"
    
    if not apple_manual.exists():
        print(f"错误: 找不到文档")
        return
    
    print(f"\n开始摄入文档: {apple_manual.name}")
    print("-" * 50)
    
    # 摄入文档
    count = rag.ingest_file(
        str(apple_manual),
        metadata={
            "title": "Apple iPhone 综合使用手册",
            "category": "user_manual",
            "language": "zh-CN"
        }
    )
    
    print("-" * 50)
    print(f"\n摄入完成!")
    print(f"  - 文档数: 1")
    print(f"  - 块数: {count}")
    
    # 显示统计信息
    stats = rag.get_stats()
    print(f"\n当前系统状态:")
    print(f"  - 集合名称: {stats['collection_name']}")
    print(f"  - 总文档块: {stats['document_count']}")
    print(f"  - 持久化目录: {stats['persist_directory']}")
    print(f"  - 嵌入模型: {stats['embedding_model']}")
    
    print("\n" + "=" * 50)
    print("可以使用以下命令测试检索:")
    print("  python -m src.rag.cli retrieve \"如何截图\"")
    print("  python -m src.rag.cli retrieve \"Siri 怎么唤醒\"")
    print("  python -m src.rag.cli retrieve \"电池耗电快怎么办\"")
    print("=" * 50)


if __name__ == "__main__":
    main()
