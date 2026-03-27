"""
RAG 命令行工具
用于数据摄入和测试
"""

import argparse
import sys
import os
from pathlib import Path

# 设置工作目录
script_dir = Path(__file__).parent.parent.parent  # agent/src/rag -> agent/src -> agent
os.chdir(script_dir)
sys.path.insert(0, str(script_dir))

from src.rag.rag import RAGSystem, get_rag_system, reset_rag_system
from src.rag.vectorstore import get_vector_store
from src.rag.embedding import get_embedding_model


def cmd_ingest(args):
    """摄入文件"""
    rag = get_rag_system(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        embedding_type=args.embedding
    )
    
    if args.file:
        # 摄入单个文件
        count = rag.ingest_file(args.file)
        print(f"成功摄入文件，共 {count} 个文档块")
    elif args.directory:
        # 摄入目录
        results = rag.ingest_directory(
            args.directory,
            file_pattern=args.pattern,
            recursive=not args.no_recursive
        )
        total = sum(results.values())
        print(f"成功摄入 {len(results)} 个文件，共 {total} 个文档块")


def cmd_retrieve(args):
    """检索文档"""
    rag = get_rag_system(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        embedding_type=args.embedding
    )
    
    results = rag.retrieve(args.query, top_k=args.top_k)
    
    if not results:
        print("未找到相关文档")
        return
    
    print(f"找到 {len(results)} 条相关文档:\n")
    for i, result in enumerate(results, 1):
        print(f"--- 结果 {i} (相似度: {result['score']:.4f}) ---")
        print(f"来源: {result['metadata'].get('source', 'unknown')}")
        print(f"内容: {result['content'][:200]}...")
        print()


def cmd_context(args):
    """获取上下文"""
    rag = get_rag_system(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        embedding_type=args.embedding
    )
    
    context = rag.get_context(args.query, max_length=args.max_length)
    
    if not context:
        print("未找到相关上下文")
        return
    
    print("检索到的上下文:\n")
    print(context)


def cmd_stats(args):
    """查看统计信息"""
    rag = get_rag_system(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        embedding_type=args.embedding
    )
    
    stats = rag.get_stats()
    
    print("RAG 系统统计:")
    print(f"  集合名称: {stats['collection_name']}")
    print(f"  文档数量: {stats['document_count']}")
    print(f"  持久化目录: {stats['persist_directory']}")
    print(f"  嵌入模型: {stats['embedding_model']}")
    print(f"  块大小: {stats['chunk_size']}")
    print(f"  块重叠: {stats['chunk_overlap']}")


def cmd_clear(args):
    """清空数据库"""
    rag = get_rag_system(
        persist_directory=args.persist_dir,
        collection_name=args.collection,
        embedding_type=args.embedding
    )
    
    rag.clear()
    print("数据库已清空")


def main():
    parser = argparse.ArgumentParser(description="RAG 命令行工具")
    parser.add_argument(
        "--persist-dir",
        default="data/chroma_db",
        help="向量数据库持久化目录"
    )
    parser.add_argument(
        "--collection",
        default="apple_iphone_manual",
        help="集合名称"
    )
    parser.add_argument(
        "--embedding",
        default="dummy",
        choices=["dummy", "huggingface", "openai", "zhipuai"],
        help="嵌入模型类型"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="子命令")
    
    # ingest 命令
    ingest_parser = subparsers.add_parser("ingest", help="摄入文件")
    ingest_parser.add_argument("--file", help="单个文件路径")
    ingest_parser.add_argument("--directory", help="目录路径")
    ingest_parser.add_argument("--pattern", default="*.txt", help="文件匹配模式")
    ingest_parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    ingest_parser.set_defaults(func=cmd_ingest)
    
    # retrieve 命令
    retrieve_parser = subparsers.add_parser("retrieve", help="检索文档")
    retrieve_parser.add_argument("query", help="查询文本")
    retrieve_parser.add_argument("--top-k", type=int, default=5, help="返回结果数")
    retrieve_parser.set_defaults(func=cmd_retrieve)
    
    # context 命令
    context_parser = subparsers.add_parser("context", help="获取检索上下文")
    context_parser.add_argument("query", help="查询文本")
    context_parser.add_argument("--max-length", type=int, default=2000, help="最大上下文长度")
    context_parser.set_defaults(func=cmd_context)
    
    # stats 命令
    stats_parser = subparsers.add_parser("stats", help="查看统计信息")
    stats_parser.set_defaults(func=cmd_stats)
    
    # clear 命令
    clear_parser = subparsers.add_parser("clear", help="清空数据库")
    clear_parser.set_defaults(func=cmd_clear)
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == "__main__":
    main()
