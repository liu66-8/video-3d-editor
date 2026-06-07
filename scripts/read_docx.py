#!/usr/bin/env python3
"""
读取Word文档内容的脚本
"""
import os
import sys
from pathlib import Path

def read_docx_content(file_path: str) -> str:
    """读取docx文件内容"""
    try:
        from docx import Document
    except ImportError:
        print("错误: 未安装python-docx库，请先安装: pip install python-docx")
        sys.exit(1)
    
    doc = Document(file_path)
    content = []
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            content.append(text)
    
    # 处理表格
    for table in doc.tables:
        table_content = []
        for row in table.rows:
            row_text = "\t".join(cell.text.strip() for cell in row.cells)
            table_content.append(row_text)
        if table_content:
            content.append("\n表格内容:")
            content.extend(table_content)
            content.append("")
    
    return "\n".join(content)

def save_to_markdown(content: str, output_path: str):
    """保存内容到markdown文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"内容已保存到: {output_path}")

if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    docx_path = r"d:\重庆理工大学\项目练习\计算机视觉\docs\3计算机视觉课程论文要求2026.docx"
    
    if not os.path.exists(docx_path):
        print(f"错误: 文件不存在 - {docx_path}")
        sys.exit(1)
    
    print(f"正在读取文件: {docx_path}")
    print("=" * 60)
    
    try:
        content = read_docx_content(docx_path)
        
        # 保存到markdown文件
        output_path = r"d:\重庆理工大学\项目练习\计算机视觉\docs\3计算机视觉课程论文要求2026.md"
        save_to_markdown(content, output_path)
        
        print("\n文档内容预览（前2000字符）:")
        print("-" * 60)
        print(content[:2000] + "..." if len(content) > 2000 else content)
        print("\n" + "-" * 60)
        
    except Exception as e:
        print(f"读取失败: {str(e)}")
        import traceback
        traceback.print_exc()