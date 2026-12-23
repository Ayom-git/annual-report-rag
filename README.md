# RAG 年报问答项目
基于 LangChain + Chroma + BM25 + 通义 Rerank 的年报检索增强生成，用于 PDF 年报问答。

## 技术栈
- Python
- LangChain
- Chroma（向量库）
- BM25（关键词召回）
- DashScope Embedding、Rerank、Qwen LLM
- pdfplumber（PDF 解析，表格+正文分离清洗）

## 功能
1. PDF 解析：区分表格、正文，清洗页眉页脚、页码
2. 混合检索：向量召回 + BM25 召回
3. Rerank 重排过滤无关片段
4. 检索评估：Recall、MRR
5. LLM 流式输出

## 运行步骤
1. 安装依赖
```bash
pip install -r requirements.txt
