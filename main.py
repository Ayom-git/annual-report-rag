import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from dashscope import TextReRank
import pdfplumber
import pickle

load_dotenv()
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL")

llm_model = ChatOpenAI(
    model="qwen-plus",
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL
)

# ========== 配置开关 ==========
REBUILD_DB = False  # 改完PDF置为True；日常问答改成False
DOCS_PICKLE_PATH = "./split_docs.pkl"
PDF_PATH = "data/天娱数科_2025_年报正文.pdf"
CHROMA_PATH = "./chroma_db"
RERANK_MODEL = "qwen3-rerank"
TOP_K_VECTOR = 20
TOP_K_BM25 = 20
RERANK_TOP_N = 10
SCORE_THRESHOLD = 0.3


def save_split_docs(docs, path):
    with open(path, "wb") as f:
        pickle.dump(docs, f)


def load_split_docs(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ========== 表格转自然语言 ==========
def table_to_natural_text(table: list) -> str:
    if not table:
        return ""
    rows = []
    for row in table:
        clean_row = []
        for cell in row:
            if cell is None:
                clean_row.append("")
            else:
                value = re.sub(r"\s+", " ", str(cell)).strip()
                if value.lower() in {"none", "nan"}:
                    value = ""
                clean_row.append(value)
        rows.append(clean_row)
    if not rows:
        return ""
    max_cols = max(len(row) for row in rows)
    rows = [row + [""] * (max_cols - len(row)) for row in rows]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""

    def is_data_row(row):
        first_cell = row[0].strip()
        if not first_cell:
            return False
        if first_cell in {"项目", "指标", "科目", "名称", "项目名称", "财务指标"}:
            return False
        numeric_count = sum(1 for cell in row[1:] if re.search(r"\d", cell))
        return numeric_count >= 1

    data_start = None
    for idx, row in enumerate(rows):
        if is_data_row(row):
            data_start = idx
            break
    if data_start is None:
        return "\n".join(" | ".join(row) for row in rows)

    header_rows = rows[:data_start]
    data_rows = rows[data_start:]
    headers = []
    for col_idx in range(max_cols):
        parts = []
        for header_row in header_rows:
            value = header_row[col_idx].strip()
            if value and value not in parts:
                parts.append(value)
        headers.append(" ".join(parts).strip())
    if not headers:
        headers = ["指标"] + [f"列{i}" for i in range(2, max_cols + 1)]
    if not headers[0]:
        headers[0] = "指标"

    result_lines = []
    for row in data_rows:
        metric = row[0].strip()
        if not metric:
            continue
        values = []
        for col_idx in range(1, max_cols):
            value = row[col_idx].strip()
            header = headers[col_idx]
            if value:
                if header:
                    values.append(f"{header}为{value}")
                else:
                    values.append(f"第{col_idx + 1}列为{value}")
        if values:
            result_lines.append(f"{metric}：" + "；".join(values))
        else:
            result_lines.append(metric)
    return "\n".join(result_lines)


# ========== 页面文本清洗 ==========
def clean_page_text(raw_text: str, page_num=None) -> str:
    if not raw_text:
        return ""
    cleaned_lines = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower() in {"none", "nan"}:
            continue
        line = re.sub(r"\b(?:None|nan)\b", "", line, flags=re.IGNORECASE)
        if page_num != 1:
            if re.fullmatch(r"天娱数字科技集团股份有限公司\s*2025\s*年年度报告全文?", line):
                continue
            if line == "天娱数字科技集团股份有限公司":
                continue
            if line in {"2025年年度报告全文", "2025 年年度报告全文", "年度报告全文"}:
                continue
        if re.fullmatch(r"第\s*\d+\s*页", line):
            continue
        if re.fullmatch(r"Page\s*\d+", line, re.IGNORECASE):
            continue
        if re.fullmatch(r"\d+", line):
            continue
        line = re.sub(r"\.{5,}", " ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


# ========== 新增：重排封装函数 ==========
def rerank_func(docs, query):
    if not docs:
        return []
    text_list = [doc.page_content for doc in docs]
    resp = TextReRank.call(
        model=RERANK_MODEL,
        query=query,
        documents=text_list,
        top_n=RERANK_TOP_N
    )
    if resp.status_code == 200 and resp.output:
        reranked = []
        for item in resp.output.results:
            idx = item.index
            score = item.relevance_score
            if score >= SCORE_THRESHOLD:
                reranked.append(docs[idx])
        if len(reranked) == 0:
            reranked = docs[:1]
        return reranked
    else:
        return docs[:5]


# ========== 新增：检索评估函数 ==========
def evaluate_retrieval(test_cases, vector_db, bm25_retriever):
    hit_count = 0
    sum_reciprocal_rank = 0.0
    total = len(test_cases)

    for case in test_cases:
        q = case["question"]
        target_page = case["expect_page"]
        print(f"\n===== 测试问题：{q} | 预期页码：{target_page} =====")

        # 向量召回
        docs_with_score = vector_db.similarity_search_with_score(q, k=TOP_K_VECTOR)
        valid_docs = [doc for doc, score in docs_with_score]
        # BM25召回
        bm25_docs = bm25_retriever.invoke(q)
        # 合并去重
        seen = set()
        hybrid_docs = []
        for d in valid_docs + bm25_docs:
            txt = d.page_content.strip()
            if txt not in seen:
                seen.add(txt)
                hybrid_docs.append(d)
        candidate_docs = hybrid_docs[:RERANK_TOP_N]
        reranked_docs = rerank_func(candidate_docs, q)

        hit = False
        rank = None
        for idx, doc in enumerate(reranked_docs):
            p = doc.metadata.get("page")
            if p == target_page:
                hit = True
                rank = idx + 1
                break

        if hit:
            hit_count += 1
            sum_reciprocal_rank += 1.0 / rank
            print(f"✅ 命中！重排后排名：{rank}")
        else:
            print(f"❌ 未命中，目标 page {target_page} 不在重排结果中")

    recall = hit_count / total if total > 0 else 0
    mrr = sum_reciprocal_rank / total if total > 0 else 0
    print("\n===== 评估汇总 =====")
    print(f"总测试条数：{total}")
    print(f"命中条数：{hit_count}")
    print(f"召回率 Recall@{RERANK_TOP_N}：{recall:.3f}")
    print(f"MRR：{mrr:.3f}")
    return recall, mrr


# ========== 解析 PDF，生成文档列表 ==========
all_docs = []
if REBUILD_DB:
    with pdfplumber.open(PDF_PATH) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            # 提取表格
            tables = page.extract_tables()
            for table_idx, table in enumerate(tables):
                if not table:
                    continue
                table_natural = table_to_natural_text(table)
                cleaned_table = clean_page_text(table_natural, page_num=page_num)
                if cleaned_table.strip():
                    doc_table = Document(
                        page_content=cleaned_table,
                        metadata={"page": page_num, "type": "table", "source": PDF_PATH}
                    )
                    all_docs.append(doc_table)
            # 提取正文
            words = page.extract_words()
            raw_text = ""
            if words:
                line_groups = {}
                for w in words:
                    key = round(w["top"], 1)
                    line_groups.setdefault(key, []).append(w)
                sorted_lines = sorted(line_groups.items(), key=lambda x: x[0])
                line_text_list = []
                for _, line_words in sorted_lines:
                    line_words_sorted = sorted(line_words, key=lambda w: w["x0"])
                    line_text = " ".join(w["text"] for w in line_words_sorted)
                    line_text_list.append(line_text)
                raw_text = "\n".join(line_text_list)
            cleaned_text = clean_page_text(raw_text, page_num=page_num)
            if cleaned_text.strip():
                doc_text = Document(
                    page_content=cleaned_text,
                    metadata={"page": page_num, "type": "text", "source": PDF_PATH}
                )
                all_docs.append(doc_text)

    # 切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    split_docs = text_splitter.split_documents(all_docs)
    save_split_docs(split_docs, DOCS_PICKLE_PATH)
    print(f"✅ 已保存 split_docs，一共 {len(split_docs)} 个 chunk")

    embedding = DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=DASHSCOPE_API_KEY
    )
    db = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding,
        persist_directory=CHROMA_PATH
    )
    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = TOP_K_BM25
    print("\n✅ 向量库 + BM25 构建完成")
else:
    embedding = DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=DASHSCOPE_API_KEY
    )
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding
    )
    split_docs = load_split_docs(DOCS_PICKLE_PATH)
    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = TOP_K_BM25
    print(f"\n✅ 加载已有向量库 + 加载 pkl 文档，一共 {len(split_docs)} 个 chunk")
    test_result = bm25_retriever.invoke("营业收入")
    print(f"✅ BM25 测试召回数量：{len(test_result)}")


# ========== 这里开始跑评估 ==========
test_cases = [
    {
        "question": "2025年营业收入是多少",
        "expect_page": 7
    },
    {
        "question": "2024年营业收入是多少",
        "expect_page": 7
    },
    {
        "question": "2023年营业收入是多少",
        "expect_page": 7
    }
]
evaluate_retrieval(test_cases, db, bm25_retriever)


# ========== 原来的问答链路保留 ==========
query = "天娱数科当期领取薪酬员工总人数"

# 向量召回
docs_with_score = db.similarity_search_with_score(query, k=TOP_K_VECTOR)
valid_docs = [doc for doc, score in docs_with_score]
# BM25 召回
bm25_docs = bm25_retriever.invoke(query)
print("BM25 召回数量：", len(bm25_docs))

# 合并 + 简单去重
seen = set()
hybrid_docs = []
for d in valid_docs + bm25_docs:
    txt = d.page_content.strip()
    if txt not in seen:
        seen.add(txt)
        hybrid_docs.append(d)

candidate_docs = hybrid_docs[:RERANK_TOP_N]
print("\n候选列表 page：")
for i, doc in enumerate(candidate_docs):
    print(f"候选 {i}，page={doc.metadata.get('page')}")

# Rerank
reranked_docs = rerank_func(candidate_docs, query)

print("\n===== 重排之后拿到的片段 =====")
for i, doc in enumerate(reranked_docs):
    print(f"【重排第{i+1}条】page:{doc.metadata.get('page')}")
    print(doc.page_content[:500])
    print("-" * 60)

context_text = "\n".join([d.page_content for d in reranked_docs])

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "你是年报问答助手，严格根据给你的上下文回答，不要编造。如果上下文没有答案，直接说不知道。严禁根据自己的知识扩写"),
    ("human", "上下文：{context}\n用户问题：{question}")
])

prompt = prompt_template.invoke({
    "context": context_text,
    "question": query
})

print("\n===== 最终回答 =====")
stream_resp = llm_model.stream(prompt)
for chunk in stream_resp:
    print(chunk.content, end="", flush=True)
print()
