import json
import os
import pickle
import sqlite3
from pathlib import Path
from typing import Optional, List, Tuple, Iterator
from langchain_core.documents import Document
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_core.stores import BaseStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils import logger
from models import get_embedding_model



class SQLiteDocStore(BaseStore):
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA cache_size=-64000")
        return self._conn

    def _init_db(self):
        conn = self._get_conn()
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS documents (
                       key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS file_mapping (
                       file_path TEXT PRIMARY KEY, doc_ids TEXT NOT NULL)""")
            conn.commit()
        except Exception as e:
            logger.error(f"❌ 错误：数据库初始化失败：{e}")
            raise

    def mget(self, keys: List[str]) -> List[Optional[Document]]:
        if not keys: return []
        conn = self._get_conn()
        placeholders = ','.join('?' * len(keys))
        query = f"SELECT key, value FROM documents WHERE key IN ({placeholders})"
        try:
            cursor = conn.execute(query, keys)
            results = {row[0]: row[1] for row in cursor.fetchall()}
            docs = []
            for k in keys:
                if k in results:
                    try:
                        data = json.loads(results[k])
                        docs.append(Document(page_content=data['page_content'], metadata=data['metadata']))
                    except Exception:
                        docs.append(None)
                else:
                    docs.append(None)
            return docs
        except Exception as e:
            logger.error(f"❌ DB mget error: {e}")
            return [None] * len(keys)

    def mset(self, key_value_pairs: List[Tuple[str, Document]]) -> None:
        if not key_value_pairs: return
        conn = self._get_conn()
        data_to_insert = []
        for k, v in key_value_pairs:
            serializable_doc = {'page_content': v.page_content, 'metadata': v.metadata}
            data_to_insert.append((k, json.dumps(serializable_doc, ensure_ascii=False)))
        try:
            with conn:
                conn.executemany("INSERT OR REPLACE INTO documents (key, value) VALUES (?, ?)", data_to_insert)
        except Exception as e:
            logger.error(f"❌ DB mset error: {e}")

    def mdelete(self, keys: List[str]) -> None:
        if not keys: return
        conn = self._get_conn()
        placeholders = ','.join('?' * len(keys))
        query = f"DELETE FROM documents WHERE key IN ({placeholders})"
        try:
            with conn:
                conn.execute(query, keys)
        except Exception as e:
            logger.error(f"❌ DB mdelete error: {e}")

    def yield_keys(self, prefix: Optional[str] = None) -> Iterator[str]:
        conn = self._get_conn()
        try:
            cursor = conn.execute("SELECT key FROM documents WHERE key LIKE ?",
                                  (prefix + '%',)) if prefix else conn.execute("SELECT key FROM documents")
            for row in cursor: yield row[0]
        except Exception as e:
            logger.error(f"❌ DB yield_keys error: {e}")
            return

    def get_file_doc_ids(self, file_path: str) -> List[str]:
        """获取指定文件路径对应的所有 doc_id"""
        conn = self._get_conn()
        try:
            cursor = conn.execute("SELECT doc_ids FROM file_mapping WHERE file_path = ?", (file_path,))
            result = cursor.fetchone()
            if result:
                return json.loads(result[0])
            return []
        except Exception as e:
            logger.error(f"❌ DB get_file_doc_ids error: {e}")
            return []

    def set_file_doc_ids(self, file_path: str, doc_ids: List[str]) -> None:
        """存储文件路径和对应的 doc_id 列表"""
        conn = self._get_conn()
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO file_mapping (file_path, doc_ids) VALUES (?, ?)",
                    (file_path, json.dumps(doc_ids, ensure_ascii=False))
                )
        except Exception as e:
            logger.error(f"❌ DB set_file_doc_ids error: {e}")

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None
class VectorStore:
    def __init__(self, top_k=3):
        CURRENT_DIR = Path(__file__).parent
        # 构建 data 文件夹的绝对路径 (假设 data 文件夹在 legal 项目根目录下)
        DATA_DIR = CURRENT_DIR.parent / "data"
        # 1. 基础配置
        self.collection_name = "patent_law_parent_child"
        self.metadata = {"hnsw:space": "cosine"}  # 余弦相似度
        self.LAW_NAMES_PATH = DATA_DIR / "law_names.json"
        self.BM25_PERSIST_PATH = DATA_DIR / 'bm25_index.pkl'
        # 2. 初始化 Embedding 和 VectorStore
        self.embeddings = get_embedding_model()
        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory= DATA_DIR / "chroma_db",
            collection_metadata=self.metadata,
        )

        # 3. 初始化 DocStore
        # 父块（大块）不存向量库，而是存到这里（内存或持久化存储）
        self.doc_store = SQLiteDocStore(DATA_DIR / 'chroma_db_parent_docs')

        # 4. 定义切分器
        # 父块：1024 字符，包含完整的章节上下文
        self.parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
        # 子块：256 字符，用于精准匹配关键词
        self.child_splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=64)

        #构建BM25检索器
        self.bm25_retriever = None
        BM25Retriever.k = top_k

        if os.path.exists(self.BM25_PERSIST_PATH):
            try:
                with open(self.BM25_PERSIST_PATH, "rb") as f:
                    self.bm25_retriever = pickle.load(f)
                logger.info(f"✅ 成功从磁盘加载 BM25 索引")
            except Exception as e:
                logger.warning(f"⚠️ 加载 BM25 索引失败 ({e})，将重新构建。")
                self.bm25_retriever = None

        # 5. 初始化检索器
        self.vector_retriever = ParentDocumentRetriever(
            vectorstore=self.vector_store,
            docstore=self.doc_store,  # 传入上面创建的 store
            child_splitter=self.child_splitter,
            parent_splitter=self.parent_splitter,
            search_kwargs={"k": top_k},  # 【修正】这里必须传字典 {"k": 1}，不能直接传数字
        )
        #创建混合检索器
        if self.bm25_retriever:
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, self.vector_retriever],
                weights=[0.5, 0.5]
            )
        else:
            # 第一次运行时，bm25_retriever 为空，为了避免报错，先只传入 vector_retriever
            # 注意：LangChain 的 EnsembleRetriever 要求 retrievers 列表不能为空
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.vector_retriever],
                weights=[1.0]  # 如果只有向量检索，权重设为 1
            )

        self.retriever = self.ensemble_retriever

    # 格式化输出内容
    def pretty_print_docs(self,docs):
        print(
            f"\n{'-' * 100}\n".join(
                [f"Document {i + 1}:\n\n" + d.page_content for i, d in enumerate(docs)]
            )
        )

    def load_law_names(self) -> List[str]:
        """从本地 JSON 读取已入库的法律名称列表；文件不存在或为空则返回空列表。"""
        if not os.path.exists(self.LAW_NAMES_PATH):
            return []
        try:
            with open(self.LAW_NAMES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []
    def save_law_names(self, names: List[str]) -> None:
        """将法律名称列表去重并持久化到 JSON。"""
        os.makedirs(os.path.dirname(self.LAW_NAMES_PATH), exist_ok=True)
        unique = sorted(set(n for n in names if n and isinstance(n, str)))
        with open(self.LAW_NAMES_PATH, "w", encoding="utf-8") as f:
            json.dump(unique, f, ensure_ascii=False, indent=2)

    def update_law_names_from_documents(self, parent_docs: List[Document]) -> None:
        """
        从当前构建得到的父文档中提取 law_name，与已有名单合并后持久化。
        在每次构建向量库（单文件或文件夹）完成后调用，实现「每处理一个文件则更新名单」。
        """
        current = [doc.metadata.get("law_name") for doc in parent_docs if doc.metadata.get("law_name")]
        existing = self.load_law_names()
        merged = sorted(set(existing) | set(current))
        self.save_law_names(merged)
        logger.info(f"   📋 法律名单已更新，共 {len(merged)} 部（本次新增 {len(set(current))} 部）")

    def text_loader(self, file_path):
        """
        加载文本文件：支持单文件或整个文件夹
        """
        path = Path(file_path)

        # 1. 尝试导入必要的库
        try:
            # 注意：新版 LangChain 通常使用 langchain_community
            # 如果你确实使用的是 langchain_classic，请保持原样
            from langchain_community.document_loaders import TextLoader, DirectoryLoader
        except ImportError:
            logger.error("请安装依赖: pip install langchain-community")
            return []

        # 2. 分支处理：文件夹 vs 文件
        if path.is_dir():
            logger.info(f"📂 检测到目录，开始批量加载: {path}")

            # 使用 DirectoryLoader 加载目录下所有 .txt 文件
            # glob="**/*.txt" 表示递归加载所有子目录下的 txt 文件
            loader = DirectoryLoader(
                path=str(path),
                glob="**/*.txt",
                loader_cls=TextLoader,
                # 【关键】自动检测编码，防止 utf-8 和 gbk 混用导致的报错
                loader_kwargs={'autodetect_encoding': True},
                show_progress=True,  # 显示进度条
                use_multithreading=True  # 开启多线程加速
            )
            docs = loader.load()
            logger.info(f"✅ 目录加载完成，共加载 {len(docs)} 个文档。")
            return docs

        elif path.is_file():
            if not path.suffix == ".txt":
                raise ValueError(f"❌ 不支持的文件格式: {path.suffix}，请传入 .txt 文件")

            logger.info(f"📄 正在加载单文件: {path}")
            try:
                # 单文件加载
                loader = TextLoader(str(path), encoding="utf-8")
                docs = loader.load()
                logger.info(f"✅ 单文件加载完成")
                return docs
            except UnicodeDecodeError:
                # 如果 utf-8 失败，尝试自动检测
                logger.warning(f"UTF-8 解码失败，尝试自动检测编码: {path}")
                loader = TextLoader(str(path), autodetect_encoding=True)
                return loader.load()

        else:
            raise FileNotFoundError(f"❌ 路径不存在: {file_path}")

    def BM25_add_documents(self, docs):
        logger.info("🔍 BM25开始处理文档，待处理数量: {len(docs)} 个")
        sub_chunks = self.child_splitter.split_documents(docs)
        logger.info(f"   📦 子块数量: {len(sub_chunks)} 个")

        if self.bm25_retriever is None:
            self.bm25_retriever = BM25Retriever.from_documents(
                documents=sub_chunks,
            )
        else:
            logger.info("   📦 追加子块数量: {len(sub_chunks)} 个")
            self.bm25_retriever.add_documents(sub_chunks)

        try:
            with open(self.BM25_PERSIST_PATH, "wb") as f:
                pickle.dump(self.bm25_retriever, f)
            logger.info(f"💾 BM25 索引已持久化保存到 {self.BM25_PERSIST_PATH}")
        except Exception as e:
            logger.error(f"❌ BM25 保存失败: {e}")

    def add_documents(self, docs):
        """
        . 前置检测：基于法律名称去重
        . 增量添加：只添加新法律文档
        . 后置更新：更新法律名单 JSON
            """
        if not docs:
            logger.info("❌ 无文档需要入库。")
            return

        logger.info(f"🔍 开始处理文档，待检测数量: {len(docs)} 个")

        # --- 第一步：前置检测（基于法律名称去重）---
        # 1. 读取当前已入库的法律名称列表
        existing_law_names = set(self.load_law_names())  # 转为集合加快查询速度

        # 2. 筛选出本次是“新”的法律文档
        # 假设文档元数据中包含 "law_name" 字段
        new_docs = []
        for doc in docs:
            law_name = Path(doc.metadata.get("source")).stem
            # 如果 law_name 不存在，或者该法律名称尚未在名单中，则视为新文档
            if not law_name or law_name not in existing_law_names:
                new_docs.append(doc)
            else:
                logger.debug(f"⏭️ 跳过已存在法律: {law_name} (文件: {doc.metadata.get('source', 'unknown')})")
        if not new_docs:
            logger.info("✅ 无新法律文档需要入库，名单与数据库已最新。")
            return  # 直接返回，无需后续操作

        logger.info(f"📥 准备入库新文档: {len(new_docs)} 个")

        # --- 第二步：执行入库 ---
        # 这里会触发切分逻辑，将父块存入 SQLite，子块存入 Chroma
        # 注意：这里传入的是过滤后的 new_docs

        self.vector_retriever.add_documents(new_docs)
        self.BM25_add_documents(new_docs)  # BM25

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5, 0.5]  # 可以根据需求调整，例如 [0.3, 0.7]
        )

        self.retriever = self.ensemble_retriever
        # --- 第三步：后置更新名单（复用你现有的完美方法）---
        # 调用你已有的方法，它会自动去重并保存
        # 传入的是刚刚入库的 new_docs
        self.update_law_names_from_documents(new_docs)

        # --- 第四步：日志统计 ---
        # 此时从向量库获取统计信息
        vector_stats = self.vector_store.get()
        logger.info(f"✅ 文档入库及名单更新完成。")
        logger.info(f"   📊 当前向量库总量: {len(vector_stats['ids'])} 块")


    def search(self, query):
        """检索方法"""
        doc_query = self.retriever.invoke(query)
        print("-------------------混合检索-------------------------")
        return self.pretty_print_docs(doc_query)



if __name__ == "__main__":
    CURRENT_DIR = Path(__file__).parent
    # 构建 data 文件夹的绝对路径 (假设 data 文件夹在 legal 项目根目录下)
    DATA_DIR = CURRENT_DIR.parent / "data"
    file_path = DATA_DIR / "cleaned_output"
    # --- 修改结束 ---

    vector = VectorStore(top_k=3)
    query = "中华人民共和国劳动法的第七条内容是什么"
    print(query)
    aw = vector.search(query)
    print(aw)

