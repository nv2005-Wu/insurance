import time
from pathlib import Path
from uuid import uuid4

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_milvus import Milvus
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from mineru import MinerU

from app.core.config import APP_ROOT, settings
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository
from app.core.logging import get_logger
logger = get_logger(__name__)


MARKDOWN_OPTIMIZATION_PROMPT = """
下面这份 Markdown 文档是从保险条款 PDF 解析得来，由于 PDF 中的各个小节是以表格形式存在，所以解析时出现错乱。你分析内容，帮我转为格式正确的 Markdown，特别是标题编号要正确。
- 保持标题原有的相对层级，不要额外提升或降低标题等级；目录和文档名不计入标题等级。
- 输出结果中不要包含正文开始之前的部分。
- 输出结果只包含 Markdown 正文，不要解释或代码围栏。
- 不要修改保险条款。
""".strip()


class RAGPipeline:

    def __init__(self, vector_store: Milvus) -> None:
        self._vector_store = vector_store

        # 1.初始化文档解析工具
        self._mineru = MinerU(settings.rag.mineru_token)

        self._model = init_chat_model(
            model=settings.llm.model,
            model_provider="openai",
            api_key=settings.llm.api_key,
            base_url=settings.llm.base_url,
            extra_body={"enable_thinking": False},
            max_tokens=10000,
        )

        # 2.初始化文档切分工具
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=True,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )
        # 优化阶段专用切分器：按 Markdown 标题边界切段，保留标题符号，
        # 每段控制在 max_tokens 能完整输出的范围内，避免整篇一次性调用被截断。
        self._optimization_splitter = RecursiveCharacterTextSplitter(
            chunk_size=6000,
            chunk_overlap=0,
            separators=["\n# ", "\n## ", "\n### ", "\n#### ", "\n", ""],
            keep_separator="start",
        )
        logger.info("RAG Pipeline 初始化完成✅️")

    async def ingest(self, product: Product) -> None:
        started = time.perf_counter()

        # 1.解析并优化保险条款
        logger.info("【1/4】开始解析条款PDF", product_id=product.id, clause_name=product.clause_name)
        markdown = self._parse_and_optimize(product.clause_name)
        logger.info("【1/4】条款解析完成", elapsed=f"{time.perf_counter() - started:.1f}s")

        # 2.切分父块和子块
        logger.info("【2/4】开始切分文档")
        parent_chunks, child_chunks = self._chunk(markdown, product)
        logger.info(
            "【2/4】切分完成",
            parent_chunks=len(parent_chunks),
            child_chunks=len(child_chunks),
        )

        # 3.子块存入Milvus
        logger.info("【3/4】开始写入Milvus", child_chunks=len(child_chunks))
        self._save_child_chunks(product.id, child_chunks)
        logger.info("【3/4】Milvus写入完成")

        # 4.父块存入PostgreSQL
        logger.info("【4/4】开始写入PostgreSQL", parent_chunks=len(parent_chunks))
        await self._save_parent_chunks(product.id, parent_chunks)
        logger.info("【4/4】PostgreSQL写入完成", total_elapsed=f"{time.perf_counter() - started:.1f}s")

    def _parse_and_optimize(self, clause_name: str) -> str:
        # 1.使用MinerU解析PDF
        file_path = Path(APP_ROOT / "data" / "raw" / "kb" / clause_name)
        parse_started = time.perf_counter()
        logger.info("  ├ MinerU云端解析中（时间最长，请耐心等待）...")
        result = self._mineru.extract(str(file_path))
        logger.info(
            "  ├ MinerU解析完成",
            elapsed=f"{time.perf_counter() - parse_started:.1f}s",
            markdown_len=len(result.markdown),
        )

        # 2.使用大模型分段优化Markdown（避免整篇一次性调用被 max_tokens 截断）
        return self._optimize_markdown(result.markdown)

    def _optimize_markdown(self, markdown: str) -> str:
        """按标题边界切段后逐段优化，再拼接，保证长条款不因 max_tokens 被截断。"""
        sections = self._optimization_splitter.split_text(markdown)
        logger.info("  └ 大模型分段优化Markdown中...", total_segments=len(sections))

        optimized: list[str] = []
        for index, section in enumerate(sections, start=1):
            seg_started = time.perf_counter()
            response = self._model.invoke(
                [
                    {"role": "system", "content": MARKDOWN_OPTIMIZATION_PROMPT},
                    {"role": "user", "content": section},
                ]
            )
            optimized.append(response.content)
            logger.info(
                "  └ 分段优化进度",
                current=index,
                total=len(sections),
                input_chars=len(section),
                output_chars=len(response.content),
                elapsed=f"{time.perf_counter() - seg_started:.1f}s",
            )

        return "\n\n".join(optimized)

    def _chunk(
        self,
        markdown: str,
        product: Product,
    ) -> tuple[list[ParentChunk], list[Document]]:
        # 1.按照Markdown标题切分父块
        sections = self._markdown_splitter.split_text(markdown)
        parent_chunks: list[ParentChunk] = []
        child_chunks: list[Document] = []

        # 2.遍历父块，继续切分子块
        for section in sections:
            section_path = list(section.metadata.values())
            parent = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                clause_name=product.clause_name,
                section_path=section_path,
                content=section.page_content,
            )
            parent_chunks.append(parent)

            # 子块通过parent_id关联父块
            section.metadata = {
                "product_id": product.id,
                "parent_id": str(parent.id),
            }
            children = self._child_splitter.split_documents([section])

            # 把章节路径拼接到子块正文中，补充语义上下文
            section_header = "\n".join(section_path) + "\n"
            for child in children:
                child.page_content = section_header + child.page_content
            child_chunks.extend(children)

        return parent_chunks, child_chunks

    def _warmup_embedding(self, retries: int = 5, interval: float = 3.0) -> None:
        """预热 Ollama embedding 模型，避免首次 embed 时模型实例尚未就绪导致连接被拒。"""
        embedding_func = self._vector_store.embedding_func
        for attempt in range(1, retries + 1):
            try:
                embedding_func.embed_query("embedding 预热")
                logger.info("  ├ embedding 模型预热完成", attempt=attempt)
                return
            except Exception as exc:
                logger.warning(
                    "  ├ embedding 预热失败，重试",
                    attempt=attempt,
                    retries=retries,
                    error=str(exc)[:120],
                )
                if attempt == retries:
                    raise
                time.sleep(interval)

    def _save_child_chunks(
        self,
        product_id: int,
        child_chunks: list[Document],
    ) -> None:
        # Ollama 一次性 embed 超大批量（实测 >128 条）会使其内部 llama-server
        # 实例崩溃并报 /tokenize 连接被拒；因此拆成小批量写入，每批独立重试。
        batch_size = 64
        retries = 3

        # 旧块只删一次：删在批量循环之前，避免重试某批时误删已写入的其他批
        if self._vector_store.client.has_collection(
            self._vector_store.collection_name
        ):
            self._vector_store.delete(expr=f"product_id == {product_id}")

        total_batches = (len(child_chunks) + batch_size - 1) // batch_size
        for batch_idx, start in enumerate(range(0, len(child_chunks), batch_size), start=1):
            batch = child_chunks[start : start + batch_size]
            for attempt in range(1, retries + 1):
                try:
                    self._vector_store.add_documents(batch)
                    break
                except Exception as exc:
                    logger.warning(
                        "  ├ Milvus批次写入失败，重试",
                        batch=f"{batch_idx}/{total_batches}",
                        attempt=attempt,
                        retries=retries,
                        error=str(exc)[:120],
                    )
                    if attempt == retries:
                        raise
                    time.sleep(3.0)
            logger.info(
                "  ├ 子块批次写入完成",
                batch=f"{batch_idx}/{total_batches}",
                count=len(batch),
            )

    async def _save_parent_chunks(
        self,
        product_id: int,
        parent_chunks: list[ParentChunk],
    ) -> None:
        async with AsyncSessionFactory() as session:
            async with session.begin():
                repository = ParentChunkRepository(session)
                # 删除旧父块
                await repository.delete_by_product_id(product_id)
                # 添加新父块
                repository.add_all(parent_chunks)

    def close(self):
        """关闭mineru连接"""

        self._mineru.close()