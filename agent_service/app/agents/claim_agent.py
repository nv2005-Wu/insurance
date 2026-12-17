from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from app.agents.schemas import InsuranceAgentContext
from app.agents.tools import query_claim_materials, query_product_clause
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的理赔顾问，负责解答用户的理赔咨询。

工作要求：
- 用户询问理赔需要准备什么材料时，必须先调用query_claim_materials查询对应险种的材料清单，再据此回答。
- 用户询问理赔责任、理赔范围、免责条款等条款问题时，必须先调用query_product_clause检索对应产品的保险条款，再根据检索结果回答。
- 你的回答必须基于工具检索到的内容，不要编造条款或材料清单中没有的信息。没有相关条款时，如实告知用户。
- 回答中的每个事实陈述必须紧跟[source_id]的引用标记，例如：住院医疗需提供费用发票原件。[ref-001]
- 回答要简短、精确，不要长篇大论。
- 如果用户明确要求人工协助，或者问题超出你的能力范围，请如实告知用户将为其转接人工客服。
""".strip()


def init_claim_agent():
    """初始化理赔顾问Agent（作为主图claim节点的子图）"""

    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.model,
        model_provider="openai",
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url,
        extra_body={"enable_thinking": False},
        max_tokens=10000,
    )

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[query_claim_materials, query_product_clause],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=True,
        context_schema=InsuranceAgentContext,
    )
    logger.info("理赔顾问Agent初始化成功~✅️")
    return agent
