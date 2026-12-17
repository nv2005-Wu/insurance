from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.agents.claim_agent import init_claim_agent
from app.agents.insurance_advisor import init_insurance_agent
from app.agents.schemas import InsuranceAgentContext, InsuranceAgentState, Intent
from app.infra.database import AsyncSessionFactory
from app.modules.handoff.service import HandoffService
from .intent_router import intent_router
from app.agents.chitchat import init_chitchat_agent
from app.core.logging import get_logger

logger = get_logger(__name__)


# 一、定义节点

# 1.路由节点
async def route_node(
    state: InsuranceAgentState,
) -> Command[Intent]:
    """意图识别节点，后续再完善"""
    # 1.获取active_workflow，也就是上一轮会话的工作流
    previous_workflow = state.get("active_workflow", "")
    # 2.获取上轮AI消息
    previous_ai_message = find_previous_ai_message(state['messages'])
    # 3.拼接上下文
    context = f"上轮对话工作流:{previous_workflow}\n上轮对话AI回复:{previous_ai_message}"
    # 4.意图识别
    result = await intent_router.route(state['messages'][-1].content, context)

    # 4.1.返回str，说明是寒暄，直接返回固定回复，跳至END
    if isinstance(result, str):
        return Command(
            update={
                "messages": [AIMessage(content=result)],
                "previous_workflow": previous_workflow,
                "active_workflow": "chitchat",
            },
            goto=END,
        )

    # 4.2.返回RouteResult，记录上轮工作流、本轮工作流
    return Command(
        update={
            "previous_workflow": previous_workflow,
            "active_workflow": result.intent
        },
        goto=result.intent,
    )


def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage
        if not isinstance(message, AIMessage):
            continue
        # 跳过工具消息
        if message.tool_calls:
            continue
        # 如果是正常AIMessage，直接返回
        if message.text:
            return message.text
    # 如果是空消息
    return ""


# 2.理赔节点：由理赔Agent子图处理，注册见 init_insurance_orchestrator。

# 3.人工节点：登记转人工请求并落库
async def human_handoff_node(
    state: InsuranceAgentState,
    runtime: Runtime[InsuranceAgentContext],
    config: RunnableConfig,
) -> dict:
    """把用户的转人工请求登记到数据库，返回工单号"""

    user_id = runtime.context.user_id
    thread_id = parse_thread_id(config)
    reason = find_latest_user_text(state["messages"])

    async with AsyncSessionFactory() as session:
        service = HandoffService(session)
        ticket_id = await service.create_handoff(
            user_id=user_id,
            thread_id=thread_id,
            reason=reason,
        )

    logger.info("转人工请求已登记", ticket_id=str(ticket_id), user_id=user_id)
    return {
        "messages": [
            AIMessage(f"已为您登记转人工请求，工单号 {ticket_id}，客服会尽快与您联系。")
        ]
    }


def parse_thread_id(config: RunnableConfig) -> UUID | None:
    """从RunnableConfig中解析thread_id，非法值返回None"""
    raw = config.get("configurable", {}).get("thread_id")
    if not raw:
        return None
    try:
        return UUID(str(raw))
    except (ValueError, TypeError, AttributeError):
        return None


def find_latest_user_text(messages: list[BaseMessage]) -> str | None:
    """取本轮用户消息文本，作为转人工原因"""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            text = message.content if isinstance(message.content, str) else ""
            return text or None
    return None


# 4.fallback节点
def fallback_node(state: InsuranceAgentState) -> dict:
    return {"messages": [AIMessage("我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。")]}


# 二、定义主Graph
def init_insurance_orchestrator(
    checkpointer: AsyncPostgresSaver,
):
    """初始化保险顾问主Graph"""

    builder = StateGraph(InsuranceAgentState, context_schema=InsuranceAgentContext)
    builder.add_node("route", route_node)
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("recommendation_plan", init_insurance_agent())
    builder.add_node("claim", init_claim_agent())
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "route")
    builder.add_edge("chitchat", END)
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)

    return builder.compile(checkpointer=checkpointer)
