from collections.abc import AsyncIterator

from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import AdditionalInfo, InsuranceAgentContext
from app.modules.chat.schemas import ChatRequest
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from app.modules.chat_thread.repository import ChatThreadRepository
from app.core.logging import get_logger

logger = get_logger(__name__)


class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent
        # subgraphs=True下同一interrupt会从子图和主图各冒泡一次，
        # 用该标记去重，本次请求只推一次interrupt事件
        self._interrupt_sent = False

    async def stream_chat(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.校验通过后，调用Agent

        # 2.1.准备Agent输入
        if request.decision:
            _input = Command(resume=request.decision)
        else:
            _input = {"messages": [HumanMessage(content=request.message)]}

        config = {"configurable": {"thread_id": str(request.thread_id)}}

        # 2.2.记录引用信息，用于溯源写回state
        additional_info: AdditionalInfo = {}
        streamed_text = False

        # 2.3.使用标准astream订阅messages/custom/updates三种流
        # 业务节点(recommendation_plan/chitchat)都是子图，必须subgraphs=True，
        # 否则子图内部的流式token和custom溯源事件都不会冒泡到主图
        # subgraphs=True时每条事件是(namespace, mode, payload)三元组
        async for namespace, mode, payload in self.agent.astream(
            _input,
            config,
            # 必须传InsuranceAgentContext对象。传dict会导致工具里
            # runtime.context是dict，访问.user_id抛AttributeError
            context=InsuranceAgentContext(user_id=user_id),
            stream_mode=["messages", "custom", "updates"],
            subgraphs=True,
        ):
            # 2.3.1.模型流式输出的文本token
            if mode == "messages":
                message, metadata = payload
                if metadata.get("langgraph_node") != "model":
                    continue
                if not isinstance(message, AIMessageChunk):
                    continue
                if isinstance(message.content, str) and message.content:
                    streamed_text = True
                    yield ServerSentEvent(data=message.content, event="message")

            # 2.3.2.自定义事件：闲聊流式token + 工具写出的条款引用溯源
            elif mode == "custom":
                if not isinstance(payload, dict):
                    continue
                # 闲聊子图用astream逐token写出，与推荐/理赔的messages流一样
                # 按增量推给前端。收到chunk即标记已有流式文本，updates分支
                # 不再重复推送完整消息。
                if payload.get("type") == "message_chunk":
                    text = payload.get("data", "")
                    if isinstance(text, str) and text:
                        streamed_text = True
                        yield ServerSentEvent(data=text, event="message")
                    continue
                if payload.get("type") != "additional_info":
                    continue
                # 本轮可能调用多次检索工具，多次 custom 事件要累加合并，
                # 否则 additional_info 只剩最后一批，前面批次的 ref 全部丢失，
                # 写回 state 时历史消息会缺引用。工具已保证 ref 编号全局唯一，
                # 因此按 key 合并不会冲突。
                chunk = payload.get("data", {})
                if not isinstance(chunk, dict) or not chunk:
                    continue
                additional_info.update(chunk)
                # 推给前端的必须是本批增量：前端每收一个事件就 append 一次，
                # 若推全量会导致已 attach 的来源重复累加。
                yield ServerSentEvent(data=chunk, event="additional_info")

            # 2.3.3.节点更新：捕获interrupt和纯非流式节点的完整AI回复
            elif mode == "updates":
                if not isinstance(payload, dict):
                    continue

                # interrupt暂停时，LangGraph会把中断写入__interrupt__。
                # subgraphs=True下同一中断会从子图和主图各冒泡一次，
                # 用interrupt.id去重，避免前端弹出两次方案确认卡片。
                interrupts = payload.get("__interrupt__")
                if interrupts:
                    if not self._interrupt_sent:
                        for item in interrupts:
                            yield ServerSentEvent(data=item.value, event="interrupt")
                        self._interrupt_sent = True
                    continue

                # 已有流式文本则跳过，避免updates里的完整消息与流式token重复输出。
                # 闲聊改成astream后也会命中这里，不再从updates重复推整段。
                if streamed_text:
                    continue

                # 只处理主图层的节点更新。subgraphs=True下，子图节点(如chitchat)
                # 的更新会先从子图层冒泡一次，再从主图层冒泡一次；且主图层收到
                # 的子图输出messages是累积的完整历史。两者都遍历会把上一轮回复
                # 当成本轮回复重推，这正是闲聊回答反复重复的根因。
                # 寒暄(route)、转人工、fallback等主图节点无流式token，
                # 它们只在主图层出现一次，从这里取本轮新增的AI消息即可。
                if namespace:
                    continue

                for node_update in payload.values():
                    if not isinstance(node_update, dict):
                        continue
                    messages = node_update.get("messages", [])
                    # 只取最后一条有文本的AI消息：主图层的子图输出会带上历史，
                    # 最后一条才是本轮真正新增的回复。
                    last_text: str | None = None
                    for message in messages:
                        if not isinstance(message, AIMessage):
                            continue
                        if message.tool_calls or not message.text:
                            continue
                        last_text = message.text
                    if last_text:
                        yield ServerSentEvent(data=last_text, event="message")

        # 2.4.把引用溯源写回state，供历史消息展示
        # 关键：不能用流式阶段记录的final_message_id。推荐方案场景下，
        # 第一条model消息往往是"调用检索工具"的空消息(content为空)，
        # 它的id被final_message_id记下，而真正带[ref-xxx]文本的回答是后面
        # 另一条消息、另一个id。若用前者写回，get_history按回答消息的id
        # 查找时取不到，历史消息的溯源就全部变成纯文本、点不开。
        # 因此这里从最新state里找"最后一条带文本的AIMessage"，
        # 与chat_thread.get_history的读取口径(message.id + message.text)一致。
        if additional_info:
            snapshot = await self.agent.aget_state(config)
            target_message_id: str | None = None
            for message in reversed(snapshot.values.get("messages", [])):
                if isinstance(message, AIMessage) and message.text:
                    target_message_id = message.id
                    break
            if target_message_id:
                await self.agent.aupdate_state(
                    config,
                    {"additional_info": {target_message_id: additional_info}},
                )

        # 2.5.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")
