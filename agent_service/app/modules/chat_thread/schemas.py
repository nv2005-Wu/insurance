from datetime import datetime
from uuid import UUID
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class ChatThreadCreate(BaseModel):
    """创建会话请求"""

    title: str = Field(default="新会话", min_length=1, max_length=200)

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        return value.strip()


class ChatThreadResponse(BaseModel):
    """会话响应"""

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
    """历史消息"""

    role: Literal["user", "assistant"]
    content: str
    # AI消息的引用来源，按消息id从state的additional_info映射取出。
    # 必须声明该字段，否则Pydantic默认忽略多传的参数，序列化时丢失，
    # 导致切换会话后历史回答只剩[ref-xxx]标记、无法展开原文。
    additional_info: dict[str, Any] | None = None


class ChatHistoryResponse(BaseModel):
    """会话历史响应"""

    thread_id: UUID
    messages: list[ChatMessageResponse]
    # 挂起的方案确认卡片。从 Checkpointer 恢复的 snapshot.interrupts 读取，
    # 用户切换会话再回来时据此重新渲染 interrupt 卡片。
    # 必须声明该字段，否则 Pydantic 默认忽略多传的参数，序列化时丢失，
    # 导致切回来后卡片不再出现。
    interrupt: dict[str, Any] | None = None