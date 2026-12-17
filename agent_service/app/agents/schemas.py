from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing import Annotated, Any


AdditionalInfo = dict[str, Any]

# 路由意图常量
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]


class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")



def merge_additional_info(
    left: dict[str, AdditionalInfo],
    right: dict[str, AdditionalInfo],
) -> dict[str, AdditionalInfo]:
    """按照AI消息id合并引用信息"""
    if not left:
        return right
    left.update(right)
    return left

class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    active_workflow: Intent     # 本轮对话激活的工作流
    previous_workflow: Intent   # 上一轮对话激活的工作流
    additional_info: Annotated[ # 记录AI回答中的引用来源信息
        dict[str, AdditionalInfo],
        merge_additional_info
    ]


@dataclass(frozen=True)
class InsuranceAgentContext:
    """保险顾问Agent运行时上下文"""

    user_id: int
    # 本轮对话内跨工具调用累加的溯源编号偏移。
    # 用可变 list 是为了在 frozen context 里也能被工具原地递增，
    # 保证多次 query_product_clause / query_claim_materials 的 ref 编号全局唯一。
    ref_offset: list[int] = field(default_factory=lambda: [0])