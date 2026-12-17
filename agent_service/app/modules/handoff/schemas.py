from pydantic import BaseModel


class HandoffCreate(BaseModel):
    """创建转人工请求的参数"""

    reason: str | None = None
