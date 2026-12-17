from typing import TypeVar, Generic

from pydantic import BaseModel, ConfigDict


# 数据校验的基类
class BaseSchema(BaseModel):
    # 可以让Base Model校验字段时不仅可以基于dict获取属性，还可以基于类的字段来获取属性
    # 因此只要类型A 与 类型B属性一样 就可以把类A的属性直接复制给B
    model_config = ConfigDict(from_attributes=True)


# 定义一个通用 泛型
T = TypeVar("T")


class PageResult(BaseModel, Generic[T]):
    """通用分页结果"""

    items: list[T]
    page: int
    page_size: int
    total: int
