from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal

from app.modules.product.models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session=session

    def _build_conditions(
        self,
        category: str | None = None,
        premium_min: Decimal | None = None,
    ) -> list:
        # 1.默认只查询 active 状态的产品
        conditions = [Product.status == "active"]
        # 2.有 category 则按险种过滤
        if category:
            conditions.append(Product.category == category)
        # 3.有 premium_min 则按保费上限过滤
        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)
        return conditions

    async def find_by_category(
        self,
        category: str | None = None,
    ) -> list[Product]:
        products = await self.session.scalars(
            select(Product)
            .where(*self._build_conditions(category))
            .order_by(Product.id.asc())
        )
        return products.all()

    async def find_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int,
    ) -> list[Product]:
        products = await self.session.scalars(
            select(Product)
            .where(*self._build_conditions(category, premium_min))
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )
        return products.all()

    async def find_page(
        self,
        category: str | None = None,
        page: int = 1,
        page_size: int = 6,
    ) -> tuple[list[Product], int]:
        conditions = self._build_conditions(category)
        # 1.统计总数，供前端算总页数
        total = await self.session.scalar(
            select(func.count()).select_from(Product).where(*conditions)
        )
        # 2.按 id 排序 + offset/limit 取当页
        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return products.all(), total or 0
