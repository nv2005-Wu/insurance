from sqlalchemy.ext.asyncio import AsyncSession

from decimal import Decimal
from app.common.schemas import PageResult
from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository
from app.modules.product.schemas import ProductResponse


class ProductService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = ProductRepository(session)

    async def list_products(
        self,
        category: str | None = None,
        page: int = 1,
        page_size: int = 6,
    ) -> PageResult[ProductResponse]:
        products, total = await self.repository.find_page(category, page, page_size)
        return PageResult(
            items=[ProductResponse.model_validate(p) for p in products],
            page=page,
            page_size=page_size,
            total=total,
        )


    async def list_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category: int,
    ) -> list[Product]:
        candidate_products: list[Product] = []

        for category in dict.fromkeys(categories):
            products = await self.repository.find_limited_by_category(
                category=category,
                premium_min=premium_min,
                limit=limit_per_category,
            )
            candidate_products.extend(products)

        return candidate_products