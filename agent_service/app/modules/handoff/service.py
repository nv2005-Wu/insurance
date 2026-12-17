from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.handoff.repository import HandoffRepository


class HandoffService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = HandoffRepository(session)

    async def create_handoff(
        self,
        user_id: int,
        thread_id: UUID | None,
        reason: str | None,
    ) -> UUID:
        """登记一条转人工请求，返回工单号（即记录主键）"""
        try:
            request = await self.repository.create(
                user_id=user_id,
                thread_id=thread_id,
                reason=reason,
            )
            await self.session.commit()
            return request.id
        except Exception:
            await self.session.rollback()
            raise
