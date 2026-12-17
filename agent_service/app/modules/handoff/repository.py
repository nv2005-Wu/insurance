from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.handoff.models import HandoffRequest


class HandoffRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        user_id: int,
        thread_id: UUID | None = None,
        reason: str | None = None,
    ) -> HandoffRequest:
        request = HandoffRequest(
            user_id=user_id,
            thread_id=thread_id,
            reason=reason,
        )
        self.session.add(request)
        await self.session.flush()
        return request
