import json
from decimal import Decimal

from langchain.tools import ToolRuntime, tool
from langgraph.config import get_stream_writer
from fastapi.encoders import jsonable_encoder
from app.agents.schemas import InsuranceAgentContext
from app.infra.database import AsyncSessionFactory
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.product.service import ProductService
from langgraph.types import interrupt


def _next_ref_ids(runtime: ToolRuntime[InsuranceAgentContext], count: int) -> list[str]:
    """从 context 里的累加计数器分配本轮全局唯一的 ref 编号。

    多次工具调用（含不同 agent）共享同一个 context，list 原地递增，
    避免每批检索都从 ref-001 开始、后批覆盖前批的问题。
    """
    offset = runtime.context.ref_offset[0]
    runtime.context.ref_offset[0] = offset + count
    return [f"ref-{offset + i + 1:03d}" for i in range(count)]


@tool
async def query_candidate_products(
    categories: list[str],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
) -> list[dict]:
    """根据险种和保费条件查询可用于推荐的候选保险产品。

    当用户咨询具体保险产品或需要保险产品推荐时使用。

    Args:
        categories: 产品分类列表，可选值为 medical、
            critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """

    async with AsyncSessionFactory() as session:
        service = ProductService(session)
        products = await service.list_candidates(
            categories=categories,
            premium_min=premium_min,
            limit_per_category=limit_per_category,
        )
    # 把结果转为JSON返回给LLM，方便LLM阅读
    return jsonable_encoder(products)

@tool
async def query_product_clause(
    query: str,
    k: int,
    product_id: int,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> str:
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        k: 返回的文档数量。
        product_id: 保险产品ID。
    """
    from app.rag import retriever

    chunks = await retriever.retrieve(query, k, product_id)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 本轮全局唯一编号，避免多次检索时编号重复、互相覆盖
    ref_ids = _next_ref_ids(runtime, len(chunks))
    # 把model转换字典数据
    sources = {
        ref_id: {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for ref_id, chunk in zip(ref_ids, chunks)
    }
    # 把sources写到自定义事件中
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)

@tool
async def save_insurance_plan(
    plan: InsurancePlanCreate,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> dict[str, str]:
    """请用户确认后，保存当前保险推荐方案。"""

    decision = interrupt(  # 中断执行，把方案发给用户看看
        {
            "plan": plan.model_dump(mode="json"),
            "confirm_info": "是否确认保存这份保险推荐方案？",
            "action": ["approve", "reject"],
        }
    )
    # 如果用户拒绝，则拒绝向下执行
    if decision.get("action") != "approve":
        return {"message": f"用户取消保存保险方案, 原因:{decision.get('reject_reason')}"}

    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        plan_id = await service.create_plan(
            user_id=runtime.context.user_id,
            data=plan,
        )

    return {
        "plan_id": str(plan_id),
        "message": "保险方案保存成功",
    }


# 理赔材料清单（静态知识，无需查库）。键为险种英文码。
CLAIM_MATERIALS: dict[str, dict[str, object]] = {
    "medical": {
        "category": "医疗险",
        "materials": [
            "被保险人身份证正反面",
            "诊断证明、出院小结",
            "住院/门诊病历",
            "医疗费用发票原件",
            "费用明细清单",
            "医保结算单（如有医保）",
            "被保险人本人银行卡",
        ],
        "notes": "门诊与住院材料略有差异，具体以保险公司要求为准。",
    },
    "critical_illness": {
        "category": "重疾险",
        "materials": [
            "被保险人身份证正反面",
            "专科医生出具的诊断证明书",
            "病理检查报告、血液/影像检查报告",
            "出院小结或门诊病历",
            "被保险人本人银行卡",
        ],
        "notes": "重疾险为定额给付，一般无需医疗费用发票。",
    },
    "accident": {
        "category": "意外险",
        "materials": [
            "被保险人身份证正反面",
            "意外事故证明（如交警认定书、单位/学校证明）",
            "诊断证明、病历",
            "医疗费用发票及清单（意外医疗）",
            "伤残鉴定报告（意外伤残）",
            "被保险人本人银行卡",
        ],
        "notes": "意外身故/伤残与意外医疗所需材料不同，按实际出险情形准备。",
    },
    "life": {
        "category": "寿险",
        "materials": [
            "被保险人身份证正反面",
            "户籍注销证明、死亡证明",
            "受益人身份证明及关系证明",
            "保单合同",
            "受益人本人银行卡",
        ],
        "notes": "身故理赔须核验受益人身份，具体以保险公司要求为准。",
    },
}


@tool
async def query_claim_materials(
    category: str,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> str:
    """查询某险种办理理赔通常需要准备的材料清单。

    Args:
        category: 险种英文码，可选 medical（医疗）、critical_illness（重疾）、
            accident（意外）、life（寿险）。
    """

    key = category.strip().lower()
    data = CLAIM_MATERIALS.get(key)
    if data is None:
        return (
            "未找到该险种的理赔材料清单，可选险种为："
            "medical / critical_illness / accident / life。"
        )

    # 与 query_product_clause 保持一致的溯源结构：
    # 每种材料占一个 ref 编号，回答里引用 [ref-xxx] 即可点开看该条原文。
    materials: list[str] = list(data["materials"])
    ref_ids = _next_ref_ids(runtime, len(materials) + 1)
    sources = {
        ref_id: {
            "clause_name": f"{data['category']}理赔材料清单",
            "section_path": "理赔材料",
            "content": material,
        }
        for ref_id, material in zip(ref_ids, materials)
    }
    # 备注也作为一条来源，便于 answer 引用说明性内容
    note_ref = ref_ids[-1]
    sources[note_ref] = {
        "clause_name": f"{data['category']}理赔材料清单",
        "section_path": "注意事项",
        "content": str(data["notes"]),
    }

    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    return json.dumps(sources, ensure_ascii=False)