import json

from sqlalchemy.orm import Session

from app.agents import cat_intel, provider, tools
from app.agents.schemas import CatIntelRequest, CatIntelResponse
from app.config import settings
from app.time_utils import utc_now

SYSTEM_PROMPT = """你是校园猫情报查询规划器。只按用户问题选择所需的只读工具，地点参数须来自问题或上下文。
附近查询使用客户端已授权的位置。不要重复调用同一查询，获得结果后停止。最终回答由服务端依据已审核记录生成。"""

TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "cat_activity", "description": "查询一只猫近14天的活动记录", "parameters": {"type": "object", "properties": {"cat_name": {"type": "string"}}, "required": ["cat_name"]}}},
    {"type": "function", "function": {"name": "location_activity", "description": "查询地点近14天的猫活动", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}},
    {"type": "function", "function": {"name": "hotspots", "description": "查询近14天校园热点", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "nearby_activity", "description": "根据用户授权的位置查询1公里内活动", "parameters": {"type": "object", "properties": {}}}},
]


def run_cat_intel(db: Session, request: CatIntelRequest) -> CatIntelResponse:
    remaining = settings.AGENT_MAX_TOOL_CALLS
    if remaining <= 0 or not provider.is_configured():
        return cat_intel.answer_cat_intel(db, request)

    context = request.context.model_dump(mode="json", exclude_none=True, exclude={"latitude", "longitude"})
    context["has_location"] = request.context.latitude is not None and request.context.longitude is not None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"用户上下文：{json.dumps(context, ensure_ascii=False)}\n问题：{request.message}"},
    ]
    answers = []
    try:
        while remaining > 0:
            reply = provider.complete(messages, TOOL_DEFINITIONS)
            calls = reply.get("tool_calls") if isinstance(reply, dict) else None
            if not isinstance(calls, list) or not calls:
                break
            messages.append(reply)
            # A single model turn can request multiple tools. Count each dispatch.
            for call in calls[:remaining]:
                remaining -= 1
                result = _execute(db, call, request)
                if not any(item.answer == result.answer for item in answers):
                    answers.append(result)
                messages.append({
                    "role": "tool", "tool_call_id": call["id"],
                    "content": result.model_dump_json(include={"answer", "evidence"}),
                })
    except (provider.AgentProviderError, KeyError, TypeError, ValueError):
        # Keep completed queries if the next planning round fails.
        pass
    if not answers:
        return cat_intel.answer_cat_intel(db, request)

    # Only server-rendered facts reach the client. Model prose is never evidence.
    levels = ("none", "low", "medium", "high")
    return CatIntelResponse(
        answer="\n".join(item.answer for item in answers),
        mode="agent",
        intent="tool_answer",
        confidence=min((item.confidence for item in answers), key=levels.index),
        evidence=[entry for item in answers for entry in item.evidence],
        actions=[action for item in answers for action in item.actions],
        limitations=[cat_intel.GENERIC_LIMITATION],
        generated_at=utc_now(),
    )


def _execute(db: Session, call: dict, request: CatIntelRequest) -> CatIntelResponse:
    name = call["function"]["name"]
    args = provider.parse_arguments(call)
    if not isinstance(args, dict):
        raise ValueError("Expected an object of tool arguments")
    if name == "cat_activity":
        query = args.get("cat_name")
        cat = tools.find_cat(db, query) if isinstance(query, str) else None
        if cat:
            return cat_intel.answer_cat(db, cat)
    elif name == "location_activity":
        location = args.get("location")
        if isinstance(location, str) and location.strip():
            location = location.strip()
            if location in request.message or location == request.context.location_name:
                return cat_intel.answer_location(db, location)
    elif name == "nearby_activity":
        if request.context.latitude is not None and request.context.longitude is not None:
            return cat_intel.answer_nearby(db, request)
    elif name == "hotspots":
        return cat_intel.answer_hotspots(db, request)
    raise ValueError("Unsupported tool or missing query context")
