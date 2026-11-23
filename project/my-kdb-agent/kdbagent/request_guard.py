"""Check the context budget before each model request."""

from dataclasses import replace

from kdb_tools import guard
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models import ModelRequestContext


def _compact_lookup_message(message: ModelMessage, tool_names: tuple[str, ...]) -> ModelMessage:
    if not isinstance(message, ModelRequest):
        return message

    parts = []
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.tool_name in tool_names and isinstance(part.content, dict):
            rows = part.content.get("rows")
            if isinstance(rows, list):
                compact = {
                    **part.content,
                    "rows": [
                        {field: row[field] for field in ("iri", "title", "value", "metric", "evidence_count")
                         if field in row}
                        for row in rows
                    ],
                    "note": "Earlier lookup summarized. Use get_object with a row IRI for full fields and evidence.",
                }
                part = replace(part, content=compact)
        parts.append(part)
    return replace(message, parts=parts)


def _check(request: ModelRequestContext, context: int) -> None:
    # Request parameters include instructions and tool schemas.
    message_parts = [message.parts for message in request.messages]
    guard.check(repr(message_parts) + repr(request.model_request_parameters), context)


def request_size_guard(context: int, *, compact_lookups: tuple[str, ...] = ()) -> Hooks:
    hooks = Hooks()

    @hooks.on.before_model_request
    async def check_request_size(_ctx, request: ModelRequestContext) -> ModelRequestContext:
        try:
            _check(request, context)
        except guard.PromptTooLong:
            if not compact_lookups:
                raise
            earlier = [_compact_lookup_message(msg, compact_lookups) for msg in request.messages[:-1]]
            request = replace(request, messages=earlier + request.messages[-1:])
            _check(request, context)
        return request

    return hooks
