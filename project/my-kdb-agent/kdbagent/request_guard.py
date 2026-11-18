"""Check the context budget before each model request."""

from kdb_tools import guard
from pydantic_ai.capabilities import Hooks
from pydantic_ai.models import ModelRequestContext


def request_size_guard(context: int) -> Hooks:
    hooks = Hooks()

    @hooks.on.before_model_request
    async def check_request_size(_ctx, request: ModelRequestContext) -> ModelRequestContext:
        # Request parameters include instructions and tool schemas.
        message_parts = [message.parts for message in request.messages]
        guard.check(repr(message_parts) + repr(request.model_request_parameters), context)
        return request

    return hooks
