"""Responses API streaming helpers."""

import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass, field
from typing import Any

from fastapi.responses import StreamingResponse

from fastapi_openai_compat._shared import (
    STREAM_ERROR_MESSAGE,
    ChunkMapper,
    _extract_reasoning_text,
    _is_custom_event,
    default_chunk_mapper,
)
from fastapi_openai_compat.responses.models import Response

logger = logging.getLogger(__name__)


def format_named_sse_event(event_name: str, data_dict: dict[str, Any]) -> str:
    """Format a named SSE event."""
    return f"event: {event_name}\ndata: {json.dumps(data_dict)}\n\n"


def response_from_text(text: str, resp_id: str, model_name: str) -> Response:
    """Build a full Response object from plain text."""
    part = {"type": "output_text", "text": text, "annotations": []}
    item = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [part],
    }
    return Response(
        id=resp_id,
        object="response",
        created_at=int(time.time()),
        status="completed",
        model=model_name,
        output=[item],
    )


def _response_payload(response: Response) -> dict[str, Any]:
    """
    Dump a ``Response`` for a lifecycle event.

    The fields the OpenAI ``Response`` schema requires but this package's
    ``Response`` model does not carry are filled with their defaults, so the
    payload validates as the OpenAI SDK's ``Response``.
    """
    return {"parallel_tool_calls": True, "tool_choice": "auto", "tools": [], **response.model_dump()}


def create_response_created_event(response: Response) -> str:
    return format_named_sse_event(
        "response.created",
        {"type": "response.created", "response": _response_payload(response)},
    )


def create_response_in_progress_event(response: Response) -> str:
    return format_named_sse_event(
        "response.in_progress",
        {"type": "response.in_progress", "response": _response_payload(response)},
    )


def create_output_item_added_event(output_index: int, item: dict[str, Any]) -> str:
    return format_named_sse_event(
        "response.output_item.added",
        {"type": "response.output_item.added", "output_index": output_index, "item": item},
    )


def create_content_part_added_event(
    item_id: str,
    output_index: int,
    content_index: int,
    part: dict[str, Any],
) -> str:
    return format_named_sse_event(
        "response.content_part.added",
        {
            "type": "response.content_part.added",
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "part": part,
        },
    )


def create_output_text_delta_event(item_id: str, output_index: int, content_index: int, delta: str) -> str:
    return format_named_sse_event(
        "response.output_text.delta",
        {
            "type": "response.output_text.delta",
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "delta": delta,
            "logprobs": [],
        },
    )


def create_output_text_done_event(item_id: str, output_index: int, content_index: int, text: str) -> str:
    return format_named_sse_event(
        "response.output_text.done",
        {
            "type": "response.output_text.done",
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "text": text,
            "logprobs": [],
        },
    )


def create_function_call_arguments_delta_event(item_id: str, output_index: int, delta: str) -> str:
    return format_named_sse_event(
        "response.function_call_arguments.delta",
        {
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "output_index": output_index,
            "delta": delta,
        },
    )


def create_function_call_arguments_done_event(
    item_id: str, output_index: int, arguments: str, name: str | None = None
) -> str:
    payload: dict[str, Any] = {
        "type": "response.function_call_arguments.done",
        "item_id": item_id,
        "output_index": output_index,
        "arguments": arguments,
    }
    if name is not None:
        payload["name"] = name
    return format_named_sse_event("response.function_call_arguments.done", payload)


def create_reasoning_summary_part_added_event(
    item_id: str,
    output_index: int,
    summary_index: int,
    part: dict[str, Any],
) -> str:
    return format_named_sse_event(
        "response.reasoning_summary_part.added",
        {
            "type": "response.reasoning_summary_part.added",
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "part": part,
        },
    )


def create_reasoning_summary_text_delta_event(item_id: str, output_index: int, summary_index: int, delta: str) -> str:
    return format_named_sse_event(
        "response.reasoning_summary_text.delta",
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "delta": delta,
        },
    )


def create_reasoning_summary_text_done_event(item_id: str, output_index: int, summary_index: int, text: str) -> str:
    return format_named_sse_event(
        "response.reasoning_summary_text.done",
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "text": text,
        },
    )


def create_reasoning_summary_part_done_event(
    item_id: str,
    output_index: int,
    summary_index: int,
    part: dict[str, Any],
) -> str:
    return format_named_sse_event(
        "response.reasoning_summary_part.done",
        {
            "type": "response.reasoning_summary_part.done",
            "item_id": item_id,
            "output_index": output_index,
            "summary_index": summary_index,
            "part": part,
        },
    )


def create_content_part_done_event(
    item_id: str,
    output_index: int,
    content_index: int,
    part: dict[str, Any],
) -> str:
    return format_named_sse_event(
        "response.content_part.done",
        {
            "type": "response.content_part.done",
            "item_id": item_id,
            "output_index": output_index,
            "content_index": content_index,
            "part": part,
        },
    )


def create_output_item_done_event(output_index: int, item: dict[str, Any]) -> str:
    return format_named_sse_event(
        "response.output_item.done",
        {
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": item,
        },
    )


def create_response_completed_event(response: Response) -> str:
    return format_named_sse_event(
        "response.completed",
        {"type": "response.completed", "response": _response_payload(response)},
    )


def create_response_failed_event(response: Response, sequence_number: int) -> str:
    """Format a ``response.failed`` event."""
    return format_named_sse_event(
        "response.failed",
        {"type": "response.failed", "sequence_number": sequence_number, "response": _response_payload(response)},
    )


def _with_sequence_number(event: str, sequence_number: int) -> str:
    """Add ``sequence_number`` to an event built by :func:`format_named_sse_event`."""
    header, _, data = event.partition("\ndata: ")
    payload = json.loads(data)
    payload.setdefault("sequence_number", sequence_number)
    return format_named_sse_event(header.removeprefix("event: "), payload)


# ---------------------------------------------------------------------------
# Output items
# ---------------------------------------------------------------------------


def _reasoning_item(item_id: str, text: str, status: str) -> dict[str, Any]:
    return {"id": item_id, "type": "reasoning", "status": status, "summary": [{"type": "summary_text", "text": text}]}


def _message_item(item_id: str, text: str, status: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _function_call_item(item_id: str, call_id: str, name: str, arguments: str, status: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


@dataclass
class _OpenFunctionCall:
    item_id: str
    call_id: str
    name: str
    output_index: int
    tool_index: int | None
    arg_chunks: list[str] = field(default_factory=list)

    @property
    def arguments(self) -> str:
        return "".join(self.arg_chunks)


# ---------------------------------------------------------------------------
# Streaming state machine
# ---------------------------------------------------------------------------


class _ResponseStreamState:
    """
    Encapsulates the event-generation state for a Responses API stream.

    Both the sync and async streaming wrappers delegate all logic here so
    chunk processing, text/function-call item tracking, and finalization
    are defined exactly once.
    """

    def __init__(self, resp_id: str, model_name: str, chunk_mapper: ChunkMapper) -> None:
        self._resp_id = resp_id
        self._model_name = model_name
        self._chunk_mapper = chunk_mapper

        self._response = Response(
            id=resp_id,
            object="response",
            created_at=int(time.time()),
            status="in_progress",
            model=model_name,
            output=[],
        )

        self._next_output_index = 0
        self._content_index = 0
        self._text_item_id: str | None = None
        self._text_output_index = 0
        self._text_parts: list[str] = []
        self._reasoning_item_id: str | None = None
        self._reasoning_output_index = 0
        self._reasoning_parts: list[str] = []
        # Function calls stay open until the model moves on to text or
        # reasoning, or the stream ends: a chunk can carry several calls whose
        # arguments are still arriving, so a new call does not finish the last.
        self._open_calls: list[_OpenFunctionCall] = []
        self._final_output: list[dict[str, Any]] = []
        self._sequence_number = 0
        self.done = False

    def number(self, events: list[str]) -> list[str]:
        """Give each event the next ``sequence_number``, in the order they are sent."""
        numbered = []
        for event in events:
            numbered.append(_with_sequence_number(event, self._sequence_number))
            self._sequence_number += 1
        return numbered

    def start(self) -> list[str]:
        """Emit ``response.created`` and ``response.in_progress``."""
        return [
            create_response_created_event(self._response),
            create_response_in_progress_event(self._response),
        ]

    def process_chunk(self, chunk: Any) -> list[str]:
        """Process one yielded chunk and return the SSE events it produces."""
        if isinstance(chunk, Response):
            self.done = True
            return [create_response_completed_event(chunk)]

        if _is_custom_event(chunk):
            event = chunk.to_event_dict()
            event_name = event.get("type", "response.event")
            return [format_named_sse_event(event_name, event)]

        reasoning_text = _extract_reasoning_text(chunk)
        if reasoning_text is not None:
            events: list[str] = []
            events.extend(self._finalize_text())
            events.extend(self._finalize_function_calls())
            item_id, init_events = self._ensure_reasoning_item()
            events.extend(init_events)
            self._reasoning_parts.append(reasoning_text)
            events.append(
                create_reasoning_summary_text_delta_event(item_id, self._reasoning_output_index, 0, reasoning_text)
            )
            return events

        fc_deltas = self._extract_function_call_deltas(chunk)
        if fc_deltas is not None:
            events = []
            events.extend(self._finalize_reasoning())
            events.extend(self._finalize_text())
            for call_id, tool_index, name, arguments in fc_deltas:
                events.extend(self._handle_function_call_delta(call_id, tool_index, name, arguments))
            return events

        text = self._text_from_chunk(chunk)
        if not text:
            return []

        events = []
        events.extend(self._finalize_reasoning())
        events.extend(self._finalize_function_calls())
        item_id, init_events = self._ensure_text_item()
        events.extend(init_events)
        self._text_parts.append(text)
        events.append(create_output_text_delta_event(item_id, self._text_output_index, self._content_index, text))
        return events

    def finalize(self) -> list[str]:
        """Close any open items and emit ``response.completed``."""
        events: list[str] = []
        events.extend(self._finalize_reasoning())
        events.extend(self._finalize_text())
        events.extend(self._finalize_function_calls())
        completed = Response(
            id=self._resp_id,
            object="response",
            created_at=self._response.created_at,
            status="completed",
            model=self._model_name,
            output=self._final_output,
        )
        events.append(create_response_completed_event(completed))
        return events

    def fail(self) -> list[str]:
        """
        Emit ``response.failed`` after the stream raised.

        Items still open are reported with status ``incomplete``; no ``.done``
        events are sent for them, since their output did not finish.
        """
        open_items: list[tuple[int, dict[str, Any]]] = []
        if self._reasoning_item_id is not None:
            item = _reasoning_item(self._reasoning_item_id, "".join(self._reasoning_parts), "incomplete")
            open_items.append((self._reasoning_output_index, item))
        if self._text_item_id is not None:
            item = _message_item(self._text_item_id, "".join(self._text_parts), "incomplete")
            open_items.append((self._text_output_index, item))
        for call in self._open_calls:
            item = _function_call_item(call.item_id, call.call_id, call.name, call.arguments, "incomplete")
            open_items.append((call.output_index, item))
        output = self._final_output + [item for _, item in sorted(open_items, key=lambda pair: pair[0])]
        failed = Response(
            id=self._resp_id,
            object="response",
            created_at=self._response.created_at,
            status="failed",
            model=self._model_name,
            output=output,
            error={"code": "server_error", "message": STREAM_ERROR_MESSAGE},
        )
        self.done = True
        return [create_response_failed_event(failed, sequence_number=self._sequence_number)]

    # -- private helpers ----------------------------------------------------

    def _allocate_output_index(self) -> int:
        index = self._next_output_index
        self._next_output_index += 1
        return index

    def _text_from_chunk(self, chunk: Any) -> str:
        if isinstance(chunk, str):
            return chunk
        if hasattr(chunk, "content"):
            content = chunk.content
            if isinstance(content, str):
                return content
        mapped = self._chunk_mapper(chunk)
        return mapped if isinstance(mapped, str) else str(mapped)

    def _extract_function_call_deltas(self, chunk: Any) -> list[tuple[str | None, int | None, str | None, Any]] | None:
        """
        Normalize both chunk formats into ``[(call_id, tool_index, name, arguments), ...]``.

        Recognises two shapes:
        * **Explicit attributes** -- ``function_call_id``, ``function_call_name``,
          ``function_call_arguments`` (one delta per chunk).
        * **tool_calls list** -- ``chunk.tool_calls``, each entry carrying
          ``.id``, ``.index``, ``.tool_name`` / ``.name``, ``.arguments``
          (Haystack ``StreamingChunk`` / ``ToolCallDelta`` style). A delta
          without an ``id`` continues an open call.

        Returns ``None`` when the chunk is neither format.
        """
        if (
            hasattr(chunk, "function_call_id")
            and chunk.function_call_id is not None
            and hasattr(chunk, "function_call_arguments")
        ):
            name = chunk.function_call_name if hasattr(chunk, "function_call_name") else None
            return [(str(chunk.function_call_id), None, name, chunk.function_call_arguments)]

        tool_calls = getattr(chunk, "tool_calls", None)
        if tool_calls:
            deltas: list[tuple[str | None, int | None, str | None, Any]] = []
            for tc in tool_calls:
                call_id = getattr(tc, "id", None)
                tool_index = getattr(tc, "index", None)
                tc_name = getattr(tc, "tool_name", None) or getattr(tc, "name", None)
                deltas.append(
                    (
                        None if call_id is None else str(call_id),
                        tool_index if isinstance(tool_index, int) else None,
                        tc_name,
                        getattr(tc, "arguments", None),
                    )
                )
            return deltas

        return None

    def _find_open_call(self, call_id: str | None, tool_index: int | None) -> _OpenFunctionCall | None:
        if call_id is not None:
            return next((call for call in self._open_calls if call.call_id == call_id), None)
        # A delta without an id continues the latest open call with its index,
        # or the latest open call when the chunk format carries no index.
        for call in reversed(self._open_calls):
            if tool_index is None or call.tool_index == tool_index:
                return call
        return self._open_calls[-1] if self._open_calls else None

    def _handle_function_call_delta(
        self, call_id: str | None, tool_index: int | None, name: str | None, arguments: Any
    ) -> list[str]:
        events: list[str] = []
        call = self._find_open_call(call_id, tool_index)
        if call is None:
            call = _OpenFunctionCall(
                item_id=f"fc_{uuid.uuid4().hex}",
                call_id=call_id or f"call_{uuid.uuid4().hex}",
                name=name or "function",
                output_index=self._allocate_output_index(),
                tool_index=tool_index,
            )
            self._open_calls.append(call)
            events.append(
                create_output_item_added_event(
                    call.output_index,
                    _function_call_item(call.item_id, call.call_id, call.name, "", "in_progress"),
                )
            )
        elif name is not None:
            call.name = name

        arguments_delta = "" if arguments is None else str(arguments)
        if arguments_delta:
            call.arg_chunks.append(arguments_delta)
            events.append(create_function_call_arguments_delta_event(call.item_id, call.output_index, arguments_delta))
        return events

    def _ensure_reasoning_item(self) -> tuple[str, list[str]]:
        if self._reasoning_item_id is not None:
            return self._reasoning_item_id, []
        self._reasoning_item_id = f"rs_{uuid.uuid4().hex}"
        self._reasoning_output_index = self._allocate_output_index()
        in_progress_item = {
            "id": self._reasoning_item_id,
            "type": "reasoning",
            "status": "in_progress",
            "summary": [],
        }
        part_template = {"type": "summary_text", "text": ""}
        return self._reasoning_item_id, [
            create_output_item_added_event(self._reasoning_output_index, in_progress_item),
            create_reasoning_summary_part_added_event(
                self._reasoning_item_id, self._reasoning_output_index, 0, part_template
            ),
        ]

    def _finalize_reasoning(self) -> list[str]:
        if self._reasoning_item_id is None:
            return []
        full_text = "".join(self._reasoning_parts)
        final_item = _reasoning_item(self._reasoning_item_id, full_text, "completed")
        self._final_output.append(final_item)
        index = self._reasoning_output_index
        events = [
            create_reasoning_summary_text_done_event(self._reasoning_item_id, index, 0, full_text),
            create_reasoning_summary_part_done_event(self._reasoning_item_id, index, 0, final_item["summary"][0]),
            create_output_item_done_event(index, final_item),
        ]
        self._reasoning_item_id = None
        self._reasoning_parts = []
        return events

    def _ensure_text_item(self) -> tuple[str, list[str]]:
        if self._text_item_id is not None:
            return self._text_item_id, []
        self._text_item_id = f"msg_{uuid.uuid4().hex}"
        self._text_output_index = self._allocate_output_index()
        in_progress_item = {
            "id": self._text_item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        part_template = {"type": "output_text", "text": "", "annotations": []}
        return self._text_item_id, [
            create_output_item_added_event(self._text_output_index, in_progress_item),
            create_content_part_added_event(
                self._text_item_id, self._text_output_index, self._content_index, part_template
            ),
        ]

    def _finalize_text(self) -> list[str]:
        if self._text_item_id is None:
            return []
        full_text = "".join(self._text_parts)
        final_item = _message_item(self._text_item_id, full_text, "completed")
        self._final_output.append(final_item)
        index = self._text_output_index
        events = [
            create_output_text_done_event(self._text_item_id, index, self._content_index, full_text),
            create_content_part_done_event(self._text_item_id, index, self._content_index, final_item["content"][0]),
            create_output_item_done_event(index, final_item),
        ]
        self._text_item_id = None
        self._text_parts = []
        return events

    def _finalize_function_calls(self) -> list[str]:
        events: list[str] = []
        for call in self._open_calls:
            final_item = _function_call_item(call.item_id, call.call_id, call.name, call.arguments, "completed")
            self._final_output.append(final_item)
            events.append(
                create_function_call_arguments_done_event(call.item_id, call.output_index, call.arguments, call.name)
            )
            events.append(create_output_item_done_event(call.output_index, final_item))
        self._open_calls = []
        return events


# ---------------------------------------------------------------------------
# Public streaming wrappers
# ---------------------------------------------------------------------------


def create_responses_streaming_response(
    result: Generator[Any, None, None],
    resp_id: str,
    model_name: str,
    chunk_mapper: ChunkMapper = default_chunk_mapper,
) -> StreamingResponse:
    """Wrap a sync generator and emit OpenAI Responses API named events."""

    def stream_events() -> Generator[str, None, None]:
        state = _ResponseStreamState(resp_id, model_name, chunk_mapper)
        yield from state.number(state.start())
        try:
            for chunk in result:
                yield from state.number(state.process_chunk(chunk))
                if state.done:
                    return
        except Exception:
            logger.exception("Responses stream %s failed", resp_id)
            yield from state.fail()
            return
        yield from state.number(state.finalize())

    return StreamingResponse(stream_events(), media_type="text/event-stream")


def create_async_responses_streaming_response(
    result: AsyncGenerator[Any, None],
    resp_id: str,
    model_name: str,
    chunk_mapper: ChunkMapper = default_chunk_mapper,
) -> StreamingResponse:
    """Wrap an async generator and emit OpenAI Responses API named events."""

    async def stream_events_async() -> AsyncGenerator[str, None]:
        state = _ResponseStreamState(resp_id, model_name, chunk_mapper)
        for event in state.number(state.start()):
            yield event
        try:
            async for chunk in result:
                for event in state.number(state.process_chunk(chunk)):
                    yield event
                if state.done:
                    return
        except Exception:
            logger.exception("Responses stream %s failed", resp_id)
            for event in state.fail():
                yield event
            return
        for event in state.number(state.finalize()):
            yield event

    return StreamingResponse(stream_events_async(), media_type="text/event-stream")


__all__ = [
    "create_async_responses_streaming_response",
    "create_function_call_arguments_delta_event",
    "create_function_call_arguments_done_event",
    "create_output_item_added_event",
    "create_output_item_done_event",
    "create_output_text_delta_event",
    "create_output_text_done_event",
    "create_reasoning_summary_part_added_event",
    "create_reasoning_summary_part_done_event",
    "create_reasoning_summary_text_delta_event",
    "create_reasoning_summary_text_done_event",
    "create_response_completed_event",
    "create_response_created_event",
    "create_response_failed_event",
    "create_response_in_progress_event",
    "create_responses_streaming_response",
    "format_named_sse_event",
    "response_from_text",
]
