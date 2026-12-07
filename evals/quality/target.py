from typing import Any
from uuid import uuid4


def serialize_output(value: Any) -> Any:
    """Convert tool outputs into JSON-serializable values."""

    if hasattr(value, "model_dump"):
        return value.model_dump()

    if hasattr(value, "content"):
        return value.content

    if isinstance(value, dict):
        return {
            key: serialize_output(val)
            for key, val in value.items()
        }

    if isinstance(value, list):
        return [serialize_output(item) for item in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def create_answer_quality_target(graph, runtime_context=None):

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:

        query = inputs["query"]

        conversation_context = inputs.get(
            "conversation_context", []
        )

        thread_id = str(uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        initial_state = {
            "query": query,
            "conversation_context": conversation_context,
            "available_agents": [
                "hotel",
                "hotel_booking",
                "transport",
                "sightseeing",
            ],
        }

        tool_results = []
        final_state = {}

        stream_kwargs = {
            "config": config,
            "version": "v2"
        }

        if runtime_context is not None:
            stream_kwargs["context"] = runtime_context

        async for event in graph.astream_events(
            initial_state,
            **stream_kwargs
        ):

            event_type = event.get("event")

            # Capture actual MCP tool results
            if event_type == "on_tool_end":

                tool_name = event.get("name")

                tool_output = event.get(
                    "data", {}
                ).get("output")

                tool_results.append({
                    "tool_name": tool_name,
                    "result": serialize_output(tool_output)
                })

            # Capture final graph state
            elif event_type == "on_chain_end":

                output = event.get(
                    "data", {}
                ).get("output")

                if isinstance(output, dict):

                    if "final_response" in output:
                        final_state = output

        final_answer = final_state.get(
            "final_response", ""
        )

        if not final_answer:
            raise ValueError(
                "TravelMate did not produce a final_response."
            )

        return {
            "final_answer": final_answer,
            "tool_results": tool_results
        }

    return target