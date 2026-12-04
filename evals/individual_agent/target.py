
def create_hotel_target(
    travel_agents: dict,
    hotel_agent_name: str = "hotel"
):

    async def hotel_target(inputs: dict) -> dict:

        question = inputs["question"]

        agent = travel_agents.get(hotel_agent_name)

        if agent is None:
            raise ValueError(
                f"Hotel agent '{hotel_agent_name}' not found. "
                f"Available: {list(travel_agents.keys())}"
            )

        result = await agent.ainvoke({
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        })

        messages = result.get("messages", [])

        if not messages:
            raise RuntimeError(
                "Hotel agent returned no messages"
            )

        actual_tool_calls = []
        tool_results = []

        for message in messages:

            # Capture tool calls
            for tool_call in (
                getattr(message, "tool_calls", []) or []
            ):
                actual_tool_calls.append({
                    "name": tool_call.get("name"),
                    "args": tool_call.get("args", {})
                })

            # Capture actual tool responses
            if getattr(message, "type", None) == "tool":
                tool_results.append({
                    "tool_name": getattr(message, "name", None),
                    "content": message.content
                })

        # Find final AI response
        final_answer = next(
            (
                message.content
                for message in reversed(messages)
                if getattr(message, "type", None) == "ai"
                and not getattr(message, "tool_calls", [])
            ),
            ""
        )

        return {
            "answer": final_answer,
            "tool_calls": actual_tool_calls,
            "tool_results": tool_results
        }

    return hotel_target
