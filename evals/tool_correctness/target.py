from typing import Any

from langchain_core.messages import AIMessage, ToolMessage


AGENT_REGISTRY = {
    "hotel": "hotel",
    "hotel_booking":"hotel_booking",
    "transport": "transport",
    "sightseeing": "sightseeing",
}


def extract_agent_result(result: dict[str, Any]) -> dict[str, Any]:

    messages = result.get("messages", [])

    answer = ""
    tool_calls = []
    tool_results = []

    for message in messages:

        # ---------------------------------
        # 1. Extract AI tool calls
        # ---------------------------------

        if isinstance(message, AIMessage):

            if message.tool_calls:

                for tool_call in message.tool_calls:

                    tool_calls.append({
                        "name": tool_call.get("name"),
                        "args": tool_call.get("args", {}),
                        "id": tool_call.get("id"),
                    })

            # Capture final AI response
            if message.content:
                answer = message.content

        # ---------------------------------
        # 2. Extract tool execution results
        # ---------------------------------

        elif isinstance(message, ToolMessage):

            tool_results.append({
                "tool_name": message.name,
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            })

    return {
        "answer": answer,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
    }


def create_tool_correctness_target(travel_agents):

    async def tool_correctness_target(inputs: dict):

        

        question = inputs.get("question")
        agents_to_run = inputs.get("agents_to_run", [])

        if not question:
            raise ValueError("Missing question in dataset inputs.")

        if not agents_to_run:
            raise ValueError("Missing agents_to_run in dataset inputs.")

        agent_outputs = {}

        all_tool_calls = []
        all_tool_results = []

        # ---------------------------------
        # Execute required agents
        # ---------------------------------

        for agent_name in agents_to_run:

            if agent_name not in AGENT_REGISTRY:
                raise ValueError(
                    f"Unknown agent: {agent_name}"
                )

            registry_key = AGENT_REGISTRY[agent_name]

            agent = travel_agents.get(registry_key)

            if agent is None:
                raise ValueError(
                    f"Agent '{registry_key}' not found "
                    f"in travel_agents registry."
                )

            # ---------------------------------
            # Invoke agent
            # ---------------------------------

            result = await agent.ainvoke({
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            })

            # ---------------------------------
            # Extract execution information
            # ---------------------------------

            extracted = extract_agent_result(result)

            agent_outputs[agent_name] = extracted

            for call in extracted["tool_calls"]:

                all_tool_calls.append({
                    "agent": agent_name,
                    **call,
                })

            for tool_result in extracted["tool_results"]:

                all_tool_results.append({
                    "agent": agent_name,
                    **tool_result,
                })

        # ---------------------------------
        # Return structured output
        # ---------------------------------

        return {
            "question": question,

            "agent_outputs": agent_outputs,

            "tool_calls": all_tool_calls,

            "tool_results": all_tool_results,
        }

    return tool_correctness_target