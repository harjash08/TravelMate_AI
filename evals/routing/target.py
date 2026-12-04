from graph.orchestrator import orchestrator_node


AVAILABLE_AGENTS = [
    "hotel",
    "hotel_booking",
    "transport",
    "sightseeing"
]


async def routing_target(inputs: dict) -> dict:

    question = inputs["question"]

    initial_state = {
        "query": question,
        "available_agents": AVAILABLE_AGENTS,
        "agent_results": {},
        "verification_feedback": ""
    }

    # Execute your existing orchestrator
    result = await orchestrator_node(initial_state)

    # Return the predicted agents
    return {
        "selected_agents": result.get("selected_agents", [])
    }