from typing import Any
from uuid import uuid4
from dataclasses import dataclass


@dataclass
class TravelContext:
    user_id: int


def create_trajectory_target(graph):

    TRACKED_NODES = {
        "load_memory",
        "is_memory_required",
        "text_extraction",
        "save_memory",
        "resolve_conversation",
        "orchestrator",
        "generator",
        "verification_node",
    }

    AGENT_NAMES = {
        "hotel",
        "hotel_booking",
        "transport",
        "sightseeing",
    }

    async def target(inputs: dict[str, Any]):

        context = TravelContext(user_id=999999)

        query = inputs["query"]

        conversation_context = inputs.get(
            "conversation_context", []
        )

        # ---------------------------------------
        # 1. Initialize graph state
        # ---------------------------------------

        initial_state = {
            "query": query,
            "available_agents": [],
            "agent_results": {},
            "retry_count": 0,
            "selected_agents": [],
            "final_response": "",
            "is_valid": False,
            "verification_feedback": "",
        }

        config = {
            "configurable": {
                "thread_id": str(uuid4())
            },
            "metadata": {
                "evaluation_type": "trajectory"
            }
        }

        actual_trajectory = []

        captured_runs = set()

        final_result = {}

        # Current executing agent for tool ownership
        current_agent = None

        # ---------------------------------------
        # 2. Capture graph execution
        # ---------------------------------------

        async for event in graph.astream_events(
            initial_state,
            config=config,
            version="v2",
            context=context
        ):

            event_type = event.get("event")
            event_name = event.get("name")

            metadata = event.get("metadata", {})

            run_id = event.get("run_id")

            # -----------------------------------
            # Capture graph nodes
            # -----------------------------------

            if event_type == "on_chain_start":

                node_name = metadata.get(
                    "langgraph_node"
                )

                if (
                    node_name in TRACKED_NODES
                    and run_id not in captured_runs
                ):

                    actual_trajectory.append({
                        "type": "node",
                        "name": node_name
                    })

                    captured_runs.add(run_id)

            # -----------------------------------
            # Capture agent execution
            # -----------------------------------

            elif event_type == "on_custom_event":

                if event_name == "travel_agent_started":

                    agent_name = event.get(
                        "data", {}
                    ).get("agent_name")

                    if agent_name in AGENT_NAMES:

                        current_agent = agent_name

                        actual_trajectory.append({
                            "type": "agent",
                            "name": agent_name
                        })

            # -----------------------------------
            # Capture actual tool calls
            # -----------------------------------

            elif event_type == "on_tool_start":

                if run_id in captured_runs:
                    continue

                tool_args = event.get(
                    "data", {}
                ).get("input", {})

                tool_agent = metadata.get(
                    "travel_agent"
                )

                actual_trajectory.append({
                    "type": "tool",
                    "name": event_name,
                    "args": tool_args,
                    "agent": tool_agent
                })

                captured_runs.add(run_id)

            # -----------------------------------
            # Capture final graph output
            # -----------------------------------

            elif event_type == "on_chain_end":

                if metadata.get("langgraph_node") is None:

                    output = event.get(
                        "data", {}
                    ).get("output")

                    if isinstance(output, dict):
                        final_result = output

        # ---------------------------------------
        # 3. Return results
        # ---------------------------------------

        return {
            "query": query,

            "conversation_context": conversation_context,

            "selected_agents": final_result.get(
                "selected_agents", []
            ),

            "final_response": final_result.get(
                "final_response", ""
            ),

            "agent_results": final_result.get(
                "agent_results", {}
            ),

            "retry_count": final_result.get(
                "retry_count", 0
            ),

            "trajectory": actual_trajectory,

            "tool_names": [
                step["name"]
                for step in actual_trajectory
                if step["type"] == "tool"
            ]
        }

    return target