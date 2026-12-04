from graph.state import TravelState, OrchestratorDecision
from graph.prompt import ORCHESTRATOR_PROMPT

from core.mesh_config import model
from core.logger import get_logger, track_execution


logger = get_logger(__name__)

orchestrator_llm = model.with_structured_output(
    OrchestratorDecision
)

@track_execution
async def orchestrator_node(state: TravelState):

    logger.info("Orchestrator execution started")

    logger.info("Available agents: %s", state["available_agents"])
    logger.info("User query: %s", state["query"])
    logger.info("Resolved query: %s", state.get("resolved_query"))
    logger.info("Conversation context: %s", state.get("context", {}))

    prompt = ORCHESTRATOR_PROMPT.invoke({

        # Original latest user query
        "query": state["query"],

        # Resolver output
        "resolved_query": state.get("resolved_query", state["query"]),
        "context": state.get("context", {}),

        "available_agents": state["available_agents"],

        "verification_feedback": state.get(
            "verification_feedback", ""
        )
    })

    decision = await orchestrator_llm.ainvoke(prompt)

    selected_agents = decision.selected_agents

    logger.info("Selected agents: %s", selected_agents)

    if selected_agents:

        return {
            "selected_agents": selected_agents,
            "agent_results": {}
        }

    return {
        "selected_agents": []
    }