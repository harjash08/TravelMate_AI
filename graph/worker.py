# from graph.state import WorkerTask
# from core.logger import get_logger, track_execution
# logger = get_logger(__name__)


# @track_execution
# def create_worker_node(travel_agents):
#     logger.info("Worker execution started")
#     async def worker_node(task: WorkerTask):
#         logger.info("Worker execution started")

#         agent_name = task["agent_name"]
#         query = task["query"]
#         context = task["conversation_context"]

#         agent = travel_agents.get(agent_name)

#         if agent is None:
#             raise ValueError(f"Unknown agent: {agent_name}")

#         result = await agent.ainvoke({
#     "messages": [
#         {
#             "role": "user",
#             "content": f"""
# CURRENT USER REQUEST:
# {query}

# RELEVANT CONVERSATION CONTEXT:
# {context}

# Use the context only when it is relevant to the current request.
# Do not ask for information that is already available in the context.
# Do not invent missing information.
#             """
#         }
#     ]
# })
#         agent_response = result["messages"][-1].content

#         print("Agent:", agent_name)
#         print("Response length:", len(agent_response))
#         print("Worker Response:", agent_response)
        
#         return {
#             "agent_results": {
#                 agent_name: result["messages"][-1].content
#             }
#         }

#     return worker_node



# # PREVIOUS CONVERSATION CONTEXT:
# #             {context}

# #             INSTRUCTIONS:
# #             1. Prioritize the CURRENT USER REQUEST.
# #             2. Previous context is only for resolving missing information.
# #             3. Never use previous destination, dates, occupancy,
# #                or room preferences when the current request
# #                explicitly provides different values.
# #             4. If required information is missing and cannot
# #                safely be reused, ask the user.

from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from graph.state import WorkerTask
from core.logger import get_logger, track_execution
logger = get_logger(__name__)


@track_execution
def create_worker_node(travel_agents):

    async def worker_node(
        task: WorkerTask,
        config: RunnableConfig
    ):

        agent_name = task["agent_name"]
        query = task["query"]
        context = task["conversation_context"]

        agent = travel_agents.get(agent_name)

        if agent is None:
            raise ValueError(f"Unknown agent: {agent_name}")

        # Explicitly identify which agent is executing
        await adispatch_custom_event(
            "travel_agent_started",
            {"agent_name": agent_name},
            config=config
        )

        result = await agent.ainvoke(
            {
                "messages": [{
                    "role": "user",
                    "content": f"""
CURRENT USER REQUEST:
{query}

RELEVANT CONVERSATION CONTEXT:
{context}

Use the context only when relevant to the current request.
Do not ask for information already available.
Do not invent missing information.
"""
                }]
            },
            config={
                "metadata": {
                    "travel_agent": agent_name
                }
            }
        )

        agent_response = result["messages"][-1].content

        return {
            "agent_results": {
                agent_name: agent_response
            }
        }

    return worker_node