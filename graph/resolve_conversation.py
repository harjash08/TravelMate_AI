from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from typing import Any
from graph.state import TravelState,ConversationResolution
from core.mesh_config import model

async def resolve_conversation(state: TravelState):

    current_query = state["query"]

    # Get conversation history from checkpointed state
    messages = state.get("messages", [])

    # Avoid passing the current query twice
    history = list(messages)

    if (
        history
        and isinstance(history[-1], HumanMessage)
        and history[-1].content == current_query
    ):
        history.pop()

    # Keep recent messages to control token usage
    history = history[-12:]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are the conversation resolver for TravelMate,
            an intelligent multi-agent travel assistant.

            Your job is to understand the user's latest query
            using relevant previous conversation history.

            TravelMate supports:
            - Hotel search
            - Hotel booking
            - Transport search
            - Sightseeing
            - Itinerary planning

            Follow these rules carefully:

            1. Always prioritize the latest user query.

            2. Resolve references such as:
               - there
               - that place
               - same destination
               - those dates
               - that hotel
               - what about trains?
               using relevant conversation history.

            3. If the user explicitly changes a detail,
               use the new detail instead of the previous one.

            4. If the user starts a completely new request,
               do not carry irrelevant information from previous requests.

            5. Preserve previous details only when they are
               relevant to the current request.

            6. Do not invent destinations, dates, preferences,
               booking details or other missing information.

            7. Generate a complete resolved_query that can be
               understood independently by the appropriate agent.

            8. Identify the current intent.

            9. Include only relevant information in context.

            10. If information is unavailable, do not guess.
                Leave it out of context.

            Return the structured output.
            """
        ),

        MessagesPlaceholder(variable_name="history"),

        (
            "human",
            "Latest user query:\n{current_query}"
        )
    ])

    # Use your existing LLM instance
    structured_llm = model.with_structured_output(
        ConversationResolution
    )

    chain = prompt | structured_llm

    result = await chain.ainvoke({
        "history": history,
        "current_query": current_query
    })

    return {
        "resolved_query": result.resolved_query,
        "intent": result.intent,
        "context": result.context
    }