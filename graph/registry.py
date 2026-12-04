from agents.agent_factory import (
    create_hotel_agent,
    create_transport_agent,
    create_sightseeing_agent
)


async def create_travel_agents():

    hotel_agent = await create_hotel_agent()
    transport_agent = await create_transport_agent()
    sightseeing_agent = await create_sightseeing_agent()

    travel_agents = {
        "hotel": hotel_agent["hotel_search"],
        "hotel_booking": hotel_agent["hotel_booking"],
        "transport": transport_agent,
        "sightseeing": sightseeing_agent,
    }

    return travel_agents