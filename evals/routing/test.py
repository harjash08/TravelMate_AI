import asyncio

from evals.routing.target import routing_target


async def main():

    result = await routing_target({
        "question": "I want to book a hotel in Goa"
    })

    print("Routing prediction:", result)


if __name__ == "__main__":
    asyncio.run(main())