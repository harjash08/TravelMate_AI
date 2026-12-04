from langsmith import Client
from graph.registry import create_travel_agents
from evals.individual_agent.target import create_hotel_target
from evals.individual_agent.evaluator import hotel_evaluator
import asyncio

client = Client()
DATASET_NAME = "agent_golden_dataset"

async def main():
    travel_agents=await create_travel_agents()
    hotel_target = create_hotel_target(travel_agents)
    results = await client.aevaluate(
        hotel_target,
        data=DATASET_NAME,
        evaluators=[hotel_evaluator],
        experiment_prefix="hotel-agent-evaluation-v1",
        description="Hotel Search Agent evaluation using DeepEval metrics",
        max_concurrency=0
    )

    print("\nRouting evaluation completed!")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())