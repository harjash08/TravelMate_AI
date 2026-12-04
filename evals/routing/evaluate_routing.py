import asyncio

from dotenv import load_dotenv
from langsmith import Client
from evals.routing.evaluator import (
    routing_accuracy,
    routing_precision,
    routing_recall,
    routing_f1
)
from evals.routing.target import routing_target



load_dotenv()

client = Client()

DATASET_NAME = "routing_golden"


async def main():

    print("Starting routing evaluation...")

    results = await client.aevaluate(
        routing_target,  # Pass target positionally
        data=DATASET_NAME,
        evaluators=[
        routing_accuracy,
        routing_precision,
        routing_recall,
        routing_f1
    ],
        experiment_prefix="travel-agent-routing-v1",
        description="Evaluating multi-agent routing accuracy",
        max_concurrency=0
    )

    print("\nRouting evaluation completed!")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())