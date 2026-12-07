import asyncio
from langsmith import Client
import selectors
from main import app

from evals.trajectory.target import create_trajectory_target
from evals.trajectory.evaluator import trajectory_evaluator

client = Client()
DATASET_NAME = "travel-agent-trajectory-dataset"


async def main():

    async with app.router.lifespan_context(app):

        graph = app.state.travel_graph

        target = create_trajectory_target(graph)
        print(
    "Checkpointer pool stats:",
    app.state.checkpointer_pool.get_stats()
)
        results = await client.aevaluate(
            target,
            data=DATASET_NAME,
            evaluators=[trajectory_evaluator],
            experiment_prefix="trajectory-evaluation-v1",
            description="TravelMate trajectory evaluation",
            max_concurrency=1
        )

        print(
    "Checkpointer pool stats:",
    app.state.checkpointer_pool.get_stats()
)

        print("\nTrajectory evaluation completed!")
        print(results)


if __name__ == "__main__":
    asyncio.run(
        main(),
        loop_factory=lambda: asyncio.SelectorEventLoop(
            selectors.SelectSelector()
        )
    )