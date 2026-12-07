import asyncio

from langsmith import Client

from main import app

from evals.quality.target import (
    create_answer_quality_target
)

from evals.quality.evaluate import (
    ANSWER_QUALITY_EVALUATORS
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_NAME = "travel-agent-answer-quality-dataset"

EXPERIMENT_PREFIX = "travel-agent-answer-quality-v1"


# --------------------------------------------------
# Evaluation Runner
# --------------------------------------------------

async def run_evaluation():

    print("\nInitializing TravelMate...\n")

    # Reuse actual application initialization.
    async with app.router.lifespan_context(app):

        graph = app.state.travel_graph

        print("TravelMate graph initialized successfully.")

        # Dedicated evaluation user.
        # Use an isolated user ID for evaluation memory.
        from dataclasses import dataclass

        @dataclass
        class TravelContext:
            user_id: int

        runtime_context = TravelContext(
            user_id=999999
        )

        # Create target
        target = create_answer_quality_target(
            graph,
            runtime_context=runtime_context
        )

        # LangSmith client
        client = Client()

        print("\nStarting Answer Quality Evaluation...\n")

        results = await client.aevaluate(
            target,
            data=DATASET_NAME,
            evaluators=ANSWER_QUALITY_EVALUATORS,
            experiment_prefix=EXPERIMENT_PREFIX,
            max_concurrency=1
        )

        print("\nEvaluation completed successfully!")

        print(
            f"\nView results in LangSmith:"
            f"\n{results}"
        )


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":

    import sys
    import selectors

    if sys.platform == "win32":

        asyncio.run(
            run_evaluation(),
            loop_factory=lambda: asyncio.SelectorEventLoop(
                selectors.SelectSelector()
            )
        )

    else:
        asyncio.run(run_evaluation())