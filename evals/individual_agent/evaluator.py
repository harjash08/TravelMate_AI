import os
import json
from dotenv import load_dotenv
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)

import logging
from core.mesh_config import model
from deepeval.test_case import (
    LLMTestCase,
    LLMTestCaseParams,
)
load_dotenv()

from deepeval.models import OpenRouterModel

JUDGE_MODEL = OpenRouterModel(
    model="openrouter/free",
    api_key=os.getenv("OPEN_AI_API_KEY"),
    temperature=0
)

logger = logging.getLogger(__name__)

def hotel_evaluator(run, example):

    inputs = example.inputs or {}
    expected_outputs = example.outputs or {}
    actual_outputs = run.outputs or {}

    question = inputs.get("question", "")
    actual_answer = actual_outputs.get("answer", "")

    expected_answer = expected_outputs.get(
        "expected_answer", ""
    )

    expected_criteria = expected_outputs.get(
        "expected_criteria", {}
    )

    tool_results = actual_outputs.get("tool_results", [])

    retrieval_context = [
        json.dumps(item, ensure_ascii=False, default=str)
        for item in tool_results
    ] if tool_results else None

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=expected_answer,
        retrieval_context=retrieval_context
    )

    feedback = []

    def evaluate_metric(key, metric, test_case):

        try:
            metric.measure(test_case)

            score = float(metric.score)

            if not 0 <= score <= 1:
                raise ValueError(
                    f"Invalid score returned: {score}"
                )

            feedback.append({
                "key": key,
                "score": score,
                "comment": str(metric.reason or "")
            })

            logger.info(
                "%s score: %.2f", key, score
            )

        except Exception as exc:

            logger.exception(
                "Metric %s failed: %s", key, exc
            )

            feedback.append({
                "key": key,
                "value": "error",
                "comment": (
                    f"{type(exc).__name__}: {str(exc)}"
                )
            })

    # 1. Answer Relevancy

    evaluate_metric(
        "answer_relevancy",
        AnswerRelevancyMetric(
            threshold=0.7,
            model=JUDGE_MODEL,
            include_reason=True
        ),
        test_case
    )

    # 2. Faithfulness

    if retrieval_context:

        evaluate_metric(
            "faithfulness",
            FaithfulnessMetric(
                threshold=0.7,
                model=JUDGE_MODEL,
                include_reason=True
            ),
            test_case
        )

    else:

        feedback.append({
            "key": "faithfulness",
            "value": "not_evaluated",
            "comment": "No tool results were returned."
        })

    # 3. Correctness

    evaluate_metric(
        "correctness",
        GEval(
            name="Hotel Agent Correctness",
            criteria=(
                "Evaluate whether the hotel agent correctly "
                "fulfilled the user's request. Compare the "
                "actual answer with the expected answer. "
                "Accept semantically equivalent wording. "
                "Penalize missing requirements, incorrect "
                "information and unsupported claims. "
                "A correctly reported zero-match result is "
                "acceptable when tool data does not confirm "
                "any matching hotels."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            threshold=0.7,
            model=JUDGE_MODEL,

        ),
        test_case
    )

    # 4. Constraint Satisfaction

    constraint_test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=json.dumps(
            expected_criteria,
            ensure_ascii=False
        )
    )

    evaluate_metric(
        "constraint_satisfaction",
        GEval(
            name="Hotel Constraint Satisfaction",
            criteria=(
                "Evaluate whether the hotel agent respected "
                "all applicable requirements in the expected "
                "criteria. Check location, dates, budget, "
                "amenities, guest count and tool usage. "
                "Penalize unsupported claims and violations. "
                "Do not penalize the agent for reporting "
                "unconfirmed amenities when tool data is missing. "
                "Finding zero verified matches is acceptable."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            threshold=0.7,
            model=JUDGE_MODEL,
           
        ),
        constraint_test_case
    )
    print("Feedback: ",feedback)
    return feedback
