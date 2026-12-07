import os
import json
import asyncio

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    GEval
)
from deepeval.test_case import (
    LLMTestCase,
    LLMTestCaseParams
)

load_dotenv()


# --------------------------------------------------
# 1. Groq Evaluation Model
# --------------------------------------------------

class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatOpenAI(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=0
        )

    def load_model(self):
        return self.model

    def get_model_name(self):
        return "Groq GPT OSS 120B"

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content


from deepeval.models import OpenRouterModel

judge = OpenRouterModel(
    model="openrouter/free",
    api_key=os.getenv("OPEN_AI_API_KEY"),
    temperature=0
)

# --------------------------------------------------
# 2. Metric Definitions
# --------------------------------------------------

faithfulness_metric = FaithfulnessMetric(
    threshold=0.7,
    model=judge,
    include_reason=True
)

relevancy_metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge,
    include_reason=True
)

correctness_metric = GEval(
    name="Correctness",
    criteria="""
    Evaluate whether the generated answer contains factually
    accurate information according to the expected facts.

    Check:
    1. Whether important facts are correct.
    2. Whether numerical values and dates are correct.
    3. Whether the answer satisfies the user's requirements.
    4. Whether unsupported or incorrect claims are present.

    Do not require exact wording.
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT
    ],
    model=judge,
    threshold=0.7,
    
)

completeness_metric = GEval(
    name="Completeness",
    criteria="""
    Evaluate whether the generated answer covers all the
    required points specified in the reference output.

    Give credit for covering each required point.
    Penalize missing important information.

    Do not penalize differences in wording or formatting.
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT
    ],
    model=judge,
    threshold=0.7,
)

coherence_metric = GEval(
    name="Coherence",
    criteria="""
    Evaluate the logical consistency and clarity of the
    generated answer.

    Check:
    1. Logical consistency.
    2. Contradictory statements.
    3. Clear organization.
    4. Understandable explanations.
    5. Consistent information throughout the answer.

    Do not judge factual correctness here.
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT
    ],
    model=judge,
    threshold=0.7,
)


# --------------------------------------------------
# 3. Common Evaluation Function
# --------------------------------------------------

async def run_metric(metric, test_case, key):

    await asyncio.to_thread(
        metric.measure,
        test_case
    )

    return {
        "key": key,
        "score": float(metric.score),
        "comment": metric.reason or ""
    }


# --------------------------------------------------
# 4. Faithfulness Evaluator
# --------------------------------------------------

async def faithfulness_evaluator(
    inputs,
    outputs,
    reference_outputs
):

    tool_results = outputs.get("tool_results", [])

    if not tool_results:

        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "No tool evidence was captured; faithfulness could not be verified."
        }

    test_case = LLMTestCase(
        input=inputs["query"],
        actual_output=outputs["final_answer"],
        retrieval_context=[
            json.dumps(tool_results, ensure_ascii=False)
        ]
    )

    return await run_metric(
        faithfulness_metric,
        test_case,
        "faithfulness"
    )


# --------------------------------------------------
# 5. Relevancy Evaluator
# --------------------------------------------------

async def relevancy_evaluator(
    inputs,
    outputs,
    reference_outputs
):

    test_case = LLMTestCase(
        input=inputs["query"],
        actual_output=outputs["final_answer"]
    )

    return await run_metric(
        relevancy_metric,
        test_case,
        "answer_relevancy"
    )


# --------------------------------------------------
# 6. Correctness Evaluator
# --------------------------------------------------

async def correctness_evaluator(
    inputs,
    outputs,
    reference_outputs
):

    expected_facts = reference_outputs.get(
        "expected_facts", []
    )

    constraints = reference_outputs.get(
        "constraints", []
    )

    expected_output = {
        "expected_facts": expected_facts,
        "constraints": constraints
    }

    test_case = LLMTestCase(
        input=inputs["query"],
        actual_output=outputs["final_answer"],
        expected_output=json.dumps(
            expected_output,
            ensure_ascii=False
        )
    )

    return await run_metric(
        correctness_metric,
        test_case,
        "correctness"
    )


# --------------------------------------------------
# 7. Completeness Evaluator
# --------------------------------------------------

async def completeness_evaluator(
    inputs,
    outputs,
    reference_outputs
):

    required_points = reference_outputs.get(
        "required_points", []
    )

    test_case = LLMTestCase(
        input=inputs["query"],
        actual_output=outputs["final_answer"],
        expected_output=json.dumps(
            required_points,
            ensure_ascii=False
        )
    )

    return await run_metric(
        completeness_metric,
        test_case,
        "completeness"
    )


# --------------------------------------------------
# 8. Coherence Evaluator
# --------------------------------------------------

async def coherence_evaluator(
    inputs,
    outputs,
    reference_outputs
):

    test_case = LLMTestCase(
        input=inputs["query"],
        actual_output=outputs["final_answer"]
    )

    return await run_metric(
        coherence_metric,
        test_case,
        "coherence"
    )


# --------------------------------------------------
# 9. Export Evaluators
# --------------------------------------------------

ANSWER_QUALITY_EVALUATORS = [
    faithfulness_evaluator,
    relevancy_evaluator,
    correctness_evaluator,
    completeness_evaluator,
    coherence_evaluator
]