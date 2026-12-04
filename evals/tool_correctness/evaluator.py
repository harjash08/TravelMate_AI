import logging
import os

from dotenv import load_dotenv

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.models import OpenRouterModel

load_dotenv()

logger = logging.getLogger(__name__)


JUDGE_MODEL = OpenRouterModel(
    model="openrouter/free",
    api_key=os.getenv("OPEN_AI_API_KEY"),
    temperature=0
)


def tool_correctness_evaluator(run, example):

    # ---------------------------------------
    # 1. Extract LangSmith data
    # ---------------------------------------

    inputs = example.inputs or {}
    expected_outputs = example.outputs or {}
    actual_outputs = run.outputs or {}

    question = inputs.get("question", "")

    actual_tool_calls = actual_outputs.get(
        "tool_calls", []
    )

    expected_tools = expected_outputs.get(
        "expected_tools", {}
    )

    # ---------------------------------------
    # 2. Extract expected tool names
    # ---------------------------------------

    expected_tool_names = {
        tool_name
        for agent_name, tool_names in expected_tools.items()
        for tool_name in tool_names
    }

    # ---------------------------------------
    # 3. Extract actual tool names
    # ---------------------------------------

    actual_tool_names = {
        call["name"]
        for call in actual_tool_calls
        if call.get("name")
    }

    # ---------------------------------------
    # 4. Compare expected and actual tools
    # ---------------------------------------

    correct_tools = expected_tool_names & actual_tool_names

    missing_tools = expected_tool_names - actual_tool_names

    unexpected_tools = actual_tool_names - expected_tool_names

    # ---------------------------------------
    # 5. Calculate Precision
    # ---------------------------------------

    precision = (
        len(correct_tools) / len(actual_tool_names)
        if actual_tool_names else 0.0
    )

    # ---------------------------------------
    # 6. Calculate Recall
    # ---------------------------------------

    recall = (
        len(correct_tools) / len(expected_tool_names)
        if expected_tool_names else 0.0
    )

    # ---------------------------------------
    # 7. Calculate F1 Score
    # ---------------------------------------

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # ---------------------------------------
    # 8. Return LangSmith feedback
    # ---------------------------------------

    return [

        {
            "key": "tool_precision",
            "score": precision,
            "comment": f"Unexpected tools: {list(unexpected_tools)}"
        },

        {
            "key": "tool_recall",
            "score": recall,
            "comment": f"Missing tools: {list(missing_tools)}"
        },

        {
            "key": "tool_correctness",
            "score": f1_score,
            "comment": (
                f"Expected tools: {list(expected_tool_names)} | "
                f"Actual tools: {list(actual_tool_names)} | "
                f"Correct tools: {list(correct_tools)} | "
                f"Missing tools: {list(missing_tools)} | "
                f"Unexpected tools: {list(unexpected_tools)}"
            )
        }
    ]