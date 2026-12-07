
from typing import Any


def trajectory_evaluator(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Evaluate TravelMate execution trajectories.

    Metrics:
    - Trajectory Precision
    - Trajectory Recall
    - Trajectory F1
    - Agent Compliance
    - Argument Correctness
    - Forbidden Tool Violations
    """

    expected_trajectory = reference_outputs.get(
        "expected_trajectory", []
    )

    expected_agents = reference_outputs.get(
        "expected_agents", []
    )

    forbidden_tools = reference_outputs.get(
        "forbidden_tools", []
    )

    actual_trajectory = outputs.get(
        "trajectory", []
    )

    # ------------------------------------------------
    # 1. Helper: Match individual trajectory steps
    # ------------------------------------------------

    def match_step(expected, actual):

        if expected.get("type") != actual.get("type"):
            return False

        if expected.get("name") != actual.get("name"):
            return False

        # Check expected tool argument constraints
        constraints = expected.get(
            "args_constraints", {}
        )

        actual_args = actual.get("args", {})

        for key, expected_value in constraints.items():

            # "~" means case-insensitive substring matching
            if key.endswith("~"):

                actual_key = key[:-1]

                actual_value = actual_args.get(
                    actual_key
                )

                if actual_value is None:
                    return False

                if str(expected_value).lower() not in str(
                    actual_value
                ).lower():
                    return False

            else:

                if actual_args.get(key) != expected_value:
                    return False

        return True

    # ------------------------------------------------
    # 2. Match sequential and parallel trajectories
    # ------------------------------------------------

    matched_steps = 0
    expected_steps_count = 0
    used_actual_indices = set()

    def match_sequence(expected_steps, start_index=0):

        global_matched = 0
        cursor = start_index

        for expected_step in expected_steps:

            # Handle parallel branches
            if expected_step.get("type") == "parallel":

                branches = expected_step.get(
                    "branches", {}
                )

                branch_matches = 0
                branch_max_index = cursor - 1

                for branch_steps in branches.values():

                    branch_cursor = cursor

                    for branch_step in branch_steps:

                        found = False

                        for index in range(branch_cursor, len(actual_trajectory)):

                            if index in used_actual_indices:
                                continue

                            if match_step(
                                branch_step,
                                actual_trajectory[index]
                            ):

                                used_actual_indices.add(index)
                                branch_matches += 1
                                branch_cursor = index + 1
                                branch_max_index = max(
                                    branch_max_index,
                                    index
                                )

                                found = True
                                break

                        if not found:
                            break

                global_matched += branch_matches

                if branch_max_index >= cursor:
                    cursor = branch_max_index + 1

                continue

            expected_steps_count_local = 1

            found = False

            for index in range(cursor, len(actual_trajectory)):

                if index in used_actual_indices:
                    continue

                if match_step(
                    expected_step,
                    actual_trajectory[index]
                ):

                    used_actual_indices.add(index)
                    global_matched += expected_steps_count_local

                    cursor = index + 1
                    found = True
                    break

            if not found:
                continue

        return global_matched

    # Count expected steps, including parallel branches
    def count_expected(steps):

        count = 0

        for step in steps:

            if step.get("type") == "parallel":

                for branch in step.get(
                    "branches", {}
                ).values():

                    count += count_expected(branch)

            else:
                count += 1

        return count

    expected_steps_count = count_expected(
        expected_trajectory
    )

    matched_steps = match_sequence(
        expected_trajectory
    )

    # ------------------------------------------------
    # 3. Trajectory Precision, Recall and F1
    # ------------------------------------------------

    actual_steps_count = len(actual_trajectory)

    precision = (
        matched_steps / actual_steps_count
        if actual_steps_count > 0
        else 0.0
    )

    recall = (
        matched_steps / expected_steps_count
        if expected_steps_count > 0
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    # ------------------------------------------------
    # 4. Agent Compliance
    # ------------------------------------------------

    actual_agents = {
        step.get("name")
        for step in actual_trajectory
        if step.get("type") == "agent"
    }

    expected_agent_set = set(expected_agents)

    if expected_agent_set:

        matched_agents = (
            expected_agent_set & actual_agents
        )

        agent_compliance = (
            len(matched_agents) / len(expected_agent_set)
        )

    else:

        # No agent should execute for these scenarios
        agent_compliance = (
            1.0 if not actual_agents else 0.0
        )

    # ------------------------------------------------
    # 5. Argument Correctness
    # ------------------------------------------------

    expected_tool_steps = []

    def collect_expected_tools(steps):

        for step in steps:

            if step.get("type") == "parallel":

                for branch in step.get(
                    "branches", {}
                ).values():

                    collect_expected_tools(branch)

            elif step.get("type") == "tool":

                expected_tool_steps.append(step)

    collect_expected_tools(expected_trajectory)

    actual_tool_steps = [
        step for step in actual_trajectory
        if step.get("type") == "tool"
    ]

    argument_matches = 0
    argument_checks = 0

    for expected_tool in expected_tool_steps:

        constraints = expected_tool.get(
            "args_constraints", {}
        )

        if not constraints:
            continue

        argument_checks += 1

        matching_tools = [
            tool for tool in actual_tool_steps
            if match_step(expected_tool, tool)
        ]

        if matching_tools:
            argument_matches += 1

    argument_correctness = (
        argument_matches / argument_checks
        if argument_checks > 0
        else 1.0
    )

    # ------------------------------------------------
    # 6. Forbidden Tool Violations
    # ------------------------------------------------

    actual_tool_names = {
        step.get("name")
        for step in actual_tool_steps
    }

    violated_tools = (
        set(forbidden_tools) & actual_tool_names
    )

    forbidden_tool_compliance = (
        1.0 if not violated_tools else 0.0
    )

    # ------------------------------------------------
    # 7. Return LangSmith evaluation results
    # ------------------------------------------------

    return [

        {
            "key": "trajectory_precision",
            "score": precision,
            "comment": (
                f"{matched_steps}/{actual_steps_count} "
                "actual steps matched expected steps."
            )
        },

        {
            "key": "trajectory_recall",
            "score": recall,
            "comment": (
                f"{matched_steps}/{expected_steps_count} "
                "expected steps matched."
            )
        },

        {
            "key": "trajectory_f1",
            "score": f1_score,
            "comment": "Harmonic mean of precision and recall."
        },

        {
            "key": "agent_compliance",
            "score": agent_compliance,
            "comment": (
                f"Expected agents: {sorted(expected_agent_set)}. "
                f"Actual agents: {sorted(actual_agents)}."
            )
        },

        {
            "key": "argument_correctness",
            "score": argument_correctness,
            "comment": (
                f"{argument_matches}/{argument_checks} "
                "tool argument constraints satisfied."
            )
        },

        {
            "key": "forbidden_tool_compliance",
            "score": forbidden_tool_compliance,
            "comment": (
                f"Forbidden tools called: {sorted(violated_tools)}"
            )
        }

    ]