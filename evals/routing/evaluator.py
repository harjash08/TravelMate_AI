def get_agent_sets(run, example):

    predicted_agents = set(
        run.outputs.get("selected_agents", [])
    )

    expected_agents = set(
        example.outputs.get("expected_agents", [])
    )

    return predicted_agents, expected_agents


# 1. Exact Match Accuracy
def routing_accuracy(run, example):

    predicted, expected = get_agent_sets(run, example)

    score = int(predicted == expected)

    return {
        "key": "routing_accuracy",
        "score": score
    }


# 2. Precision
def routing_precision(run, example):

    predicted, expected = get_agent_sets(run, example)

    true_positive = len(predicted & expected)
    false_positive = len(predicted - expected)

    denominator = true_positive + false_positive

    precision = (
        true_positive / denominator
        if denominator > 0
        else 0.0
    )

    return {
        "key": "routing_precision",
        "score": precision
    }


# 3. Recall
def routing_recall(run, example):

    predicted, expected = get_agent_sets(run, example)

    true_positive = len(predicted & expected)
    false_negative = len(expected - predicted)

    denominator = true_positive + false_negative

    recall = (
        true_positive / denominator
        if denominator > 0
        else 0.0
    )

    return {
        "key": "routing_recall",
        "score": recall
    }


# 4. F1 Score
def routing_f1(run, example):

    predicted, expected = get_agent_sets(run, example)

    true_positive = len(predicted & expected)
    false_positive = len(predicted - expected)
    false_negative = len(expected - predicted)

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 0.0
    )

    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "key": "routing_f1",
        "score": f1
    }