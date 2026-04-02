from kvcrl.rl.costs import compression_cost_from_decision_rate, update_dual_lambda


def test_compression_cost_from_decision_rate() -> None:
    assert compression_cost_from_decision_rate(0.0) == 1.0
    assert compression_cost_from_decision_rate(1.0) == 0.0


def test_dual_update_is_non_negative() -> None:
    assert update_dual_lambda(0.1, avg_cost=0.8, budget=0.5, dual_lr=0.5) > 0.1
    assert update_dual_lambda(0.0, avg_cost=0.1, budget=0.5, dual_lr=1.0) == 0.0
