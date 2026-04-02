from __future__ import annotations


def compression_cost_from_decision_rate(decision_rate: float) -> float:
    return max(0.0, 1.0 - decision_rate)


def update_dual_lambda(curr_lambda: float, avg_cost: float, budget: float, dual_lr: float) -> float:
    return max(0.0, curr_lambda + dual_lr * (avg_cost - budget))
