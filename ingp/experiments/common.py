"""Helpers shared by the experiments."""
from __future__ import annotations

from ingp.registry import seeds_of
from ingp.stats import summarise
from ingp.store import Store


def runs_of(store: Store, name: str) -> list[dict]:
    return [store.run(run) for run in seeds_of(name)]


def summary(store: Store, name: str) -> dict:
    """Final scores, training time and size of a setting, summarised over its seeds."""
    rows = runs_of(store, name)
    out = {key: summarise([r["scores"][key] for r in rows]) for key in rows[0]["scores"]}
    out["seconds"] = summarise([r["seconds"] for r in rows])
    out["params"] = rows[0]["params"]
    out["steps"] = rows[0]["config"]["train"]["steps"]
    return out


def curve(store: Store, name: str, metric: str) -> dict:
    """The quality curve of a setting: per evaluation point, the step, mean training seconds and the metric over seeds."""
    histories = [r["history"] for r in runs_of(store, name)]
    points = list(zip(*histories))
    return {"step": [p[0]["step"] for p in points],
            "seconds": [sum(h["seconds"] for h in p) / len(p) for p in points],
            metric: [summarise([h[metric] for h in p]) for p in points]}


def seconds_to_reach(curve_: dict, metric: str, level: float) -> float | None:
    """Training time at which the mean curve first reaches ``level`` (linear interpolation), or None if it never does."""
    values, seconds = [v["mean"] for v in curve_[metric]], curve_["seconds"]
    previous_value, previous_time = None, 0.0
    for value, t in zip(values, seconds):
        if value >= level:
            if previous_value is None or value == previous_value:
                return t
            return previous_time + (t - previous_time) * (level - previous_value) / (value - previous_value)
        previous_value, previous_time = value, t
    return None


def value_at_time(curve_: dict, metric: str, seconds: float) -> float | None:
    """The mean curve's value after ``seconds`` of training (linear interpolation), or None before its first point."""
    values, times = [v["mean"] for v in curve_[metric]], curve_["seconds"]
    if seconds < times[0]:
        return None
    for i in range(1, len(times)):
        if seconds <= times[i]:
            return values[i - 1] + (values[i] - values[i - 1]) * (seconds - times[i - 1]) / (times[i] - times[i - 1])
    return values[-1]
