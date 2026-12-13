"""Experiments that compare trained runs using the curves stored with each one."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ingp.encoding import HashEncoding
from ingp.experiments.common import curve, seconds_to_reach, summary, value_at_time
from ingp.registry import BASELINE_LEVELS, BASELINE_TABLE, HASH_2D, IMAGE_METHODS, LEVEL_COUNTS, METHODS_3D, TABLE_SIZES
from ingp.store import Store
from ingp.tasks import IMAGES

TARGET_DB = 20.0


def encodings(store: Store, runs_dir: Path) -> None:
    """E1. Four ways of feeding a pixel coordinate to an MLP, on two photos."""
    for photo in IMAGES:
        out = {}
        for method in IMAGE_METHODS:
            c = curve(store, f"{photo}-{method}", "psnr")
            out[method] = {**summary(store, f"{photo}-{method}"), "curve": c,
                           "seconds_to_target": seconds_to_reach(c, "psnr", TARGET_DB), "target_db": TARGET_DB}
        # what the hash model had reached by the time each other method finished training
        hash_curve = out["hash"]["curve"]
        for method in IMAGE_METHODS:
            out[method]["hash_psnr_at_same_time"] = value_at_time(hash_curve, "psnr", out[method]["curve"]["seconds"][-1])
        store.put("encodings", photo, out)


def table_size(store: Store, runs_dir: Path) -> None:
    """E2. Quality against memory: how small can the tables get before collisions hurt?"""
    for log2 in sorted(TABLE_SIZES + (BASELINE_TABLE,)):
        name = "china-hash" if log2 == BASELINE_TABLE else f"china-hash-T{log2}"
        levels = HashEncoding(2, replace(HASH_2D, log2_table=log2)).level_stats()
        store.put("table_size", str(log2), {**summary(store, name), "log2_table": log2,
                                            "hashed_levels": sum(not lv["dense"] for lv in levels),
                                            "finest_vertices_per_row": levels[-1]["vertices_per_row"], "levels": levels})


def levels(store: Store, runs_dir: Path) -> None:
    """E3. How many resolutions are needed between the coarsest and the finest?"""
    for n in sorted(LEVEL_COUNTS + (BASELINE_LEVELS,)):
        name = "china-hash" if n == BASELINE_LEVELS else f"china-hash-L{n}"
        store.put("levels", str(n), {**summary(store, name), "levels": n})


def interpolation(store: Store, runs_dir: Path) -> None:
    """E4. Interpolating between grid vertices against snapping to the nearest one."""
    store.put("interpolation", "linear", summary(store, "china-hash"))
    store.put("interpolation", "nearest", summary(store, "china-hash-nearest"))


def _three_d(store: Store, kind: str, metric: str) -> None:
    for method in METHODS_3D:
        store.put(kind, method, {**summary(store, f"{kind}-{method}"), "curve": curve(store, f"{kind}-{method}", metric)})


def sdf(store: Store, runs_dir: Path) -> None:
    """E5. A smooth 3-D shape as a signed-distance function."""
    _three_d(store, "sdf", "iou")


def nerf(store: Store, runs_dir: Path, target_db: float = 30.0) -> None:
    """E6. A radiance field learned only from rendered photographs, compared per step and per second."""
    _three_d(store, "nerf", "psnr")
    curves = {m: store.get("nerf", m)["curve"] for m in METHODS_3D}
    hash_end, common = curves["hash"]["seconds"][-1], curves["hash"]["step"][-1]       # the hash model's last step and its time
    store.put("nerf", "comparison", {
        "target_db": target_db,
        "seconds_to_target": {m: seconds_to_reach(c, "psnr", target_db) for m, c in curves.items()},
        "hash_end_seconds": hash_end, "hash_end_psnr": curves["hash"]["psnr"][-1]["mean"],
        "frequency_psnr_at_hash_end": value_at_time(curves["frequency"], "psnr", hash_end),
        "common_step": common,
        "psnr_at_common_step": {m: next((p["mean"] for s, p in zip(c["step"], c["psnr"]) if s == common), None)
                                for m, c in curves.items()}})
