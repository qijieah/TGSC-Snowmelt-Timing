from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import product
import numpy as np
from scipy.signal import savgol_filter
from sklearn.model_selection import KFold

@dataclass(frozen=True)
class ThresholdConfig:
    start_temperature_low: float
    start_temperature_high: float
    end_temperature_low: float
    end_temperature_high: float
    smoothing_window: int
    minimum_gap_steps: int = 1

def second_derivative(time: np.ndarray, curve: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    if window <= 1:
        smooth = curve.copy()
    else:
        smooth = savgol_filter(curve, window_length=window, polyorder=2, mode="interp")
    first = np.gradient(smooth, time)
    second = np.gradient(first, time)
    return smooth, second

def identify_hybrid(
    time: np.ndarray, curve: np.ndarray, config: ThresholdConfig
) -> tuple[int, int, bool, bool]:
    smooth, second = second_derivative(time, curve, config.smoothing_window)
    return identify_from_features(smooth, second, config)

def identify_from_features(
    smooth: np.ndarray, second: np.ndarray, config: ThresholdConfig
) -> tuple[int, int, bool, bool]:
    index = np.arange(len(smooth))

    start_candidates = index[
        (smooth >= config.start_temperature_low)
        & (smooth <= config.start_temperature_high)
        & (index < len(smooth) - config.minimum_gap_steps)
    ]
    start_fallback = len(start_candidates) == 0
    if start_fallback:
        start_candidates = index[:-config.minimum_gap_steps]
    start = int(start_candidates[np.argmin(second[start_candidates])])

    end_candidates = index[
        (smooth >= config.end_temperature_low)
        & (smooth <= config.end_temperature_high)
        & (index >= start + config.minimum_gap_steps)
    ]
    end_fallback = len(end_candidates) == 0
    if end_fallback:
        end_candidates = index[start + config.minimum_gap_steps :]
    end = int(end_candidates[np.argmax(second[end_candidates])])
    return start, end, start_fallback, end_fallback

def prepare_features(
    times: np.ndarray, curves: np.ndarray, windows: set[int]
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    prepared: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for window in sorted(windows):
        smooth_rows, second_rows = [], []
        for time, curve in zip(times, curves):
            smooth, second = second_derivative(time, curve, window)
            smooth_rows.append(smooth)
            second_rows.append(second)
        prepared[window] = (np.asarray(smooth_rows), np.asarray(second_rows))
    return prepared

def metric(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = np.abs(prediction - truth)
    return {
        "start_mae_steps": float(error[:, 0].mean()),
        "end_mae_steps": float(error[:, 1].mean()),
        "mean_mae_steps": float(error.mean()),
        "both_exact_rate": float(np.mean(np.all(error == 0, axis=1))),
        "both_within_1_step": float(np.mean(np.all(error <= 1, axis=1))),
        "both_within_2_steps": float(np.mean(np.all(error <= 2, axis=1))),
        "manual_review_rate_gt2": float(np.mean(np.any(error > 2, axis=1))),
        "maximum_error_steps": int(error.max()),
    }

def candidate_configs() -> list[ThresholdConfig]:
    return [
        ThresholdConfig(*values)
        for values in product(
            [-2.5, -2.2, -2.0, -1.8, -1.6, -1.5],
            [-0.55, -0.52, -0.50, -0.45],
            [-0.60, -0.55, -0.50, -0.45],
            [0.60, 0.80, 1.00, 1.20, 1.50],
            [1, 5],
        )
    ]

def predict_all(
    times: np.ndarray,
    curves: np.ndarray,
    config: ThresholdConfig,
    prepared: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    prediction, fallbacks = [], []
    if indices is None:
        indices = np.arange(len(curves))
    if prepared is None:
        iterator = (
            second_derivative(times[index], curves[index], config.smoothing_window)
            for index in indices
        )
    else:
        smooth_all, second_all = prepared[config.smoothing_window]
        iterator = ((smooth_all[index], second_all[index]) for index in indices)
    for smooth, second in iterator:
        start, end, start_fallback, end_fallback = identify_from_features(
            smooth, second, config
        )
        prediction.append((start, end))
        fallbacks.append((start_fallback, end_fallback))
    return np.asarray(prediction, dtype=int), np.asarray(fallbacks, dtype=bool)

def select_config(
    times: np.ndarray,
    curves: np.ndarray,
    truth: np.ndarray,
    indices: np.ndarray,
    configs: list[ThresholdConfig],
    prepared: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[ThresholdConfig, list[dict[str, object]]]:
    rows = []
    for config in configs:
        prediction, fallbacks = predict_all(
            times, curves, config, prepared=prepared, indices=indices
        )
        scores = metric(prediction, truth[indices])
        rows.append(
            {
                **asdict(config),
                **scores,
                "fallback_rate": float(fallbacks.any(axis=1).mean()),
            }
        )
    rows.sort(
        key=lambda row: (
            row["mean_mae_steps"],
            row["manual_review_rate_gt2"],
            -row["both_exact_rate"],
            row["smoothing_window"],
        )
    )
    best_row = rows[0]
    best = ThresholdConfig(
        start_temperature_low=float(best_row["start_temperature_low"]),
        start_temperature_high=float(best_row["start_temperature_high"]),
        end_temperature_low=float(best_row["end_temperature_low"]),
        end_temperature_high=float(best_row["end_temperature_high"]),
        smoothing_window=int(best_row["smoothing_window"]),
        minimum_gap_steps=int(best_row["minimum_gap_steps"]),
    )
    return best, rows

def nested_oof(
    times: np.ndarray,
    curves: np.ndarray,
    truth: np.ndarray,
    configs: list[ThresholdConfig],
    prepared: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[dict[str, object]]]:
    oof = np.full_like(truth, -1)
    folds = []
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(splitter.split(curves), start=1):
        config, _ = select_config(times, curves, truth, train, configs, prepared)
        prediction, _ = predict_all(
            times, curves, config, prepared=prepared, indices=test
        )
        oof[test] = prediction
        folds.append(
            {
                "fold": fold,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "selected_config": asdict(config),
                "test_metrics": metric(prediction, truth[test]),
            }
        )
    if np.any(oof < 0):
        raise RuntimeError("OOF prediction is incomplete")
    return oof, folds

DEFAULT = ThresholdConfig(-1.6,-.52,-.60,1.,1,1)
