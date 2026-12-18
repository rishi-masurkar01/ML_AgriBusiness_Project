import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import (
    run_split_assertions,
    spatial_fpo_group_splits,
)


def _sample_temporal_df(n_days: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "Timestamp_IST": dates,
            "FPO_ID": ["FPO_1"] * n_days,
            "vwc": np.linspace(0.20, 0.35, n_days),
            "target_was_imputed": np.zeros(n_days, dtype=int),
        }
    )


def test_temporal_embargo_pass_and_fail():
    df = _sample_temporal_df(60)
    # 0..19 (max Jan 20), 37..40 (min Feb 7 -> 18d gap), 58..59 (min Feb 28 -> 18d gap)
    run_split_assertions(
        df,
        train_pos=list(range(0, 20)),
        val_pos=list(range(37, 41)),
        test_pos=list(range(58, 60)),
        task_name="task_1a",
        experiment_type="temporal",
        target_col="vwc",
        embargo_days=17,
        target_filtered_before_split=True,
    )
    # Violate 17-day embargo (only 5-day gap)
    with pytest.raises(AssertionError, match="embargo"):
        run_split_assertions(
            df,
            train_pos=list(range(0, 20)),
            val_pos=list(range(25, 30)),
            test_pos=list(range(50, 60)),
            task_name="task_1a",
            experiment_type="temporal",
            target_col="vwc",
            embargo_days=17,
            target_filtered_before_split=True,
        )


def test_spatial_fpo_positional_splits_no_leak():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    frames = []
    for fpo in ["FPO_1", "FPO_2", "FPO_3", "FPO_4", "FPO_5"]:
        frames.append(
            pd.DataFrame(
                {
                    "FPO_ID": fpo,
                    "vwc": 0.25,
                    "target_was_imputed": 0,
                },
                index=dates,
            )
        )
    df = pd.concat(frames)  # duplicate date index across 5 FPOs
    folds, (_, locked_test) = spatial_fpo_group_splits(
        df, group_col="FPO_ID", locked_test_group="FPO_5"
    )
    train_pos, val_pos = folds[0]
    run_split_assertions(
        df,
        train_pos=train_pos,
        val_pos=val_pos,
        test_pos=locked_test,
        task_name="task_1a",
        experiment_type="spatial_unseen_fpo",
        target_col="vwc",
        target_filtered_before_split=True,
    )


def test_task3_image_component_leak_caught():
    df = pd.DataFrame(
        {
            "component_id": [1, 1, 2, 3],
            "pHash_Cluster": [10, 10, 20, 30],
            "Capture_Session_ID": ["S1", "S1", "S2", "S3"],
            "Plant_ID": ["P1", "P1", "P2", "P3"],
            "Plot_ID": ["PL1", "PL1", "PL2", "PL3"],
            "FPO_ID": ["F1", "F1", "F2", "F3"],
            "label": [0, 0, 1, 1],
            "target_was_imputed": [0, 0, 0, 0],
        }
    )
    # Clean split
    run_split_assertions(
        df,
        train_pos=[0, 1],
        val_pos=[2],
        test_pos=[3],
        task_name="task_3",
        experiment_type="image_group",
        target_col="label",
        image_scenario="unseen_fpo",
        target_filtered_before_split=True,
    )
    # Leaky split (component 1 split across train & val)
    with pytest.raises(AssertionError, match="component_id leak"):
        run_split_assertions(
            df,
            train_pos=[0],
            val_pos=[1, 2],
            test_pos=[3],
            task_name="task_3",
            experiment_type="image_group",
            target_col="label",
            image_scenario="unseen_fpo",
            target_filtered_before_split=True,
        )


def test_imputed_target_rejected():
    df = _sample_temporal_df(60)
    df.loc[58, "target_was_imputed"] = 1
    with pytest.raises(AssertionError, match="Imputed target"):
        run_split_assertions(
            df,
            train_pos=list(range(0, 20)),
            val_pos=list(range(37, 41)),
            test_pos=list(range(58, 60)),
            task_name="task_1a",
            experiment_type="temporal",
            target_col="vwc",
            embargo_days=17,
            target_filtered_before_split=True,
        )
