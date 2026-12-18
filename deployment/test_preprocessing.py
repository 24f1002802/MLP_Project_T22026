"""Unit tests for the shared preprocessing and inference pipeline."""

import numpy as np
import pandas as pd

from preprocessing import (
    add_temporal_and_domain_features,
    predict_prices,
    prepare_base_features,
    transform_for_inference,
)


def _dummy_artifacts() -> dict:
    return {
        "drop_cols": ["col4", "col5", "col18", "col19"],
        "miss_cols": ["OperationalHoursMeter", "Spec_SubClass"],
        "min_date": "1990-01-31T00:00:00",
        "hours_cap": 20000.0,
        "group_medians": {
            "ManufactureYear": {"320": 2005.0},
            "OperationalHoursMeter": {"320": 3500.0},
        },
        "global_medians": {"ManufactureYear": 1998.0, "OperationalHoursMeter": 3000.0},
        "base_age_med": {"320": 7.0},
        "global_age_med": 10.0,
        "base_hrs_med": {"320": 3500.0},
        "global_hrs_med": 3000.0,
        "freq_maps": {"Spec_BaseClass": {"320": 100}},
        "cat_mappings": {"Spec_BaseClass": {"320": 0, "Missing": 1}},
        "te_maps": {"Spec_BaseClass": {0: 10.8, 1: 10.4}},
        "global_target_mean": 10.5,
        "feature_columns": [
            "ManufactureYear",
            "OperationalHoursMeter",
            "Spec_BaseClass",
            "ManufactureYear_IS_1001",
            "OperationalHoursMeter_IS_ZERO",
            "OperationalHoursMeter_MISS",
            "Spec_SubClass_MISS",
            "SaleYear",
            "DaysSinceStart",
            "MachineAge",
            "Age_Diff_From_Base",
            "Hours_Ratio_To_Base",
            "Spec_BaseClass_FREQ",
            "Spec_BaseClass_TE",
        ],
    }


def test_prepare_base_features_drops_id_and_sets_sentinel_flags():
    df = pd.DataFrame(
        [
            {
                "TransactionID": 123,
                "TargetValue": 50000,
                "ManufactureYear": 1001,
                "OperationalHoursMeter": 0.0,
                "col19": np.nan,
            }
        ]
    )
    out = prepare_base_features(df)
    assert "TransactionID" not in out.columns
    assert "TargetValue" not in out.columns
    assert "col19" not in out.columns
    assert out["ManufactureYear_IS_1001"].iloc[0] == 1
    assert np.isnan(out["ManufactureYear"].iloc[0])
    assert out["OperationalHoursMeter_IS_ZERO"].iloc[0] == 1


def test_transform_for_inference_handles_unseen_and_clipping():
    artifacts = _dummy_artifacts()
    raw = pd.DataFrame(
        [
            {
                "ManufactureYear": 1001,
                "OperationalHoursMeter": 999999.0,
                "TransactionDate": "invalid-date",
                "Spec_BaseClass": "UNSEEN_CLASS",
            }
        ]
    )
    X = transform_for_inference(raw, artifacts)
    assert list(X.columns) == artifacts["feature_columns"]
    assert X["Spec_BaseClass"].iloc[0] == -1
    assert X["OperationalHoursMeter"].iloc[0] == 20000.0
    assert X["Spec_BaseClass_FREQ"].iloc[0] == 0
    assert X["Spec_BaseClass_TE"].iloc[0] == 10.5


def test_predict_prices_clips_non_negative():
    class NegativeLogModel:
        def predict(self, X):
            return np.array([-5.0] * len(X))

    artifacts = _dummy_artifacts()
    raw = pd.DataFrame([{"ManufactureYear": 2005, "OperationalHoursMeter": 1000.0}])
    final_p, lgb_p, _, _ = predict_prices(raw, artifacts, lgbm_model=NegativeLogModel())
    assert final_p[0] == 0.0
    assert lgb_p[0] == 0.0
