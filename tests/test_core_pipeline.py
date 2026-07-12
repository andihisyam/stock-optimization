import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from config import DATE_COL, PRICE_COL
from utils.preprocess_sentimen import (
    add_log_returns,
    build_sequence_audit_table,
    fit_scale,
    log_returns_to_price_path,
    prepare_latest_input,
    split_train_val_test,
)


def test_log_return_price_reconstruction():
    df = pd.DataFrame({
        "Ticker": ["AAA"] * 4,
        DATE_COL: pd.date_range("2024-01-01", periods=4, freq="D"),
        PRICE_COL: [100.0, 105.0, 103.0, 110.0],
    })
    out = add_log_returns(df, out_col="ret_1d").dropna()
    reconstructed = log_returns_to_price_path(100.0, out["ret_1d"].to_numpy())
    assert np.allclose(reconstructed, np.array([105.0, 103.0, 110.0]))


def test_latest_input_uses_tail_without_target():
    df = pd.DataFrame({
        "feature": np.arange(10, dtype=float),
        "volume": np.arange(10, dtype=float) + 100,
    })
    train_features = df.iloc[:6][["feature", "volume"]]
    _, scaler = fit_scale(train_features, fit=True)
    x = prepare_latest_input(df, ["feature", "volume"], scaler, n_steps=4)
    assert x.shape == (1, 4, 2)


def test_sequence_audit_table_dates_are_explicit():
    df = pd.DataFrame({
        DATE_COL: pd.date_range("2024-01-01", periods=10, freq="D"),
        "Ticker": ["AAA"] * 10,
        PRICE_COL: np.arange(10, dtype=float) + 100,
    })
    audit = build_sequence_audit_table(df, horizon=2, h_output=1, n_steps=4, split_name="train")
    assert len(audit) == 5
    assert audit.loc[0, "Input_Start"] == pd.Timestamp("2024-01-01")
    assert audit.loc[0, "Input_End"] == pd.Timestamp("2024-01-04")
    assert audit.loc[0, "Target_Start"] == pd.Timestamp("2024-01-06")
    assert audit.loc[0, "Split"] == "train"


def test_date_split_with_embargo():
    df = pd.DataFrame({
        DATE_COL: pd.date_range("2020-01-01", periods=2200, freq="D"),
        "Ticker": ["AAA"] * 2200,
        PRICE_COL: np.linspace(100, 200, 2200),
    })
    tr, va, te, mode = split_train_val_test(
        df,
        train_end="2022-12-31",
        val_end="2024-06-30",
        test_end="2025-02-28",
        embargo_days=22,
    )
    assert mode == "date_embargo"
    assert tr[DATE_COL].max() <= pd.Timestamp("2022-12-31")
    assert va[DATE_COL].min() > pd.Timestamp("2022-12-31") + pd.Timedelta(days=22)
    assert te[DATE_COL].min() > pd.Timestamp("2024-06-30") + pd.Timedelta(days=22)


def _switch_to_mpc_imports():
    mpc_dir = os.path.join(ROOT, "MPC")
    if mpc_dir in sys.path:
        sys.path.remove(mpc_dir)
    sys.path.insert(0, mpc_dir)
    for name in list(sys.modules):
        if name == "config" or name == "utils" or name.startswith("utils."):
            sys.modules.pop(name, None)


def test_optimizer_allows_cash_with_negative_signal():
    _switch_to_mpc_imports()
    from optimizer.mpc import run_mpc

    w = run_mpc(
        r_pred=np.array([[-0.02], [-0.01]]),
        tickers=["AAA", "BBB"],
        confidence=np.ones((2, 1)),
        max_weight=0.8,
        covariance=np.eye(2) * 0.01,
        allow_cash=True,
    )
    assert np.all(w >= -1e-8)
    assert w.sum() <= 1.0 + 1e-6


def test_baseline_and_execution_helpers():
    _switch_to_mpc_imports()
    from utils.baselines import build_baseline_weights
    from utils.execution import allocate_lots, estimate_transaction_cost

    covariance = np.eye(2) * 0.01
    baselines = build_baseline_weights(np.array([0.02, 0.01]), covariance, max_weight=0.8)
    assert "EqualWeight" in baselines
    assert np.isclose(baselines["EqualWeight"].sum(), 1.0)

    cost = estimate_transaction_cost(np.zeros(2), np.array([0.4, 0.2]), 100_000_000)
    assert cost["Transaction_Cost_Rp"] > 0
    assert cost["Net_Capital_Rp"] < 100_000_000

    lots = allocate_lots(["AAA", "BBB"], np.array([0.4, 0.2]), np.array([1000.0, 2500.0]), 100_000_000)
    assert (lots["Shares"] % 100 == 0).all()
    assert lots["Residual_Cash_Rp"].iloc[0] >= 0


def test_walk_forward_requires_multi_origin_predictions():
    _switch_to_mpc_imports()
    from walk_forward import validate_walk_forward_ready

    df = pd.DataFrame({"Ticker": ["AAA"], "H_FWD": [22], "Pred_Return_Pct": [1.0]})
    try:
        validate_walk_forward_ready(df)
    except ValueError as exc:
        assert "Origin_Date" in str(exc)
    else:
        raise AssertionError("validate_walk_forward_ready should reject single forward prediction tables")


if __name__ == "__main__":
    test_log_return_price_reconstruction()
    test_latest_input_uses_tail_without_target()
    test_sequence_audit_table_dates_are_explicit()
    test_date_split_with_embargo()
    test_optimizer_allows_cash_with_negative_signal()
    test_baseline_and_execution_helpers()
    test_walk_forward_requires_multi_origin_predictions()
    print("core pipeline tests ok")
