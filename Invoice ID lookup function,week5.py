"""Invoice ID lookup for Week 5 regression + Week 4 late-payment probability."""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def _normalise_id(value) -> str:
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def predict_invoice(invoice_id, bundle_path=None, lookup_index_path=None):
    root = Path(__file__).resolve().parents[1]
    bundle_path = Path(bundle_path) if bundle_path else root / "models" / "week5_delay_regression_bundle.joblib"
    lookup_index_path = Path(lookup_index_path) if lookup_index_path else root / "data" / "processed" / "private_invoice_lookup_index.pkl"
    bundle = joblib.load(bundle_path)
    index = pd.read_pickle(lookup_index_path)
    query = _normalise_id(invoice_id)
    matches = index[index["invoice_id_lookup"].astype(str).map(_normalise_id) == query]
    if matches.empty:
        return {"invoice_id": query, "found": False, "message": "Invoice ID not found in the lookup index."}
    row = matches.iloc[[0]].copy()
    features = bundle["features"]
    missing = [c for c in features if c not in row.columns]
    if missing:
        raise ValueError(f"Lookup row is missing model features: {missing}")
    X = bundle["preprocessor"].transform(row[features])
    raw_pred = float(bundle["model"].predict(X)[0])
    if bundle.get("target_transformed_signed_log", False):
        predicted_delay = float(np.sign(raw_pred) * np.expm1(abs(raw_pred)))
    else:
        predicted_delay = raw_pred
    due_date = pd.to_datetime(row["due_date"].iloc[0], errors="coerce")
    expected_date = due_date + pd.to_timedelta(int(np.rint(predicted_delay)), unit="D") if pd.notna(due_date) else pd.NaT

    late_probability_pct = None
    classifier_note = "Week 4 classifier unavailable; probability not reported."
    clf_bundle = bundle.get("classifier_bundle")
    if clf_bundle is not None:
        try:
            clf_features = clf_bundle["features"]
            method = clf_bundle.get("probability_method_selected", "uncalibrated")
            if method == "sigmoid":
                clf = clf_bundle["sigmoid_calibration_candidate"]
            elif method == "isotonic":
                clf = clf_bundle["isotonic_calibration_candidate"]
            else:
                clf = clf_bundle["model"]
            p = float(clf.predict_proba(row[clf_features])[:, 1][0])
            late_probability_pct = round(p * 100, 2)
            classifier_note = f"Week 4 {clf_bundle.get('selected_model','classification')} model; {method} probability output (uncalibrated when method=uncalibrated)."
        except Exception as exc:
            classifier_note = f"Late probability unavailable due to classifier input error: {type(exc).__name__}: {exc}"
    delay_bucket = "On time" if predicted_delay <= 0 else ("1-30 days" if predicted_delay <= 30 else ("31-60 days" if predicted_delay <= 60 else "60+ days"))
    return {
        "invoice_id": query,
        "found": True,
        "due_date": due_date.strftime("%Y-%m-%d") if pd.notna(due_date) else None,
        "predicted_delay_days": round(predicted_delay, 2),
        "expected_payment_date": expected_date.strftime("%Y-%m-%d") if pd.notna(expected_date) else None,
        "predicted_delay_bucket": delay_bucket,
        "late_probability_pct": late_probability_pct,
        "late_probability_note": classifier_note,
        "regression_model": bundle.get("selected_model"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Look up expected payment date and late probability by Invoice ID")
    ap.add_argument("invoice_id")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--index", default=None)
    args = ap.parse_args()
    print(predict_invoice(args.invoice_id, args.bundle, args.index))
