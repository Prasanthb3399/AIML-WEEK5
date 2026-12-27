from __future__ import annotations
import argparse, json, warnings, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NUM = ["log_amount", "payment_term_length", "month_end_flag", "number_of_earlier_invoices",
       "previous_average_delay", "previous_late_payment_rate", "historical_average_invoice_value",
       "amount_relative_to_customer_average"]
CAT = ["invoice_month", "invoice_quarter", "invoice_weekday", "amount_bucket", "currency",
       "business_code", "cust_payment_terms", "document type"]
FEATURES = NUM + CAT
TRAIN_END = pd.Timestamp("2019-10-26")
VALID_END = pd.Timestamp("2019-12-31")
RANDOM_STATE = 42

def parse_yyyymmdd(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").round().astype("Int64").astype("string")
    return pd.to_datetime(v, format="%Y%m%d", errors="coerce")

def prior_count(frame: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(frame), dtype=np.int64)
    for _, idx in frame.groupby("customer_id", sort=False, dropna=False).groups.items():
        ix = np.asarray(list(idx), dtype=int)
        d = frame.loc[ix, "invoice_date"].values.astype("datetime64[ns]")
        ok = ~pd.isna(d)
        if ok.any():
            dates = d[ok]
            out[ix[ok]] = np.searchsorted(np.sort(dates), dates, side="left")
    return out

def prior_amount_mean(frame: pd.DataFrame) -> np.ndarray:
    out = np.full(len(frame), np.nan, dtype=float)
    for _, idx in frame.groupby(["customer_id", "currency"], sort=False, dropna=False).groups.items():
        ix = np.asarray(list(idx), dtype=int)
        dates = frame.loc[ix, "invoice_date"].values.astype("datetime64[ns]")
        amount = pd.to_numeric(frame.loc[ix, "amount"], errors="coerce").to_numpy(float)
        ok = ~pd.isna(dates)
        ix, dates, amount = ix[ok], dates[ok], amount[ok]
        if len(ix) == 0: continue
        order = np.argsort(dates, kind="mergesort"); ix, dates, amount = ix[order], dates[order], amount[order]
        pos = np.searchsorted(dates, dates, side="left")
        valid = np.isfinite(amount)
        sums = np.concatenate([[0.0], np.cumsum(np.where(valid, amount, 0.0))])
        counts = np.concatenate([[0], np.cumsum(valid.astype(int))])
        n, sm = counts[pos], sums[pos]
        out[ix] = np.divide(sm, n, out=np.full(len(ix), np.nan), where=n > 0)
    return out

def prior_payment_history(frame: pd.DataFrame):
    avg = np.full(len(frame), np.nan, dtype=float); late_rate = np.full(len(frame), np.nan, dtype=float)
    good = frame.payment_date.notna() & frame.due_date.notna() & frame.invoice_date.notna() & (frame.payment_date >= frame.invoice_date)
    hist_delay = (frame.payment_date - frame.due_date).dt.days
    for _, idx in frame.groupby("customer_id", sort=False, dropna=False).groups.items():
        ix = np.asarray(list(idx), dtype=int)
        eligible_ix = ix[good.iloc[ix].to_numpy()]
        query_ix = ix[frame.loc[ix, "invoice_date"].notna().to_numpy()]
        if not len(eligible_ix) or not len(query_ix): continue
        pdate = frame.loc[eligible_ix, "payment_date"].values.astype("datetime64[ns]")
        delays = hist_delay.iloc[eligible_ix].to_numpy(dtype=float)
        late = (delays > 0).astype(float)
        order = np.argsort(pdate, kind="mergesort"); pdate, delays, late = pdate[order], delays[order], late[order]
        pos = np.searchsorted(pdate, frame.loc[query_ix, "invoice_date"].values.astype("datetime64[ns]"), side="left")
        ps = np.concatenate([[0.0], np.cumsum(delays)]); ls = np.concatenate([[0.0], np.cumsum(late)])
        n = np.arange(len(pdate)+1)[pos]
        avg[query_ix] = np.divide(ps[pos], n, out=np.full(len(pos), np.nan), where=n>0)
        late_rate[query_ix] = np.divide(ls[pos], n, out=np.full(len(pos), np.nan), where=n>0)
    return avg, late_rate

def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop_duplicates().copy().reset_index(drop=True)
    df["invoice_date"] = parse_yyyymmdd(df["baseline_create_date"])
    df["due_date"] = parse_yyyymmdd(df["due_in_date"])
    df["payment_date"] = pd.to_datetime(df["clear_date"], errors="coerce")
    df["customer_id"] = df["cust_number"].astype("string").str.strip()
    df["customer_name"] = df["name_customer"].astype("string").str.strip()
    df["currency"] = df["invoice_currency"].astype("string").str.strip().str.upper()
    df["amount"] = pd.to_numeric(df["total_open_amount"], errors="coerce")
    for c in ["business_code", "cust_payment_terms", "document type"]:
        df[c] = df[c].astype("string").str.strip()
    # Stable usable invoice reference: use invoice_id, falling back to doc_id only if missing.
    inv = pd.to_numeric(df["invoice_id"], errors="coerce")
    doc = pd.to_numeric(df["doc_id"], errors="coerce")
    inv = inv.fillna(doc)
    df["invoice_id_lookup"] = inv.round().astype("Int64").astype("string")
    df["delay_days"] = (df.payment_date - df.due_date).dt.days
    df["target_available"] = df.payment_date.notna() & df.due_date.notna() & df.invoice_date.notna()
    df["payment_before_invoice_flag"] = df.target_available & (df.payment_date < df.invoice_date)
    df["invoice_month"] = df.invoice_date.dt.month.astype("Int64")
    df["invoice_quarter"] = df.invoice_date.dt.quarter.astype("Int64")
    df["invoice_weekday"] = df.invoice_date.dt.dayofweek.astype("Int64")
    eom = df.invoice_date + pd.offsets.MonthEnd(0)
    df["month_end_flag"] = (df.invoice_date.notna() & ((eom - df.invoice_date).dt.days <= 2)).astype("int8")
    df["payment_term_length"] = (df.due_date - df.invoice_date).dt.days
    df["number_of_earlier_invoices"] = prior_count(df)
    df["historical_average_invoice_value"] = prior_amount_mean(df)
    df["previous_average_delay"], df["previous_late_payment_rate"] = prior_payment_history(df)
    df["log_amount"] = np.where(df.amount >= 0, np.log1p(df.amount), np.nan)
    df["amount_relative_to_customer_average"] = np.where(df.historical_average_invoice_value > 0,
                                                            df.amount / df.historical_average_invoice_value, np.nan)
    return df

def amount_bucket_fit_apply(train: pd.DataFrame, frame: pd.DataFrame):
    thresholds = {}
    for cur, g in train.groupby("currency", dropna=False):
        a = g.amount.dropna()
        if len(a): thresholds[str(cur)] = [float(a.quantile(1/3)), float(a.quantile(2/3))]
    all_a = train.amount.dropna()
    fallback = [float(all_a.quantile(1/3)), float(all_a.quantile(2/3))]
    c = frame.copy(); labs=[]
    for _, r in c.iterrows():
        if pd.isna(r.amount): labs.append("missing"); continue
        lo, hi = thresholds.get(str(r.currency), fallback)
        labs.append("low" if r.amount <= lo else ("medium" if r.amount <= hi else "high"))
    c["amount_bucket"] = labs
    return thresholds, fallback, c

def make_preprocessor():
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)], remainder="drop")

def signed_log(x): return np.sign(x) * np.log1p(np.abs(x))
def signed_exp(x): return np.sign(x) * np.expm1(np.abs(x))
def metric_row(name, y, p, split):
    return {"model":name,"split":split,"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),"R2":float(r2_score(y,p))}

def make_bucket(x):
    if x <= 0: return "On time"
    if x <= 30: return "1-30 days"
    if x <= 60: return "31-60 days"
    return "60+ days"

def main(input_csv, output_dir, week4_model=None):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    figdir=out.parent/"reports"/"figures"; figdir.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(input_csv,low_memory=False)
    print("Engineering features...", flush=True); df=engineer(raw); print("Feature engineering complete", flush=True)
    eligible=df.target_available & ~df.payment_before_invoice_flag & df.invoice_date.notna() & df.due_date.notna() & df.amount.notna()
    # Exact Week 3 chronology; only labelled eligible rows enter supervised model fitting.
    train_mask=eligible & (df.invoice_date <= TRAIN_END)
    val_mask=eligible & (df.invoice_date > TRAIN_END) & (df.invoice_date <= VALID_END)
    test_mask=eligible & (df.invoice_date > VALID_END)
    train=df.loc[train_mask].copy(); val=df.loc[val_mask].copy(); test=df.loc[test_mask].copy()
    if not (len(train) and len(val) and len(test)): raise RuntimeError("Empty chronological split; inspect source dates.")
    thresholds, fallback, df=amount_bucket_fit_apply(train,df)
    train=df.loc[train_mask].copy(); val=df.loc[val_mask].copy(); test=df.loc[test_mask].copy()
    # Transform fit on training features only.
    print("Fitting preprocessing...", flush=True); prep=make_preprocessor()
    Xtr=prep.fit_transform(train[FEATURES]); Xv=prep.transform(val[FEATURES]); Xte=prep.transform(test[FEATURES])
    ytr=train.delay_days.to_numpy(float); yv=val.delay_days.to_numpy(float); yte=test.delay_days.to_numpy(float)
    # Baseline predictions based only on training targets.
    preds_val={"Mean baseline":np.full(len(val),float(np.mean(ytr))),
               "Median baseline":np.full(len(val),float(np.median(ytr)))}
    preds_test={"Mean baseline":np.full(len(test),float(np.mean(ytr))),
                "Median baseline":np.full(len(test),float(np.median(ytr)))}
    print("Preprocessing complete. Training regressors...", flush=True)
    models={
      "Ridge Regression":Ridge(alpha=10.0),
      "Random Forest Regressor":RandomForestRegressor(n_estimators=60,max_depth=11,min_samples_leaf=18,
                         max_features=0.7,n_jobs=2,random_state=RANDOM_STATE),
      "Gradient Boosting Regressor":GradientBoostingRegressor(n_estimators=80,learning_rate=0.05,max_depth=2,
                         min_samples_leaf=25,loss="huber",random_state=RANDOM_STATE)
    }
    fitted={};
    for name,model in models.items():
        print(f"Training {name}...", flush=True)
        model.fit(Xtr,ytr); fitted[name]=model
        preds_val[name]=model.predict(Xv); preds_test[name]=model.predict(Xte)
    # Explicit signed-log target experiment for skewed signed delay values.
    print("Training signed-log Gradient Boosting...", flush=True)
    gbr_log=GradientBoostingRegressor(n_estimators=80,learning_rate=0.05,max_depth=2,min_samples_leaf=25,
                                     loss="huber",random_state=RANDOM_STATE)
    gbr_log.fit(Xtr,signed_log(ytr))
    preds_val["Gradient Boosting (signed-log target)"]=signed_exp(gbr_log.predict(Xv))
    preds_test["Gradient Boosting (signed-log target)"]=signed_exp(gbr_log.predict(Xte))
    print("Model fits complete. Evaluating...", flush=True)
    val_metrics=pd.DataFrame([metric_row(k,yv,v,"validation") for k,v in preds_val.items()])
    test_metrics=pd.DataFrame([metric_row(k,yte,v,"test") for k,v in preds_test.items()])
    val_metrics.to_csv(out/"validation_model_comparison.csv",index=False)
    test_metrics.to_csv(out/"test_model_comparison.csv",index=False)
    # Select best non-baseline on validation MAE, with RMSE as tie-breaker.
    candidates=val_metrics[~val_metrics.model.str.contains("baseline",case=False)].sort_values(["MAE","RMSE"])
    selected_name=str(candidates.iloc[0].model)
    if selected_name=="Gradient Boosting (signed-log target)":
        selected_model=gbr_log; pred_test=signed_exp(gbr_log.predict(Xte)); target_transformed=True
    else:
        selected_model=fitted[selected_name]; pred_test=selected_model.predict(Xte); target_transformed=False
    chosen_test=metric_row(selected_name,yte,pred_test,"test")
    pd.DataFrame([chosen_test]).to_csv(out/"selected_model_test_metrics.csv",index=False)
    # Residual analysis and expected payment date table.
    residual=yte-pred_test
    test_out=pd.DataFrame({
      "Invoice_ID":test.invoice_id_lookup.astype(str).values,
      "Due_Date":test.due_date.dt.strftime("%Y-%m-%d").values,
      "Actual_Delay_Days":yte,
      "Predicted_Delay_Days":np.round(pred_test,2),
      "Residual_Actual_Minus_Predicted":np.round(residual,2),
      "Expected_Payment_Date":(test.due_date + pd.to_timedelta(np.rint(pred_test),unit="D")).dt.strftime("%Y-%m-%d").values,
      "Actual_Delay_Bucket":[make_bucket(x) for x in yte],
      "Predicted_Delay_Bucket":[make_bucket(x) for x in pred_test],
      "Currency":test.currency.astype(str).values,
      "Payment_Terms":test["cust_payment_terms"].astype(str).values
    })
    test_out.to_csv(out/"expected_payment_date_test_table.csv",index=False)
    actual_bucket_counts = pd.Series([make_bucket(x) for x in yte]).value_counts().rename("Actual")
    predicted_bucket_counts = pd.Series([make_bucket(x) for x in pred_test]).value_counts().rename("Predicted")
    buckets=pd.concat([actual_bucket_counts, predicted_bucket_counts],axis=1).fillna(0).astype(int).reindex(["On time","1-30 days","31-60 days","60+ days"]).fillna(0).astype(int)
    buckets.to_csv(out/"delay_bucket_distribution.csv")
    # Segment error: amount quartiles within each currency, currency, terms, customer summaries.
    seg=test.copy(); seg["actual_delay"]=yte; seg["predicted_delay"]=pred_test; seg["abs_error"]=np.abs(residual)
    seg["amount_band"]="unknown"
    for cur,idx in seg.groupby("currency").groups.items():
        q=seg.loc[idx,"amount"].quantile([.25,.5,.75]).values
        seg.loc[idx,"amount_band"]=pd.cut(seg.loc[idx,"amount"],[-np.inf,*q,np.inf],labels=["Q1","Q2","Q3","Q4"],duplicates="drop").astype(str)
    by_currency=seg.groupby("currency").agg(n=("abs_error","size"),MAE=("abs_error","mean"),mean_actual_delay=("actual_delay","mean"),mean_predicted_delay=("predicted_delay","mean")).reset_index()
    by_terms=seg.groupby("cust_payment_terms").agg(n=("abs_error","size"),MAE=("abs_error","mean"),mean_actual_delay=("actual_delay","mean")).reset_index().sort_values("n",ascending=False).head(20)
    by_amount=seg.groupby(["currency","amount_band"],observed=True).agg(n=("abs_error","size"),MAE=("abs_error","mean"),mean_actual_delay=("actual_delay","mean")).reset_index()
    by_customer=seg.groupby("cust_number").agg(n=("abs_error","size"),MAE=("abs_error","mean"),mean_actual_delay=("actual_delay","mean")).reset_index().sort_values("n",ascending=False).head(20)
    by_currency.to_csv(out/"error_by_currency.csv",index=False); by_terms.to_csv(out/"error_by_payment_terms_top20.csv",index=False)
    by_amount.to_csv(out/"error_by_amount_band.csv",index=False); by_customer.to_csv(out/"error_by_customer_top20.csv",index=False)
    # Figures.
    plt.figure(figsize=(7,5)); plt.scatter(yte,pred_test,s=10,alpha=.35); lim=[min(yte.min(),pred_test.min()),max(yte.max(),pred_test.max())]; plt.plot(lim,lim,'r--'); plt.xlabel("Actual delay (days)"); plt.ylabel("Predicted delay (days)"); plt.title("Predicted vs Actual Delay"); plt.tight_layout(); plt.savefig(figdir/"predicted_vs_actual.png",dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.scatter(pred_test,residual,s=10,alpha=.35); plt.axhline(0,color='r',linestyle='--'); plt.xlabel("Predicted delay (days)"); plt.ylabel("Residual: actual - predicted (days)"); plt.title("Residuals vs Predicted Delay"); plt.tight_layout(); plt.savefig(figdir/"residuals_vs_predicted.png",dpi=150); plt.close()
    plt.figure(figsize=(7,5)); plt.hist(residual,bins=45); plt.axvline(0,color='r',linestyle='--'); plt.xlabel("Residual (days)"); plt.ylabel("Invoice count"); plt.title("Residual Distribution"); plt.tight_layout(); plt.savefig(figdir/"residual_distribution.png",dpi=150); plt.close()
    plt.figure(figsize=(7,5)); buckets[["Actual","Predicted"]].plot(kind="bar",ax=plt.gca()); plt.xlabel("Delay bucket"); plt.ylabel("Invoice count"); plt.title("Actual vs Predicted Delay Buckets"); plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(figdir/"delay_bucket_comparison.png",dpi=150); plt.close()
    plt.figure(figsize=(7,5)); by_currency.set_index("currency")["MAE"].plot(kind="bar",ax=plt.gca()); plt.ylabel("MAE (days)"); plt.title("Regression Error by Currency"); plt.tight_layout(); plt.savefig(figdir/"error_by_currency.png",dpi=150); plt.close()
    plt.figure(figsize=(8,5)); by_terms.sort_values("MAE").plot(x="cust_payment_terms",y="MAE",kind="barh",legend=False,ax=plt.gca()); plt.xlabel("MAE (days)"); plt.title("Error by Payment Terms (Top 20 by Volume)"); plt.tight_layout(); plt.savefig(figdir/"error_by_payment_terms.png",dpi=150); plt.close()
    # Delay distribution.
    plt.figure(figsize=(7,5)); plt.hist(ytr,bins=60); plt.xlabel("Delay days"); plt.ylabel("Invoice count"); plt.title("Training Target Distribution (Signed Delay Days)"); plt.tight_layout(); plt.savefig(figdir/"target_distribution.png",dpi=150); plt.close()
    # Week4 late probability model integration; don't synthesize if unavailable/incompatible.
    classifier_ok=False; classifier_message="Week 4 classifier artifact not found; late probability unavailable."
    clf_path=Path(week4_model) if week4_model else None
    clf_bundle=None
    if clf_path and clf_path.exists():
        try:
            clf_bundle=joblib.load(clf_path)
            cfeatures=clf_bundle["features"]
            miss=[c for c in cfeatures if c not in df.columns and c!="amount_bucket"]
            # amount bucket based on supervised train split above
            if "amount_bucket" not in df.columns:
                labs=[]
                for _,r in df.iterrows():
                    lo,hi=thresholds.get(str(r.currency),fallback)
                    labs.append("missing" if pd.isna(r.amount) else ("low" if r.amount<=lo else ("medium" if r.amount<=hi else "high")))
                df["amount_bucket"]=labs
            if not miss:
                classifier_ok=True; classifier_message="Week 4 saved LightGBM classifier loaded successfully; probability method: "+str(clf_bundle.get("probability_method_selected","uncalibrated"))
        except Exception as e:
            classifier_message=f"Week 4 classifier could not be loaded: {type(e).__name__}: {e}"
    # Open invoice probability/expected delay feed, anonymized except separate ID lookup index.
    open_df=df[df.payment_date.isna() & df.invoice_date.notna() & df.due_date.notna()].copy()
    open_X=prep.transform(open_df[FEATURES]); open_pred=(signed_exp(selected_model.predict(open_X)) if target_transformed else selected_model.predict(open_X))
    open_rows=pd.DataFrame({"Invoice_ID":open_df.invoice_id_lookup.astype(str).values,
      "Due_Date":open_df.due_date.dt.strftime("%Y-%m-%d").values,
      "Predicted_Delay_Days":np.round(open_pred,2),
      "Expected_Payment_Date":(open_df.due_date+pd.to_timedelta(np.rint(open_pred),unit="D")).dt.strftime("%Y-%m-%d").values,
      "Predicted_Delay_Bucket":[make_bucket(x) for x in open_pred],"Currency":open_df.currency.astype(str).values})
    if classifier_ok:
        prob_bundle=clf_bundle.get("sigmoid_calibration_candidate") if clf_bundle.get("probability_method_selected")=="sigmoid" else clf_bundle.get("isotonic_calibration_candidate") if clf_bundle.get("probability_method_selected")=="isotonic" else clf_bundle["model"]
        probs=prob_bundle.predict_proba(df.loc[open_df.index,cfeatures])[:,1]
        open_rows["Late_Probability_Pct"]=np.round(probs*100,2)
    else: open_rows["Late_Probability_Pct"]=np.nan
    # private prediction output includes Invoice ID as assignment asks; anonymized example file separately.
    open_rows.to_csv(out/"open_invoice_expected_payment_predictions.csv",index=False)
    anon=open_rows.copy(); anon["Invoice_ID"]=anon["Invoice_ID"].map(lambda x: hashlib.sha256(x.encode()).hexdigest()[:12].upper())
    anon.rename(columns={"Invoice_ID":"Invoice_Reference"},inplace=True)
    anon.to_csv(out/"open_invoice_dashboard_feed_anonymized.csv",index=False)
    # Save model bundle and data/lookup index for reusable function.
    model_bundle={"model":selected_model,"preprocessor":prep,"features":FEATURES,"numeric_features":NUM,"categorical_features":CAT,
      "selected_model":selected_name,"target_transformed_signed_log":target_transformed,"thresholds_by_currency":thresholds,"global_amount_thresholds":fallback,
      "prediction_target":"delay_days = (clear_date - due_in_date).days; early<0, on-time=0, late>0",
      "train_end":"2019-10-26","validation_end":"2019-12-31","random_state":RANDOM_STATE,
      "classifier_bundle":clf_bundle if classifier_ok else None,"classifier_available":classifier_ok}
    model_dir = Path(out).parent.parent / "models"; model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle,model_dir/"week5_delay_regression_bundle.joblib",compress=3)
    # compact lookup index contains all feature values and dates/IDs; private data, do not publish publicly.
    lookup_cols=["invoice_id_lookup","due_date"]+FEATURES
    df[lookup_cols].to_pickle(out/"private_invoice_lookup_index.pkl")
    # metadata
    split_counts={"train":len(train),"validation":len(val),"test":len(test),"open_scoring":len(open_df),"payment_before_invoice_excluded":int(df.payment_before_invoice_flag.sum())}
    metrics={"target_distribution_train":train.delay_days.describe(percentiles=[.01,.05,.25,.5,.75,.9,.95,.99]).to_dict(),
      "target_distribution_test":test.delay_days.describe().to_dict(),"split_counts":split_counts,
      "selected_model":selected_name,"selected_test_metrics":chosen_test,
      "validation_metrics":val_metrics.to_dict(orient="records"),"test_metrics":test_metrics.to_dict(orient="records"),
      "classifier_integration":classifier_message,"classifier_available":classifier_ok,
      "train_dates":[str(train.invoice_date.min().date()),str(train.invoice_date.max().date())],
      "validation_dates":[str(val.invoice_date.min().date()),str(val.invoice_date.max().date())],
      "test_dates":[str(test.invoice_date.min().date()),str(test.invoice_date.max().date())],
      "delay_bucket_counts_test_actual":buckets.Actual.to_dict(),"delay_bucket_counts_test_predicted":buckets.Predicted.to_dict(),
      "test_residual_mean":float(np.mean(residual)),"test_residual_median":float(np.median(residual)),
      "mean_baseline_test_mae":float(test_metrics.loc[test_metrics.model=="Mean baseline","MAE"].iloc[0]),
      "median_baseline_test_mae":float(test_metrics.loc[test_metrics.model=="Median baseline","MAE"].iloc[0]),
      "skew_treatment_experiment":"Gradient Boosting with signed-log target; inverse transform sign(y)*expm1(abs(y)); compared on original-day MAE/RMSE/R2. No clipping applied; extremes retained.",
      "currency_analysis_warning":"CAD and USD invoice amounts are modeled with currency as a categorical feature; no currency conversion is performed.",
      "country_analysis_warning":"Country is unavailable in the provided source dataset.",
      "features":FEATURES}
    (out/"week5_metrics.json").write_text(json.dumps(metrics,indent=2,default=str))
    return metrics

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); ap.add_argument('--week4-model',default=None)
    a=ap.parse_args(); print(json.dumps(main(a.input,a.output,a.week4_model),indent=2,default=str))
