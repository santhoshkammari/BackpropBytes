"""Reference solution for the Part 04 capstone: term-deposit targeting.

Usage:
    python run.py                  # downloads bank-full.csv once, then runs
    python run.py --csv path.csv    # use a local copy of bank-full.csv
    python run.py --quick          # skip kNN (the slowest model)

Writes results.md next to this file: every number quoted on the capstone page.
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SEED = 0
TARGET, LEAKY = "y", "duration"
NUM = ["age", "balance", "day", "campaign", "previous", "days_since_contact"]
BIN = ["contacted_before"]
CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]


def load(csv):
    if csv:
        return pd.read_csv(csv, sep=";")
    path = Path("bank-full.csv")
    if not path.exists():
        raw = urllib.request.urlopen(DATA_URL, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
                path.write_bytes(inner.read("bank-full.csv"))
    return pd.read_csv(path, sep=";")


def xy(df, with_duration=False):
    """Features a call-centre planner has before the call, plus the label."""
    X = df.drop(columns=[TARGET]).copy()
    X["contacted_before"] = (X["pdays"] != -1).astype(int)
    X["days_since_contact"] = X["pdays"].clip(lower=0)  # 0 = never contacted before
    X = X.drop(columns=["pdays"])
    if not with_duration:
        X = X.drop(columns=[LEAKY])
    return X, (df[TARGET] == "yes").astype(int)


def prep(num=NUM):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, num), ("bin", "passthrough", BIN), ("cat", categorical, CAT)])


def pipe(model, num=NUM):
    return Pipeline([("prep", prep(num)), ("model", model)])


def zoo(quick=False):
    models = {
        "dummy (prior)": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=2000),
        "logistic (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "naive bayes": GaussianNB(),
        "decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=SEED),
        "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
                                               n_jobs=-1, random_state=SEED),
        "hist gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                                                 l2_regularization=1.0, random_state=SEED),
    }
    if not quick:
        models["kNN (k=25)"] = KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1)
    return models


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ap = average_precision_score(y, p)
    return dict(roc_auc=roc_auc_score(y, p), ap=ap, ap_lift=ap / y.mean(),accuracy=accuracy_score(y, p >= 0.5),
                brier=brier_score_loss(y, p))


def precision_at(y, p, k):
    order = np.argsort(-np.asarray(p))[:k]
    return float(np.asarray(y)[order].mean())


def cv(X, y, folds, model, num=NUM):
    aucs, aps = [], []
    for tr, te in folds.split(X, y):
        f = pipe(model, num).fit(X.iloc[tr], y.iloc[tr])
        p = f.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], p))
        aps.append(average_precision_score(y.iloc[te], p))
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(aps))


def bootstrap(y, p, n=500, seed=SEED):
    """95% interval for AUC and AP: one test window is one draw."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    aucs, aps = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        aucs.append(roc_auc_score(y[s], p[s]))
        aps.append(average_precision_score(y[s], p[s]))
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(aps, [2.5, 97.5])


def calibration(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == edges[-1] else p < hi)
        if m.sum():
            rows.append(dict(bin=f"{lo:.2f}-{hi:.2f}", n=int(m.sum()), predicted=p[m].mean(), observed=y[m].mean()))
    t = pd.DataFrame(rows)
    ece = float((t.n * (t.predicted - t.observed).abs()).sum() / t.n.sum())
    return t, ece


def source_feature(name):
    kind, rest = name.split("__", 1)
    return rest.split("_")[0] if kind == "cat" else rest


def table(df):
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    df = load(args.csv)
    X, y = xy(df)
    n = len(df)
    a, b = int(0.6 * n), int(0.8 * n)
    Xtr, ytr, Xval, yval, Xte, yte = X.iloc[:a], y.iloc[:a], X.iloc[a:b], y.iloc[a:b], X.iloc[b:], y.iloc[b:]
    out = ["# Reference solution results", "",
           f"`bank-full.csv`: {n} rows x {df.shape[1]} columns, {y.sum()} subscriptions ({y.mean():.1%}), "
           f"{df.duplicated().sum()} duplicate rows, {int(df.isna().sum().sum())} missing cells.",
           f"Chronological split: train {len(Xtr)}, validation {len(Xval)}, test {len(Xte)} rows.",
           f"Positive rate: train {ytr.mean():.1%}, validation {yval.mean():.1%}, test {yte.mean():.1%}.", ""]

    # ----- leakage ablation: same model, with and without the post-call field
    Xd, yd = xy(df, with_duration=True)
    leak = []
    for label, num in [("without duration", NUM), ("with duration", NUM + ["duration"])]:
        auc, sd, ap_ = cv(Xd.iloc[:a], yd.iloc[:a], TimeSeriesSplit(n_splits=4), LogisticRegression(max_iter=2000), num)
        leak.append(dict(features=label, cv_roc_auc=auc, cv_std=sd, cv_ap=ap_))
    out += ["## Leakage ablation (logistic regression, time-ordered CV on train)", "", table(pd.DataFrame(leak)), ""]

    # ----- model comparison: random CV asks 'can it learn', time CV asks 'does it survive time'
    rows = []
    for name, model in zoo(args.quick).items():
        ra, rs, rap = cv(Xtr, ytr, StratifiedKFold(4, shuffle=True, random_state=SEED), model)
        ta, ts, tap = cv(Xtr, ytr, TimeSeriesSplit(n_splits=4), model)
        rows.append(dict(model=name, random_cv_auc=ra, random_cv_std=rs, time_cv_auc=ta, time_cv_std=ts, random_cv_ap=rap, time_cv_ap=tap))
    cv_df = pd.DataFrame(rows).sort_values("random_cv_auc", ascending=False)
    out += ["## Model zoo on the training rows: random CV vs time-ordered CV", "", table(cv_df), ""]

    fitted = {name: pipe(m).fit(Xtr, ytr) for name, m in zoo(args.quick).items()}
    val_rows = [dict(model=name, **metrics(yval, f.predict_proba(Xval)[:, 1])) for name, f in fitted.items()]
    val_df = pd.DataFrame(val_rows).sort_values("roc_auc", ascending=False)
    out += ["## Validation rows (used to choose the model and the cut-off)", "", table(val_df), ""]

    # ----- small tuning pass for the boosting model
    tune = []
    for lr in (0.03, 0.06):
        for leaves in (15, 31):
            m = pipe(HistGradientBoostingClassifier(max_iter=400, learning_rate=lr, max_leaf_nodes=leaves,
                                                    l2_regularization=1.0, random_state=SEED)).fit(Xtr, ytr)
            p = m.predict_proba(Xval)[:, 1]
            tune.append(dict(learning_rate=lr, leaves=leaves, val_roc_auc=roc_auc_score(yval, p), val_ap=average_precision_score(yval, p)))
    tune_df = pd.DataFrame(tune).sort_values("val_roc_auc", ascending=False)
    out += ["## Boosting tuning on the validation rows", "", table(tune_df), ""]

    best_name = val_df.iloc[0]["model"]
    # A 0.003 AUC gap is noise; when models tie, take the one whose probabilities can be used.
    tied = val_df[val_df.roc_auc >= val_df.roc_auc.max() - 0.01]
    best_name = tied.sort_values("brier").iloc[0]["model"]
    best = fitted[best_name]
    pval = best.predict_proba(Xval)[:, 1]
    pte = best.predict_proba(Xte)[:, 1]
    k = int(0.2 * len(yte))
    test_row = pd.DataFrame([dict(model=best_name, **metrics(yte, pte), prevalence=yte.mean(),
                                  prec_at_20=precision_at(yte, pte, k),
                                  recall_at_20=float(np.asarray(yte)[np.argsort(-pte)[:k]].sum() / yte.sum()))])
    auc_ci, ap_ci = bootstrap(np.asarray(yte), pte)
    out += ["## Final model on the untouched test rows (last 20%, later in time)", "", table(test_row),
            f"95% bootstrap interval, 500 resamples: ROC-AUC {auc_ci[0]:.3f} to {auc_ci[1]:.3f}, AP {ap_ci[0]:.3f} to {ap_ci[1]:.3f}", ""]

    # ----- capacity curve and expected value
    cap = pd.DataFrame([dict(capacity=f"{f:.0%}", calls=int(f * len(yte)), precision=precision_at(yte, pte, int(f * len(yte))),
                             lift=precision_at(yte, pte, int(f * len(yte))) / yte.mean()) for f in (0.05, 0.1, 0.2, 0.3, 0.5)])
    out += ["## Ranking at a call-centre capacity (test rows)", "", table(cap), ""]

    profit = []
    for value, cost in [(20, 5), (40, 5), (100, 5), (100, 1)]:
        ts = np.linspace(0.01, 0.99, 99)
        expected = [np.sum(np.where(pval >= t, pval * value - cost, 0)) for t in ts]
        t = float(ts[int(np.argmax(expected))])
        called = pte >= t
        profit.append(dict(value_per_conversion=value, cost_per_call=cost, threshold=t, calls=int(called.sum()),
                           realised_profit=int(yte[called].sum() * value - called.sum() * cost)))
    out += ["## Cut-off from expected value, chosen on validation, scored on test", "", table(pd.DataFrame(profit)), ""]

    cal, ece = calibration(np.asarray(yte), pte)
    out += ["## Calibration on test (ten bins)", "", table(cal), "", f"Expected calibration error: {ece:.3f}", ""]

    # ----- what the model leans on
    sample = Xval.iloc[-2000:]
    prep_fitted = best.named_steps["prep"]
    imp = permutation_importance(best.named_steps["model"], prep_fitted.transform(sample), yval.iloc[-2000:],
                                 n_repeats=5, scoring="roc_auc", random_state=SEED, n_jobs=-1)
    names = prep_fitted.get_feature_names_out()
    by_source = pd.DataFrame({"source": [source_feature(nm) for nm in names], "importance": imp.importances_mean})
    imp_df = by_source.groupby("source", as_index=False).importance.sum().sort_values("importance", ascending=False).head(10)
    out += ["## Permutation importance, summed back to source columns (validation sample)", "", table(imp_df), ""]

    # ----- unsupervised view: customer segments
    seg_cols = ["age", "balance", "campaign", "previous", "contacted_before"]
    scaler = StandardScaler().fit(Xtr[seg_cols])
    km = KMeans(5, n_init=10, random_state=SEED).fit(scaler.transform(Xtr[seg_cols]))
    seg = Xte[seg_cols].copy()
    seg["cluster"] = km.predict(scaler.transform(seg[seg_cols]))
    seg["subscribed"] = yte.values
    seg_df = seg.groupby("cluster").agg(n=("subscribed", "size"), subscribed=("subscribed", "mean"),
                                        age=("age", "mean"), balance=("balance", "mean"),
                                        campaign=("campaign", "mean")).reset_index()
    out += ["## Unsupervised view: k-means segments in the test rows", "", table(seg_df), ""]

    Path(__file__).with_name("results.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
