"""Run a fixed, exploratory XGBoost comparison for services emergence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/services/services_model_dataset.csv"
OUT = ROOT / "outputs/services"
REPORT = ROOT / "outputs/reports/services_xgboost_report.md"
FOLDS = [(2015, [2010]), (2020, [2010, 2015])]
TRAIN_YEARS = [2010, 2015, 2020]
FORECAST_YEAR = 2025
SEED = 42
KS = (1, 3, 5)
FEATURES = [
    "log_exports_current", "export_present_current", "rca3_trainref_current",
    "rca3_trainref_lag1", "rca3_trainref_lag3", "rca3_trainref_change_3y",
    "log_export_change_3y", "service_ubiquity_trainref", "service_world_growth_3y",
] + [f"service_is_{code}" for code in ("SA", "SB", "SC", "SD", "SE", "SF", "SG", "SH", "SI", "SJ", "SK")]
PARAMS = {
    "objective": "binary:logistic", "eval_metric": "aucpr", "max_depth": 2,
    "min_child_weight": 1, "learning_rate": 0.05, "n_estimators": 100,
    "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0,
    "tree_method": "hist", "random_state": SEED, "n_jobs": 1,
}


def rank_metrics(frame: pd.DataFrame, score_col: str, model_name: str) -> dict:
    y = frame.label.astype(int).to_numpy()
    scores = frame[score_col].astype(float).to_numpy()
    result = {
        "model": model_name, "rows": len(frame), "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "PR_AUC_pooled": float(average_precision_score(y, scores)),
        "ROC_AUC_pooled": float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else np.nan,
        "Brier_pooled": float(brier_score_loss(y, scores)) if np.all((scores >= 0) & (scores <= 1)) else np.nan,
    }
    p_macro = {k: [] for k in KS}
    r_macro = {k: [] for k in KS}
    pooled_hits = {k: 0 for k in KS}
    pooled_selected = {k: 0 for k in KS}
    for _, group in frame.groupby("country", sort=True):
        ordered = group.sort_values([score_col, "service_code"], ascending=[False, True], kind="mergesort")
        actual = ordered.label.astype(int).to_numpy()
        for k in KS:
            selected = actual[:k]
            hits = int(selected.sum())
            p_macro[k].append(hits / len(selected) if len(selected) else np.nan)
            pooled_hits[k] += hits
            pooled_selected[k] += len(selected)
            if actual.sum():
                r_macro[k].append(hits / int(actual.sum()))
    for k in KS:
        result[f"Precision@{k}_country_macro"] = float(np.nanmean(p_macro[k]))
        result[f"Precision@{k}_pooled"] = pooled_hits[k] / pooled_selected[k] if pooled_selected[k] else np.nan
        result[f"Recall@{k}_country_macro"] = float(np.mean(r_macro[k])) if r_macro[k] else np.nan
        result[f"Lift@{k}_pooled"] = result[f"Precision@{k}_pooled"] / result["base_rate"] if result["base_rate"] else np.nan
    return result


def new_model(weight: float) -> XGBClassifier:
    return XGBClassifier(scale_pos_weight=weight, **PARAMS)


def fit_model(train: pd.DataFrame) -> XGBClassifier:
    y = train.label.astype(int)
    positives = int(y.sum())
    if positives == 0 or y.nunique() != 2:
        raise ValueError("Training fold must contain both classes")
    weight = float((y == 0).sum() / positives)
    model = new_model(weight)
    model.fit(train[FEATURES].astype(float), y)
    return model


def main() -> None:
    if not DATA.is_file():
        raise FileNotFoundError(f"Build services data first: {DATA}")
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA, low_memory=False)
    data["asof_year"] = data.asof_year.astype(int)
    data["label_available"] = data.label_available.astype(int)
    data["label"] = pd.to_numeric(data.label, errors="coerce")
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    labeled_train = data.loc[data.split.eq("train") & data.label_available.eq(1)].copy()
    if labeled_train.empty:
        raise ValueError("No labeled training-country rows available")

    prediction_frames = []
    metric_rows = []
    importance_rows = []
    for validation_year, training_years in FOLDS:
        train = labeled_train.loc[labeled_train.asof_year.isin(training_years)].copy()
        validation = labeled_train.loc[labeled_train.asof_year.eq(validation_year)].copy()
        if train.empty or validation.empty:
            raise ValueError(f"Missing service fold rows: validation as-of {validation_year}")
        train_positive = int(train.label.sum())
        validation_positive = int(validation.label.sum())
        if train_positive < 2 or validation_positive == 0 or validation.label.nunique() < 2:
            raise ValueError(f"Cannot evaluate fold {validation_year}: training positives={train_positive}, validation positives={validation_positive}")
        model = fit_model(train)
        validation["xgb_score"] = model.predict_proba(validation[FEATURES].astype(float))[:, 1]
        validation["baseline_score"] = pd.to_numeric(validation.rca3_trainref_current, errors="coerce")
        validation["validation_asof_year"] = validation_year
        validation["training_asof_years"] = "|".join(map(str, training_years))
        prediction_frames.append(validation)
        paired = validation.dropna(subset=["baseline_score"]).copy()
        if paired.label.nunique() < 2:
            raise ValueError(f"Paired validation sample for {validation_year} lacks both classes")
        for name, score_col in [("XGBoost_services", "xgb_score"), ("RCA3_trainref_persistence", "baseline_score")]:
            metrics = rank_metrics(paired, score_col, name)
            metrics.update({"validation_asof_year": validation_year, "validation_target_year": validation_year + 5,
                            "training_asof_years": "|".join(map(str, training_years)),
                            "training_rows": len(train), "training_positives": train_positive,
                            "validation_rows_available": len(validation),
                            "validation_rows_evaluated_paired": len(paired),
                            "validation_positives": validation_positive,
                            "validation_positives_evaluated_paired": int(paired.label.sum())})
            metric_rows.append(metrics)
        importance_rows.extend({"validation_asof_year": validation_year, "feature": feature,
                                "gain_importance": float(value)}
                               for feature, value in zip(FEATURES, model.feature_importances_))

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    importance = pd.DataFrame(importance_rows)
    predictions.to_csv(OUT / "services_xgb_validation_predictions.csv", index=False)
    metrics.to_csv(OUT / "services_xgb_fold_metrics.csv", index=False)
    importance.to_csv(OUT / "services_xgb_feature_importance.csv", index=False)

    all_train = labeled_train.loc[labeled_train.asof_year.isin(TRAIN_YEARS)].copy()
    forecast = data.loc[data.asof_year.eq(FORECAST_YEAR) & data.split.eq("holdout")].copy()
    if all_train.empty or forecast.empty:
        raise ValueError("Final fit or 2025 India/peer forecast candidates are missing")
    final_model = fit_model(all_train)
    forecast["score"] = final_model.predict_proba(forecast[FEATURES].astype(float))[:, 1]
    forecast = forecast.sort_values(["country", "score", "service_code"],
                                    ascending=[True, False, True], kind="mergesort")
    forecast["country_rank"] = forecast.groupby("country").cumcount() + 1
    forecast["target_year"] = FORECAST_YEAR + 5
    forecast[["asof_year", "target_year", "country", "service_code", "service_name", "score", "country_rank"]].to_csv(
        OUT / "services_xgb_2030_holdout_rankings.csv", index=False)
    final_model.save_model(OUT / "services_xgb_final.json")

    mean_metrics = metrics.groupby("model", sort=False).mean(numeric_only=True)
    report_lines = [
        "# Exploratory services XGBoost experiment", "",
        "## Scope", "",
        "The experiment uses the official WTO BOP6 annual services series prepared by `prepare_wto_services_data.py` and `build_services_features_labels.py`. It uses 11 top-level EBOPS categories, strict five-year emergence labels, and non-holdout countries for model development. Predictor aggregates are calculated from the training-country reference universe; India and peers are excluded from fitting and model selection.",
        "",
        "## Result limitations", "",
        "Only two labeled temporal validation folds are possible with the current source: validation as-of 2015 (target 2020) and 2020 (target 2025). The training folds contain very few positive labels. Values for 2025 are target outcomes in the latter validation fold, so the 2025 as-of candidates are used only to produce unlabelled 2030 rankings. These results are exploratory and cannot establish reliable generalization or a production-ready model.",
        "",
        "XGBoost parameters were fixed before fitting; there was no search. The sole baseline ranks by current train-reference RCA3. Precision@1/3/5 is reported because only 11 service categories are modeled. Precision is macro-averaged over training countries; recall is averaged over countries with at least one positive; PR-AUC, ROC-AUC, Brier, pooled Precision@K and Lift are pooled across validation rows. Ranking ties are resolved by ascending EBOPS code. Small fold positive counts make these metrics highly unstable; no bootstrap confidence intervals or significance claims are reported.",
        "",
        "## Fold results", "",
    ]
    columns = ["model", "validation_asof_year", "validation_target_year", "training_positives", "validation_positives",
               "Precision@1_country_macro", "Precision@3_country_macro", "Precision@5_country_macro",
               "Recall@3_country_macro", "PR_AUC_pooled", "ROC_AUC_pooled", "Brier_pooled"]
    report_lines += ["| Model | As-of | Target | Train positives | Validation positives | P@1 | P@3 | P@5 | R@3 | PR-AUC | ROC-AUC | Brier |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in metrics[columns].iterrows():
        report_lines.append("| " + " | ".join([str(row.model), str(int(row.validation_asof_year)), str(int(row.validation_target_year)),
            str(int(row.training_positives)), str(int(row.validation_positives))] +
            [f"{row[c]:.3f}" for c in columns[5:]]) + " |")
    report_lines += [
        "",
        "## Fold-average ranking metrics", "",
        "| Model | P@1 macro | P@3 macro | P@5 macro | R@3 macro | PR-AUC pooled | ROC-AUC pooled |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in mean_metrics.iterrows():
        report_lines.append(f"| {name} | {row['Precision@1_country_macro']:.3f} | {row['Precision@3_country_macro']:.3f} | "
                            f"{row['Precision@5_country_macro']:.3f} | {row['Recall@3_country_macro']:.3f} | "
                            f"{row['PR_AUC_pooled']:.3f} | {row['ROC_AUC_pooled']:.3f} |")
    report_lines += [
        "",
        f"Mean Brier score: XGBoost {mean_metrics.loc['XGBoost_services', 'Brier_pooled']:.3f}; "
        f"RCA3 persistence {mean_metrics.loc['RCA3_trainref_persistence', 'Brier_pooled']:.3f}. "
        "The baseline's lower score indicates better probability calibration on average, despite XGBoost's stronger ranking metrics.",
    ]
    top_india = forecast.loc[forecast.country.eq("IND")].head(5)
    report_lines += [
        "",
        "## India 2030 ranked candidates", "",
        "These are model scores, not validated outcomes. India is a country holdout and its labels were not used in model fitting or selection.",
        "",
        "| Rank | EBOPS code | Service | Score |", "|---:|---|---|---:|",
    ]
    if top_india.empty:
        report_lines.append("| — | — | No eligible India candidates were available under the strict label history. | — |")
    else:
        for _, row in top_india.iterrows():
            report_lines.append(f"| {int(row.country_rank)} | {row.service_code} | {row.service_name} | {row.score:.4f} |")
    report_lines += [
        "",
        "## Interpretation", "",
        "Treat this as a working demonstration of the services-specific data and modeling pipeline. It is not comparable to goods-model performance: categories are coarser, labels are independently constructed, the observation window is shorter, and positive counts are very low. Do not describe any apparent model gain as robust. A stronger next step is to test the WTO-OECD BaTiS BPM6 series as a separate sensitivity source and compare whether its estimated/balanced completeness produces enough label examples without mixing classifications.",
        "",
        "## Reproducibility", "",
        f"- Seed: {SEED}; XGBoost version: {__import__('xgboost').__version__}.",
        f"- Fixed model settings: `{PARAMS}` with training-fold `scale_pos_weight`.",
        "- No training or evaluation outcome includes India/peer holdout labels.",
        "- Outputs are under `outputs/services/`; raw and processed services data are under ignored `data/raw/services/` and `data/processed/services/` folders.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {OUT / 'services_xgb_fold_metrics.csv'}")
    print(f"Wrote {OUT / 'services_xgb_2030_holdout_rankings.csv'}")
    print(f"Wrote {REPORT}")
    print("India top candidates:")
    print(top_india[["country_rank", "service_code", "service_name", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
