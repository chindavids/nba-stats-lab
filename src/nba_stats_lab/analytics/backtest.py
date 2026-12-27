import json
import numpy as np
import pandas as pd
from rich.console import Console
from xgboost import XGBClassifier, XGBRegressor

from nba_stats_lab.analytics.ml_pipeline import _chronological_split, predict_sigma
from nba_stats_lab.analytics.feature_extraction import probability_over_line
from nba_stats_lab.config import DATASET_PATH, MODELS_DIR

console = Console()


def run_backtest(stat: str = "pts", top_k_list=(5, 10, 20)):
    """Runs chronological test-set audit for a trained stat model."""
    meta_path = MODELS_DIR / f"nba_{stat}_meta.json"
    proj_path = MODELS_DIR / f"nba_{stat}_proj.json"
    clf_path = MODELS_DIR / f"nba_{stat}_over_avg.json"
    min_path = MODELS_DIR / "nba_minutes_proj.json"

    if not DATASET_PATH.exists() or not meta_path.exists():
        console.print("[red]Dataset or trained model missing. Run --build and --train first.[/red]")
        return

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    df = pd.read_parquet(DATASET_PATH)
    _, test_df, split_date = _chronological_split(df, train_frac=0.75)

    min_model = XGBRegressor()
    min_model.load_model(str(min_path))
    test_df["pred_min"] = np.clip(min_model.predict(test_df[meta["min_feature_cols"]]), 0.0, 48.0)

    reg = XGBRegressor()
    reg.load_model(str(proj_path))
    preds = np.maximum(0.0, reg.predict(test_df[meta["feature_cols"]]))
    sigmas = predict_sigma(meta, preds)
    lines = test_df[f"{stat}_season_mean"].to_numpy(dtype=np.float64)
    actuals = test_df[f"target_{stat}"].to_numpy(dtype=np.float64)

    clf = XGBClassifier()
    clf.load_model(str(clf_path))
    p_clf = clf.predict_proba(test_df[meta["feature_cols"]])[:, 1]
    p_dist = np.array(
        [
            probability_over_line(stat, float(preds[i]), float(lines[i]), float(sigmas[i]), meta.get("nb_alpha"))
            for i in range(len(preds))
        ]
    )

    eval_df = test_df[["game_date"]].copy()
    eval_df["hit"] = (actuals >= lines).astype(int)
    eval_df["p_dist"] = p_dist
    eval_df["p_clf"] = p_clf

    console.print(
        f"[cyan]Backtest {stat.upper()} (dates >= {split_date}, {len(eval_df):,} rows, "
        f"base hit rate {eval_df['hit'].mean():.3%})[/cyan]"
    )
    for col, label in (("p_dist", "Dist"), ("p_clf", "Clf")):
        for k in top_k_list:
            top_k = (
                eval_df.sort_values(["game_date", col], ascending=[True, False])
                .groupby("game_date")
                .head(k)
            )
            console.print(
                f"  {label} Top-{k}/day: {top_k['hit'].mean():.3%} ({int(top_k['hit'].sum())}/{len(top_k)})"
            )
