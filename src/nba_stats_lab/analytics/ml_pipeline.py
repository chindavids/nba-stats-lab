import argparse
import json
import time
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from xgboost import XGBClassifier, XGBRegressor

from nba_stats_lab.analytics.arena_factors import build_empirical_arena_factors
from nba_stats_lab.analytics.feature_extraction import (
    build_feature_matrix,
    load_regular_season_tables,
    probability_over_line,
    stat_feature_cols,
)
from nba_stats_lab.config import DATASET_PATH, MODELS_DIR
from nba_stats_lab.ingest.scoring import MODEL_TARGET_STATS, TARGET_STATS

console = Console()


def _season_range(start_date: str, end_date: str) -> List[int]:
    s_start = int(start_date[:4]) + (1 if int(start_date[4:6]) >= 10 else 0)
    s_end = int(end_date[:4]) + (1 if int(end_date[4:6]) >= 10 else 0)
    return list(range(max(2017, s_start - 1), s_end + 1))


def _chronological_split(df: pd.DataFrame, train_frac: float = 0.75) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    df_sorted = df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    unique_dates = sorted(df_sorted["game_date"].unique())
    split_idx = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * train_frac)))
    split_date = unique_dates[split_idx]
    return (
        df_sorted[df_sorted["game_date"] < split_date].copy(),
        df_sorted[df_sorted["game_date"] >= split_date].copy(),
        split_date,
    )


def _compute_recency_weights(
    season_years: pd.Series, half_life_seasons: Optional[float]
) -> Optional[np.ndarray]:
    if not half_life_seasons or half_life_seasons <= 0:
        return None
    max_s = float(season_years.max())
    age = max_s - season_years.to_numpy(dtype=np.float64)
    return np.power(0.5, age / half_life_seasons)


def _build_oof_minutes_predictions(
    train_df: pd.DataFrame, min_cols: List[str], n_folds: int = 5
) -> np.ndarray:
    """
    Strictly chronological expanding-window OOF predictions for Stage 1 minutes model.
    Earlier rows receive prior rolling average `min_l10` so zero in-sample leakage occurs.
    """
    oof = train_df["min_l10"].to_numpy(dtype=np.float64).copy()
    dates = sorted(train_df["game_date"].unique())
    if len(dates) < n_folds + 2:
        return oof

    fold_edges = np.linspace(0, len(dates), n_folds + 2, dtype=int)[1:]
    for i in range(len(fold_edges) - 1):
        val_start = dates[fold_edges[i]]
        val_end = dates[fold_edges[i + 1]] if i + 1 < len(fold_edges) - 1 else "99999999"
        tr_mask = train_df["game_date"] < val_start
        va_mask = (train_df["game_date"] >= val_start) & (train_df["game_date"] < val_end)
        if tr_mask.sum() < 200 or va_mask.sum() == 0:
            continue
        reg = XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_lambda=2.0,
            random_state=42,
        )
        reg.fit(train_df.loc[tr_mask, min_cols], train_df.loc[tr_mask, "target_minutes"])
        oof[va_mask.to_numpy()] = np.clip(
            reg.predict(train_df.loc[va_mask, min_cols]), 0.0, 48.0
        )
    return oof


def _fit_dispersion(stat: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Fits residual dispersion parameters strictly on training predictions."""
    dist = TARGET_STATS[stat]["distribution"]
    y_pred_safe = np.maximum(1e-4, y_pred)
    if dist == "negbin":
        # Method-of-moments overdispersion alpha where Var(Y) = mu + alpha * mu^2
        sq_err = (y_true - y_pred_safe) ** 2
        numer = np.mean(sq_err - y_pred_safe)
        denom = np.mean(y_pred_safe ** 2)
        alpha = float(max(0.0, numer / denom)) if denom > 0 else 0.0
        return {"distribution": "negbin", "nb_alpha": round(alpha, 5), "sigma_global": float(np.std(y_true - y_pred))}

    # Heteroscedastic linear-in-pred scale: sigma(mu) = a + b * mu
    abs_err = np.abs(y_true - y_pred_safe)
    # MAD-like scale calibrated to Normal (sqrt(pi/2) * E[|e|])
    bins = np.quantile(y_pred_safe, np.linspace(0, 1, 6))
    xs, ys = [], []
    for i in range(len(bins) - 1):
        mask = (y_pred_safe >= bins[i]) & (y_pred_safe <= bins[i + 1])
        if mask.sum() >= 30:
            xs.append(float(np.mean(y_pred_safe[mask])))
            ys.append(float(np.std(y_true[mask] - y_pred_safe[mask])))
    if len(xs) >= 2:
        slope, intercept = np.polyfit(xs, ys, 1)
        intercept = float(max(0.5, intercept))
        slope = float(max(0.0, slope))
    else:
        intercept = float(max(0.5, np.std(y_true - y_pred_safe)))
        slope = 0.0
    return {
        "distribution": "normal",
        "sigma_intercept": round(intercept, 4),
        "sigma_slope": round(slope, 4),
        "sigma_global": round(float(np.std(y_true - y_pred_safe)), 4),
    }


def predict_sigma(meta: dict, y_pred: np.ndarray) -> np.ndarray:
    if meta.get("distribution") == "negbin":
        return np.full_like(y_pred, float(meta.get("sigma_global", 1.0)), dtype=np.float64)
    a = float(meta.get("sigma_intercept", meta.get("sigma_global", 2.0)))
    b = float(meta.get("sigma_slope", 0.0))
    return np.maximum(0.5, a + b * np.maximum(0.0, y_pred))


def build_dataset(start_date: str, end_date: str):
    """Builds the leak-free Parquet dataset spanning start_date..end_date (regular season only)."""
    t0 = time.time()
    seasons = _season_range(start_date, end_date)
    console.print(f"[cyan]Loading regular-season tables for seasons {seasons}...[/cyan]")
    df_pgl, df_tgs = load_regular_season_tables(seasons)
    if df_pgl.empty:
        console.print("[yellow]No regular-season PlayerGameLog rows found. Run boxscore ingest first.[/yellow]")
        return

    target_rows = df_pgl[
        (df_pgl["game_date"] >= start_date)
        & (df_pgl["game_date"] <= end_date)
        & (~df_pgl["dnp"])
        & (df_pgl["minutes"] > 0)
    ].copy()
    if target_rows.empty:
        console.print(f"[yellow]No active player-games found in {start_date}..{end_date}.[/yellow]")
        return

    console.print(
        f"[cyan]Building features for {len(target_rows):,} player-games across "
        f"{len(MODEL_TARGET_STATS)} stats...[/cyan]"
    )
    arena_factors = build_empirical_arena_factors(
        sorted(target_rows["season_year"].unique().tolist())
    )
    df_feat = build_feature_matrix(
        df_pgl, df_tgs, target_rows, stats=MODEL_TARGET_STATS, arena_factors=arena_factors
    )
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(DATASET_PATH, index=False)
    console.print(
        f"[bold green]Saved {len(df_feat):,} rows ({df_feat['game_date'].min()}..{df_feat['game_date'].max()}) "
        f"to {DATASET_PATH} in {time.time() - t0:.1f}s[/bold green]"
    )


def train_models(
    stat: str = "all",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    recency_half_life: Optional[float] = None,
):
    if not DATASET_PATH.exists():
        console.print(f"[red]Dataset not found at {DATASET_PATH}. Run --build first.[/red]")
        return

    df = pd.read_parquet(DATASET_PATH)
    if start_date:
        df = df[df["game_date"] >= start_date]
    if end_date:
        df = df[df["game_date"] <= end_date]
    df = df.copy()

    train_df, test_df, split_date = _chronological_split(df, train_frac=0.75)
    console.print(
        f"[cyan]Train: {train_df['game_date'].min()}..{train_df['game_date'].max()} ({len(train_df):,} rows) | "
        f"Test: {test_df['game_date'].min()}..{test_df['game_date'].max()} ({len(test_df):,} rows, split >= {split_date})[/cyan]"
    )

    sample_weights = _compute_recency_weights(train_df["season_year"], recency_half_life)

    # Stage 1: Minutes projection with strictly chronological OOF on train
    min_cols = stat_feature_cols("minutes", include_pred_min=False)
    console.print("\n[bold cyan]Stage 1: Training Minutes Projection (chronological OOF)...[/bold cyan]")
    train_df["pred_min"] = _build_oof_minutes_predictions(train_df, min_cols)
    min_model = XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=15,
        reg_lambda=2.0,
        random_state=42,
    )
    min_model.fit(train_df[min_cols], train_df["target_minutes"], sample_weight=sample_weights)
    test_df["pred_min"] = np.clip(min_model.predict(test_df[min_cols]), 0.0, 48.0)

    min_mae = mean_absolute_error(test_df["target_minutes"], test_df["pred_min"])
    min_base_mae = mean_absolute_error(test_df["target_minutes"], test_df["min_season"])
    console.print(
        f"Minutes MAE: [green]{min_mae:.3f}[/green] (vs. season-avg baseline {min_base_mae:.3f})"
    )
    min_model.save_model(str(MODELS_DIR / "nba_minutes_proj.json"))

    stats_to_train = MODEL_TARGET_STATS if stat == "all" else [stat]
    for st in stats_to_train:
        if st not in MODEL_TARGET_STATS:
            console.print(f"[red]Unknown stat: {st}[/red]")
            continue

        f_cols = stat_feature_cols(st, include_pred_min=True)
        y_tr = train_df[f"target_{st}"].to_numpy(dtype=np.float64)
        y_te = test_df[f"target_{st}"].to_numpy(dtype=np.float64)
        base_line_te = test_df[f"{st}_season_mean"].to_numpy(dtype=np.float64)

        reg = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=42,
        )
        reg.fit(train_df[f_cols], y_tr, sample_weight=sample_weights)
        tr_pred = np.maximum(0.0, reg.predict(train_df[f_cols]))
        te_pred = np.maximum(0.0, reg.predict(test_df[f_cols]))

        mae = mean_absolute_error(y_te, te_pred)
        rmse = float(np.sqrt(mean_squared_error(y_te, te_pred)))
        base_mae = mean_absolute_error(y_te, base_line_te)
        base_rmse = float(np.sqrt(mean_squared_error(y_te, base_line_te)))

        disp_meta = _fit_dispersion(st, y_tr, tr_pred)
        sigmas_te = predict_sigma(disp_meta, te_pred)
        p_over_dist = np.array(
            [
                probability_over_line(
                    st,
                    float(te_pred[i]),
                    float(base_line_te[i]),
                    float(sigmas_te[i]),
                    disp_meta.get("nb_alpha"),
                )
                for i in range(len(te_pred))
            ]
        )

        # Direct benchmark classifier (binary:logistic, NO scale_pos_weight)
        y_tr_bin = (y_tr >= train_df[f"{st}_season_mean"].to_numpy(dtype=np.float64)).astype(int)
        y_te_bin = (y_te >= base_line_te).astype(int)
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        clf.fit(train_df[f_cols], y_tr_bin, sample_weight=sample_weights)
        p_over_clf = clf.predict_proba(test_df[f_cols])[:, 1]

        auc_dist = roc_auc_score(y_te_bin, p_over_dist)
        ll_dist = log_loss(y_te_bin, np.clip(p_over_dist, 1e-6, 1 - 1e-6))
        bs_dist = brier_score_loss(y_te_bin, p_over_dist)

        auc_clf = roc_auc_score(y_te_bin, p_over_clf)
        ll_clf = log_loss(y_te_bin, np.clip(p_over_clf, 1e-6, 1 - 1e-6))
        bs_clf = brier_score_loss(y_te_bin, p_over_clf)

        console.print(f"\n[bold green]=== {st.upper()} ===[/bold green]")
        console.print(
            f"  Proj MAE: {mae:.3f} (base {base_mae:.3f}) | RMSE: {rmse:.3f} (base {base_rmse:.3f})"
        )
        console.print(
            f"  Dist P(>=avg): AUC={auc_dist:.4f} LogLoss={ll_dist:.4f} Brier={bs_dist:.4f} "
            f"MeanProb={p_over_dist.mean():.3%} HitRate={y_te_bin.mean():.3%}"
        )
        console.print(
            f"  Clf  P(>=avg): AUC={auc_clf:.4f} LogLoss={ll_clf:.4f} Brier={bs_clf:.4f} "
            f"MeanProb={p_over_clf.mean():.3%} HitRate={y_te_bin.mean():.3%}"
        )

        eval_df = test_df[["game_date"]].copy()
        eval_df["hit"] = y_te_bin
        eval_df["prob"] = p_over_clf
        for k in (5, 10, 20):
            top_k = (
                eval_df.sort_values(["game_date", "prob"], ascending=[True, False])
                .groupby("game_date")
                .head(k)
            )
            console.print(
                f"  Top-{k}/day (clf): {top_k['hit'].mean():.3%} ({int(top_k['hit'].sum())}/{len(top_k)})"
            )

        reg.save_model(str(MODELS_DIR / f"nba_{st}_proj.json"))
        clf.save_model(str(MODELS_DIR / f"nba_{st}_over_avg.json"))
        meta = {
            "stat": st,
            "feature_cols": f_cols,
            "min_feature_cols": min_cols,
            "split_date": split_date,
            "recency_half_life": recency_half_life,
            **disp_meta,
            "metrics": {
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "base_mae": round(base_mae, 4),
                "base_rmse": round(base_rmse, 4),
                "dist_auc": round(auc_dist, 4),
                "dist_logloss": round(ll_dist, 4),
                "dist_brier": round(bs_dist, 4),
                "clf_auc": round(auc_clf, 4),
                "clf_logloss": round(ll_clf, 4),
                "clf_brier": round(bs_clf, 4),
                "test_hit_rate": round(float(y_te_bin.mean()), 4),
            },
        }
        (MODELS_DIR / f"nba_{st}_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--stat", type=str, default="all")
    parser.add_argument("--start", type=str, default="20171017")
    parser.add_argument("--end", type=str, default="20270630")
    parser.add_argument("--recency-half-life", type=float, default=None)
    args = parser.parse_args()

    if args.build:
        build_dataset(args.start, args.end)
    if args.train:
        train_models(
            stat=args.stat,
            start_date=args.start if not args.build else None,
            end_date=args.end if not args.build else None,
            recency_half_life=args.recency_half_life,
        )
    if not args.build and not args.train:
        console.print("Please specify --build or --train")
