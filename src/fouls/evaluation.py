from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fouls import models as skill
from fouls.scope import EVAL_LEAGUES, EVAL_SEASON, LEAGUE_NAMES

LEAGUES = EVAL_LEAGUES
SEASON = EVAL_SEASON
TRAIN_FRACTION = 0.65
SEED = 20241
REPLICATES = 2000
MODES = ("expected", "actual")
MODELS = ("B0", "B1", "M1", "M2")
DIAGNOSTIC_MODELS = ("B1", "M2")
MODE_LABELS = {"expected": "expected", "actual": "actual (diagnostic)"}


def league_name(league: int) -> str:
    return LEAGUE_NAMES.get(league, "league")


def interval(estimate: float, low: float, high: float, digits: int = 4) -> str:
    return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def table(header: list[str], body: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in body]


def signed_interval(estimate: float, low: float, high: float) -> str:
    return f"{estimate:+.4f} [{low:+.4f}, {high:+.4f}]"


def run(db_path: Path, leagues: tuple[int, ...] = LEAGUES, season: int = SEASON) -> list[str]:
    rows = skill.load_rows(db_path, leagues, season)
    is_train = skill.train_row_mask(rows, TRAIN_FRACTION)
    cv_scores = skill.tune_shrinkage(rows, is_train)
    strength = max(cv_scores, key=cv_scores.get)
    b0 = skill.fit_baseline_b0(rows, is_train)
    b1 = skill.fit_baseline_b1(rows, is_train, strength)
    m1, model1 = skill.fit_model_m1(rows, is_train, leagues)
    m2, model2 = skill.fit_model_m2(rows, is_train, leagues, b1.rate_per_90)
    fits = {"B0": b0, "B1": b1, "M1": m1, "M2": m2}

    evaluation = ~is_train & (rows.minutes >= skill.STARTER_PROXY_MINUTES)
    held = rows.select(evaluation)
    truth = skill.outcomes(held)
    minutes_by_mode = {
        "expected": skill.expected_minutes(rows, is_train)[evaluation],
        "actual": held.minutes,
    }
    probabilities: dict[tuple[str, str], np.ndarray] = {}
    for name, fit in fits.items():
        for mode in MODES:
            probabilities[(name, mode)] = skill.predict(
                skill.Fit(fit.rate_per_90[evaluation], fit.alpha), minutes_by_mode[mode]
            )

    nulls = skill.null_counts(db_path, leagues, season)
    train_matches = len(set(rows.fixture_id[is_train].tolist()))
    val_matches = len(set(rows.fixture_id[~is_train].tolist()))
    train_start, train_end = rows.kickoff[is_train].min(), rows.kickoff[is_train].max()
    val_start, val_end = rows.kickoff[~is_train].min(), rows.kickoff[~is_train].max()

    out = [
        f"Season {season}, leagues {', '.join(str(l) for l in leagues)}. Train: {train_matches} matches ({train_start[:10]} to {train_end[:10]}), "
        f"validate: {val_matches} matches ({val_start[:10]} to {val_end[:10]}). Rows with minutes > 0: {len(rows)}; "
        f"evaluated rows (validation, minutes >= {skill.STARTER_PROXY_MINUTES}): {len(held)}.",
        "",
        "### Data",
        "",
    ]
    body = []
    for league in leagues:
        in_league = rows.league == league
        total, null = nulls[league]
        body.append(
            [
                f"{league} {league_name(league)}",
                str(len(set(rows.fixture_id[in_league].tolist()))),
                str(total),
                f"{100 * null / total:.0f}%",
                f"{rows.y[in_league].mean():.3f}",
                str(int((evaluation & in_league).sum())),
            ]
        )
    out += table(["league", "matches", "rows minutes>0", "null fouls", "mean fouls/row", "eval rows"], body)

    out += ["", "Observed base rate on evaluated rows: " + ", ".join(f"P(Y>={k}) = {truth[:, i].mean():.3f}" for i, k in enumerate(skill.THRESHOLDS)) + ".", ""]
    out += [
        f"Dispersion alpha: B0 {b0.alpha:.3f}, B1 {b1.alpha:.3f}, M1 {m1.alpha:.3f}, M2 {m2.alpha:.3f}.",
        "",
        f"B1 shrinkage strength tuned by time-ordered CV inside train ({skill.CV_FOLDS} expanding folds, held-out NB log-likelihood): "
        + ", ".join(f"{s:g}: {v:.1f}" for s, v in cv_scores.items())
        + f". Chosen: {strength:g} player-90s.",
        "",
        "### Coefficients (log scale; offset log(minutes/90); SE from the information matrix at the fitted alpha)",
        "",
    ]
    body = []
    for i, name in enumerate(model2.names):
        m1_cell = "-"
        if name in model1.names:
            j = model1.names.index(name)
            m1_cell = f"{model1.coefficients[j]:+.3f} ({model1.standard_errors[j]:.3f})"
        body.append([name, m1_cell, f"{model2.coefficients[i]:+.3f} ({model2.standard_errors[i]:.3f})"])
    out += table(["term", "M1 (SE)", "M2 (SE)"], body)

    out += ["", f"### Log-loss and Brier by model (match-cluster bootstrap 95% CI, {REPLICATES} replicates)", ""]
    rng = np.random.default_rng(SEED)
    clusters = held.fixture_id
    body = []
    for mode in MODES:
        for index, k in enumerate(skill.THRESHOLDS):
            for name in MODELS:
                if mode == "actual" and name not in DIAGNOSTIC_MODELS:
                    continue
                p = probabilities[(name, mode)][:, index]
                ll = skill.cluster_bootstrap_mean(skill.log_loss_terms(p, truth[:, index]), clusters, rng, REPLICATES)
                br = skill.cluster_bootstrap_mean(skill.brier_terms(p, truth[:, index]), clusters, rng, REPLICATES)
                body.append([MODE_LABELS[mode], f"Y>={k}", name, interval(*ll), interval(*br)])
    out += table(["minutes", "event", "model", "log-loss", "Brier"], body)

    for first, second, per_league in (("M2", "B1", True), ("M2", "M1", True), ("M1", "B1", False)):
        scope = "pooled and per league" if per_league else "pooled"
        out += ["", f"### {first} minus {second} ({scope}; negative: {first} better; CI over matches)", ""]
        body = []
        for index, k in enumerate(skill.THRESHOLDS):
            for league in (None, *(leagues if per_league else ())):
                selected = np.ones(len(held), dtype=bool) if league is None else held.league == league
                y = truth[selected, index]
                cells = []
                for mode, metric in (("expected", skill.log_loss_terms), ("expected", skill.brier_terms), ("actual", skill.log_loss_terms)):
                    difference = metric(probabilities[(first, mode)][selected, index], y) - metric(probabilities[(second, mode)][selected, index], y)
                    cells.append(signed_interval(*skill.cluster_bootstrap_mean(difference, clusters[selected], rng, REPLICATES)))
                label = "all" if league is None else f"{league} {league_name(league)}"
                body.append([f"Y>={k}", label, *cells])
        out += table(["event", "league", "log-loss", "Brier", f"log-loss, {MODE_LABELS['actual']}"], body)

    out += ["", "### M2 calibration by decile of predicted probability (expected minutes)", ""]
    bins = {i: skill.calibration_deciles(probabilities[("M2", "expected")][:, i], truth[:, i]) for i in range(len(skill.THRESHOLDS))}
    body = []
    for decile in range(10):
        row = [str(decile + 1), str(bins[0][decile][0])]
        for i in range(len(skill.THRESHOLDS)):
            _, predicted, observed = bins[i][decile]
            row += [f"{predicted:.3f}", f"{observed:.3f}"]
        body.append(row)
    out += table(["decile", "n", "Y>=1 pred", "obs", "Y>=2 pred", "obs", "Y>=3 pred", "obs"], body)
    return out


def execute(arguments: argparse.Namespace) -> int:
    text = chr(10).join(run(arguments.db, arguments.leagues, arguments.season)) + chr(10)
    if arguments.out is None:
        print(text)
    else:
        arguments.out.write_text(text, encoding="utf-8")
    return 0
