"""Simulate an incoming July 2026 production batch with realistic data & concept drift."""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import DATA_PATH, PROJECT_ROOT, SEED

INCOMING_PATH = PROJECT_ROOT / "data" / "incoming" / "ci_builds_july_drifted.csv"


def _branch_type_from_name(name: str) -> str:
    if name in ("master", "develop"):
        return name
    if name.startswith("feature/"):
        return "feature"
    if name.startswith("fix/"):
        return "fix"
    if name.startswith("release/"):
        return "release"
    return "feature"


def generate_july_drifted_batch(
    reference_path: Path = DATA_PATH,
    out_path: Path = INCOMING_PATH,
    n_builds: int = 1000,
    seed: int = SEED + 100,
) -> Path:
    """Generate 1,000 drifted July 2026 CI builds matching the clean schema."""
    ref = pd.read_csv(reference_path)
    rng = np.random.default_rng(seed)

    # Preserve per-project SLOC / team / test density baseline, then apply team growth & churn shift
    proj_stats: Dict[str, Dict[str, float]] = {}
    for p, grp in ref.groupby("gh_project_name"):
        proj_stats[p] = {
            "team": float(grp["gh_team_size"].median()),
            "sloc": float(grp["gh_sloc"].median()),
            "testdens": float(grp["gh_test_lines_per_kloc"].median()),
            "lang": str(grp["gh_lang"].mode().iloc[0]),
        }

    projects = sorted(proj_stats.keys())
    start_ts = pd.Timestamp("2026-07-01 00:00:00")
    end_ts = pd.Timestamp("2026-07-31 23:59:59")
    seconds = rng.uniform(0, (end_ts - start_ts).total_seconds(), n_builds)
    times = sorted(start_ts + pd.to_timedelta(seconds, unit="s"))

    # Shift project selection toward ruby-heavy projects to simulate language mix drift
    ruby_projects = [p for p, s in proj_stats.items() if s["lang"] == "ruby"]
    other_projects = [p for p in projects if p not in ruby_projects]
    p_weights = np.array(
        [2.2 if p in ruby_projects else 0.8 for p in projects], dtype=float
    )
    p_weights /= p_weights.sum()
    chosen_projects = rng.choice(projects, size=n_builds, p=p_weights)

    # Track recent build outcomes initialized from the end of June
    history: Dict[str, list] = {}
    for p, grp in ref.sort_values("gh_build_started_at").groupby("gh_project_name"):
        history[p] = grp["build_failed"].tail(5).astype(int).tolist()

    max_id = int(ref["tr_build_id"].max())
    rows = []
    for i in range(n_builds):
        p = str(chosen_projects[i])
        t = times[i]
        stats = proj_stats[p]

        # Drift 1: higher PR proportion (0.60 vs 0.35 in Jan-Jun)
        is_pr = int(rng.random() < 0.60)
        core = int(rng.random() < 0.58)
        commits = int(np.clip(rng.geometric(0.35), 1, 40))

        # Drift 2: ~2.5x larger source churn & more modified files during major July release sprint
        src_churn = int(np.clip(rng.lognormal(4.65, 1.25), 5, 30_000))
        test_churn = int(np.clip(rng.lognormal(2.2, 1.3), 0, 8_000)) if rng.random() < 0.50 else 0
        files_mod = int(np.clip(rng.poisson(2 + src_churn / 45), 1, 350))
        files_add = int(rng.poisson(0.9))
        files_del = int(rng.poisson(0.3))
        tests_added = int(rng.poisson(0.6)) if test_churn > 0 else 0

        # Drift 3: slightly larger teams (+4) and lower test density
        team = int(np.clip(stats["team"] + rng.integers(2, 7), 1, 65))
        sloc = int(stats["sloc"] * rng.uniform(1.02, 1.12))
        testdens = round(float(np.clip(stats["testdens"] * rng.uniform(0.78, 0.96), 20.0, 1500.0)), 2)

        proj_hist = history.get(p, [])
        prev_failed = int(proj_hist[-1] == 1) if proj_hist else 0
        fail_rate_last5 = float(np.mean(proj_hist[-5:])) if proj_hist else 0.0

        is_weekend = int(t.dayofweek >= 5)
        is_night = int(t.hour < 6)

        # Concept drift: stronger penalty for large churn & PRs with low test coverage
        z = (
            -1.75
            + 0.38 * np.log1p(src_churn)
            - 0.90
            + 0.22 * np.log1p(files_mod)
            - 0.12 * np.log1p(test_churn)
            + 0.55 * is_pr
            - 0.40 * core
            + 0.014 * team
            + 1.30 * prev_failed
            + (0.35 if is_night else 0.0)
            + (0.30 if is_weekend else 0.0)
            + {"ruby": 0.25, "java": 0.05, "python": -0.05}[stats["lang"]]
            - 0.0006 * testdens
        )
        p_fail = 1.0 / (1.0 + np.exp(-z))
        failed = int(rng.random() < p_fail)
        status = ("errored" if rng.random() < 0.15 else "failed") if failed else "passed"

        branch_pick = rng.random()
        if not is_pr and branch_pick < 0.45:
            git_branch = "master"
        elif branch_pick < 0.55:
            git_branch = "develop"
        elif branch_pick < 0.82:
            git_branch = f"feature/sprint-{rng.integers(10, 99)}"
        elif branch_pick < 0.95:
            git_branch = f"fix/issue-{rng.integers(2000, 3500)}"
        else:
            git_branch = f"release/{rng.integers(2, 6)}.{rng.integers(0, 10)}"

        total_churn = src_churn + test_churn
        files_touched = files_add + files_del + files_mod
        tests_run = int(np.clip(testdens * sloc / 1000.0 / 12.0 * rng.uniform(0.85, 1.1), 5, 30_000))
        duration = float(np.clip(rng.normal(60 + tests_run * 0.08, 40), 20, 7200))
        if failed:
            duration *= rng.uniform(0.3, 1.0)
        tests_failed = int(rng.integers(1, max(2, tests_run // 50))) if status == "failed" else 0

        rows.append(
            {
                "tr_build_id": max_id + 100 + i * 5,
                "gh_project_name": p,
                "gh_lang": stats["lang"],
                "git_branch": git_branch,
                "gh_is_pr": is_pr,
                "gh_by_core_team_member": core,
                "gh_team_size": team,
                "gh_num_commits_in_push": commits,
                "git_diff_src_churn": src_churn,
                "git_diff_test_churn": test_churn,
                "gh_diff_files_added": files_add,
                "gh_diff_files_deleted": files_del,
                "gh_diff_files_modified": files_mod,
                "gh_diff_tests_added": tests_added,
                "gh_sloc": sloc,
                "gh_test_lines_per_kloc": testdens,
                "gh_build_started_at": t.strftime("%Y-%m-%d %H:%M:%S"),
                "tr_duration": round(duration, 0),
                "tr_log_num_tests_run": tests_run,
                "tr_log_num_tests_failed": tests_failed,
                "tr_status": status,
                "build_failed": failed,
                "test_churn_missing": 0,
                "branch_type": _branch_type_from_name(git_branch),
                "build_hour": int(t.hour),
                "is_weekend": is_weekend,
                "is_night_build": is_night,
                "total_churn": total_churn,
                "test_churn_ratio": float(test_churn / (total_churn + 1.0)),
                "files_touched": files_touched,
                "prev_build_failed": prev_failed,
                "project_fail_rate_last5": fail_rate_last5,
                "log_total_churn": float(np.log1p(total_churn)),
                "log_files_touched": float(np.log1p(files_touched)),
                "log_sloc": float(np.log1p(sloc)),
            }
        )
        history.setdefault(p, []).append(failed)

    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Generated {len(out_df)} drifted July builds -> {out_path} (failure rate={out_df['build_failed'].mean():.1%})")
    return out_path


if __name__ == "__main__":
    generate_july_drifted_batch()
