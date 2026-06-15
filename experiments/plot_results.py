"""
Genera todas las figuras de comparación desde experiments/results.csv.
Salida en experiments/figures/:
  - solution_quality.png      : barras de semanas por carrera
  - time_vs_cost.png          : scatter trade-off tiempo vs costo
  - constraint_feasibility.png: factibilidad según restricciones
  - summary_table.png         : tabla resumen de métricas
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CSV = Path("experiments/results.csv")
FIG_DIR = Path("experiments/figures")

_ALGO_COLORS = {"A*": "#2196F3", "GA": "#4CAF50", "Greedy": "#F44336"}
_ALGO_ORDER = ["A*", "GA", "Greedy"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})

_LABEL_MAP: dict[str, str] = {}


def _label(instance: str) -> str:
    """
    Creates a short display label for an instance name.

    Args:
        instance (str): Full instance label (e.g. "ML Engineer | init=Python").
    Returns:
        str: Abbreviated label for display on graphs.
    """
    if instance in _LABEL_MAP:
        return _LABEL_MAP[instance]
    parts = instance.split(" | ")
    career = parts[0].strip()
    abbrevs = {
        "ML Engineer": "ML Eng",
        "Data Scientist": "Data Sci",
        "Data Engineer": "Data Eng",
        "MLOps Engineer": "MLOps",
        "NLP Engineer": "NLP Eng",
        "Computer Vision Engineer": "CV Eng",
        "Backend Developer": "Backend",
        "Cloud Architect": "Cloud",
        "DevOps Engineer": "DevOps",
        "Data Analyst": "Data Ana",
    }
    short = abbrevs.get(career, career)
    if len(parts) > 1:
        init = parts[1].replace("init=", "").strip()
        if init == "∅":
            short += " (∅)"
        else:
            skills = [s.strip() for s in init.split(",")]
            abbrev_skills = [s[:2] for s in skills]
            short += " (" + "+".join(abbrev_skills) + ")"
    _LABEL_MAP[instance] = short
    return short


# ---------------------------------------------------------------------------
# 1. Calidad de solución (semanas)
# ---------------------------------------------------------------------------
def graph_solution_quality(df: pd.DataFrame, out: Path) -> None:
    """
    Generates a bar chart comparing solution quality (total weeks) across algorithms.

    Args:
        df (pd.DataFrame): DataFrame with columns: instance, algorithm, total_time.
        out (Path): Output file path for the PNG image.
    """
    instances = sorted(df["instance"].unique())
    labels = [_label(i) for i in instances]
    x = np.arange(len(instances))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    for idx, algo in enumerate(_ALGO_ORDER):
        vals = [df[(df["instance"] == i) & (df["algorithm"] == algo)]["total_time"].mean()
                for i in instances]
        bars = ax.bar(x + idx * width, vals, width, label=algo,
                      color=_ALGO_COLORS[algo], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v and v == v:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Instancia")
    ax.set_ylabel("Tiempo total (semanas)")
    ax.set_title("Calidad de solución: A* vs GA vs Greedy")
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=9, rotation=45, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Scatter trade-off tiempo vs costo
# ---------------------------------------------------------------------------
def graph_time_vs_cost(df: pd.DataFrame, out: Path) -> None:
    """
    Generates a scatter plot showing the time vs cost trade-off.

    Args:
        df (pd.DataFrame): DataFrame with columns: total_time, total_cost, algorithm.
        out (Path): Output file path for the PNG image.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    for algo in _ALGO_ORDER:
        sub = df[df["algorithm"] == algo]
        ax.scatter(sub["total_time"], sub["total_cost"], label=algo,
                   color=_ALGO_COLORS[algo], s=100, edgecolors="black",
                   linewidth=0.5, zorder=5)
    ax.set_xlabel("Tiempo total (semanas)")
    ax.set_ylabel("Costo total ($)")
    ax.set_title("Trade-off Tiempo vs Costo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Factibilidad según restricciones
# ---------------------------------------------------------------------------
def generate_constraint_data(csv_path: Path) -> None:
    """
    Generates a CSV with feasibility data under different constraint levels.

    Runs all three algorithms on 6 instances with varying max_weeks and
    max_budget limits, recording the percentage of feasible solutions.

    Args:
        csv_path (Path): Output CSV file path.
    """
    from planning.career_planner import CareerPlanner
    from planning.greedy import GreedySolver
    from planning.metaheuristic import GeneticAlgorithmSolver

    instances = [
        (["Python"], "ML Engineer"),
        (["Python"], "Data Scientist"),
        (["Python"], "Data Engineer"),
        (["Python"], "MLOps Engineer"),
        ([], "Cloud Architect"),
        ([], "DevOps Engineer"),
    ]
    week_limits = [15, 20, 25, 30, 35, 40, 50]
    budget_limits = [100, 150, 200, 250, 300, 400, 500]

    astar = CareerPlanner()
    greedy = GreedySolver()
    ga = GeneticAlgorithmSolver()

    rows = []
    # weeks sweep
    for w in week_limits:
        for name, solver in [("A*", astar), ("Greedy", greedy), ("GA", ga)]:
            count = 0
            for skills, career in instances:
                if name == "A*":
                    r = solver.plan(skills, career, max_weeks=w)
                elif name == "GA":
                    r = solver.solve(skills, career, max_weeks=w, seed=42)
                else:
                    r = solver.solve(skills, career, max_weeks=w)
                if r is not None:
                    count += 1
            rows.append({
                "constraint_type": "weeks",
                "limit": w,
                "algorithm": name,
                "feasible_pct": round(count / len(instances) * 100, 1),
            })

    # budget sweep
    for b in budget_limits:
        for name, solver in [("A*", astar), ("Greedy", greedy), ("GA", ga)]:
            count = 0
            for skills, career in instances:
                if name == "A*":
                    r = solver.plan(skills, career, max_budget=b)
                elif name == "GA":
                    r = solver.solve(skills, career, max_budget=b, seed=42)
                else:
                    r = solver.solve(skills, career, max_budget=b)
                if r is not None:
                    count += 1
            rows.append({
                "constraint_type": "budget",
                "limit": b,
                "algorithm": name,
                "feasible_pct": round(count / len(instances) * 100, 1),
            })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)


def graph_constraint_feasibility(csv_path: Path, out: Path) -> None:
    """
    Generates a line chart showing feasibility percentage under different constraints.

    Args:
        csv_path (Path): Input CSV with constraint feasibility data.
        out (Path): Output file path for the PNG image.
    """
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    markers = {"A*": "o", "GA": "^", "Greedy": "s"}

    # a) weeks
    ax = axes[0]
    for algo in _ALGO_ORDER:
        sub = df[(df["constraint_type"] == "weeks") & (df["algorithm"] == algo)]
        ax.plot(sub["limit"], sub["feasible_pct"], marker=markers[algo], label=algo,
                color=_ALGO_COLORS[algo], linewidth=2, markersize=8)
    ax.set_xlabel("Límite de semanas (max_weeks)")
    ax.set_ylabel("Instancias factibles (%)")
    ax.set_title("a) Restricción de tiempo")
    ax.set_ylim(-5, 105)
    ax.legend()

    # b) budget
    ax = axes[1]
    for algo in _ALGO_ORDER:
        sub = df[(df["constraint_type"] == "budget") & (df["algorithm"] == algo)]
        ax.plot(sub["limit"], sub["feasible_pct"], marker=markers[algo], label=algo,
                color=_ALGO_COLORS[algo], linewidth=2, markersize=8)
    ax.set_xlabel("Límite de presupuesto ($)")
    ax.set_ylabel("Instancias factibles (%)")
    ax.set_title("b) Restricción de presupuesto")
    ax.set_ylim(-5, 105)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Tabla resumen
# ---------------------------------------------------------------------------
def summary_table(df: pd.DataFrame, out: Path) -> None:
    """
    Generates a summary table image with aggregated metrics per instance and algorithm.

    Args:
        df (pd.DataFrame): DataFrame with columns: instance, algorithm, success,
            exec_time_ms, path_length, total_time, total_cost.
        out (Path): Output file path for the PNG image.
    """
    rows = []
    for (inst, algo), g in df.groupby(["instance", "algorithm"]):
        succ = g["success"].sum()
        rows.append({
            "Instance": _label(inst),
            "Algo": algo,
            "Trials": len(g),
            "Success": int(succ),
            "Mean ms": g.loc[g["success"], "exec_time_ms"].mean(),
            "Mean path": g.loc[g["success"], "path_length"].mean(),
            "Mean time": g.loc[g["success"], "total_time"].mean(),
            "Mean cost": g.loc[g["success"], "total_cost"].mean(),
        })
    summary = pd.DataFrame(rows)
    fig_h = max(3, 0.45 * len(summary) + 1.2)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.axis("off")
    tbl = ax.table(
        cellText=summary.round(1).values,
        colLabels=list(summary.columns),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.25)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f8fafc")
    ax.set_title("Aggregated metrics", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """
    CLI entry point for graph generation.
    Reads results CSV and generates all comparison figures.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df["success"]].copy()
    logger.info("Loaded %d successful trials", len(df))

    graph_solution_quality(df, args.out / "solution_quality.png")
    logger.info("Wrote solution_quality.png")
    graph_time_vs_cost(df, args.out / "time_vs_cost.png")
    logger.info("Wrote time_vs_cost.png")

    constraint_csv = Path("experiments/constraint_data.csv")
    generate_constraint_data(constraint_csv)
    logger.info("Generated constraint_data.csv")
    graph_constraint_feasibility(constraint_csv, args.out / "constraint_feasibility.png")
    logger.info("Wrote constraint_feasibility.png")

    summary_table(df, args.out / "summary_table.png")
    logger.info("Wrote summary_table.png")
    logger.info("All graphs saved to %s/", args.out)


if __name__ == "__main__":
    main()
