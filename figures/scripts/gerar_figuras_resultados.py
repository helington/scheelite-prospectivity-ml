"""Gera figuras a partir dos resultados consolidados de E3, E4, E6 e E6.8."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def save(ax, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.figure.tight_layout()
    ax.figure.savefig(target, dpi=180)
    plt.close(ax.figure)


def run(results, out):
    e3 = pd.read_csv(results / "E3_otimizacao" / "E3_resumo.csv")
    e4 = pd.read_csv(results / "E4_validacao_espacial" / "E4_resumo.csv")
    models = e3.sort_values("f1_mean").set_index("modelo")
    _, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(models.f1_mean, models.index, xerr=models.f1_std, fmt="o", capsize=4)
    ax.set(xlabel="F1 médio ± desvio-padrão entre folds", title="E3 · Validação estratificada")
    save(ax, out / "modelagem" / "E3_f1_por_modelo.png")

    comparison = e3.merge(e4, on="modelo", suffixes=("_E3", "_E4"))
    auc = comparison.sort_values("auc_mean_E4").set_index("modelo")
    ax = auc[["auc_mean_E3", "auc_mean_E4"]].rename(
        columns={"auc_mean_E3": "E3 · Estratificada", "auc_mean_E4": "E4 · Espacial"}
    ).plot.barh(figsize=(7, 4.5))
    ax.set(xlabel="ROC-AUC média por fold", ylabel="")
    save(ax, out / "validacao_espacial" / "E3_E4_auc_por_modelo.png")

    e6 = pd.read_csv(results / "E6_interpretabilidade" / "E6_permutacao_resumo.csv")
    importance = e6.groupby(["atributo", "protocolo"]).delta_auc_mean.mean().unstack()
    ax = importance.sort_values("E4").plot.barh(figsize=(7.5, 5))
    ax.set(xlabel="Queda média de ROC-AUC por permutação, entre modelos", ylabel="")
    ax.axvline(0, color=".4", linewidth=.7)
    save(ax, out / "interpretabilidade" / "E6_importancia_permutacao.png")

    e68 = pd.read_csv(results / "E68_modelos_reduzidos" / "E68_comparacao.csv")
    reduced = e68[e68.cenario.ne("S5_todos")]
    delta = reduced.groupby(["cenario", "protocolo"]).delta_auc.mean().unstack()
    ax = delta.sort_values("E4").plot.barh(figsize=(7.5, 4))
    ax.set(xlabel="Diferença média de ROC-AUC em relação a S5_todos", ylabel="")
    ax.axvline(0, color=".4", linewidth=.7)
    save(ax, out / "modelos_reduzidos" / "E68_auc_vs_todos.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    run(args.results, args.out)
