"""E8: estatísticas descritivas de diferenças pareadas em folds externos."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from caminhos import E3, E4, E68, E8

METRICS = ["auc", "ap", "f1"]
KEYS = ["protocolo", "modelo", "cenario", "fold"]
BI = "S0_Bi_bruto"
ALL = "S5_todos"


def compare(data, reference, keys, label):
    ref = reference[keys + METRICS].rename(
        columns={metric: f"{metric}_referencia" for metric in METRICS}
    )
    paired = data.merge(ref, on=keys, how="left", validate="many_to_one")
    ref_columns = [f"{metric}_referencia" for metric in METRICS]
    if paired[ref_columns].isna().any().any():
        raise ValueError(f"Faltam folds de referência para {label}.")
    paired["referencia"] = label
    return paired


def run(e3_dir, e4_dir, e68_dir, out):
    reduced = pd.read_csv(e68_dir / "E68_resultados_externos.csv", usecols=KEYS + METRICS)
    original = pd.concat([
        pd.read_csv(folder / f"{protocol}_resultados_externos.csv",
                    usecols=["modelo", "fold", *METRICS])
        .assign(protocolo=protocol, cenario="original_13")
        for protocol, folder in [("E3", e3_dir), ("E4", e4_dir)]
    ], ignore_index=True)
    data = pd.concat([original, reduced], ignore_index=True)
    if data.duplicated(KEYS).any() or not np.isfinite(data[METRICS]).all().all():
        raise ValueError("As métricas devem ser finitas e únicas por protocolo, modelo, cenário e fold.")

    bi = reduced[reduced.cenario.eq(BI)]
    all_features = reduced[reduced.cenario.eq(ALL)]
    reduced_only = reduced[~reduced.cenario.isin([BI, ALL])]
    paired = pd.concat([
        compare(data[~data.cenario.eq(BI)], bi, ["protocolo", "fold"], BI),
        compare(reduced_only, all_features, ["protocolo", "modelo", "fold"], ALL),
    ], ignore_index=True)

    differences = pd.concat([
        paired[KEYS + ["referencia"]].assign(
            metrica=metric, valor=paired[metric],
            valor_referencia=paired[f"{metric}_referencia"],
            delta=paired[metric] - paired[f"{metric}_referencia"],
        )
        for metric in METRICS
    ], ignore_index=True)
    groups = ["protocolo", "modelo", "cenario", "referencia", "metrica"]
    tolerance = 1e-12
    summary = differences.assign(
        vitoria=differences.delta.gt(tolerance),
        empate=differences.delta.abs().le(tolerance),
        derrota=differences.delta.lt(-tolerance),
    ).groupby(groups, as_index=False).agg(
        n_folds=("fold", "size"),
        delta_media=("delta", "mean"),
        delta_dp=("delta", "std"),
        delta_mediana=("delta", "median"),
        delta_q25=("delta", lambda values: values.quantile(.25)),
        delta_q75=("delta", lambda values: values.quantile(.75)),
        vitorias=("vitoria", "sum"),
        empates=("empate", "sum"),
        derrotas=("derrota", "sum"),
    )
    summary["n_folds_esperados"] = summary.protocolo.map({"E3": 10, "E4": 9})
    out.mkdir(parents=True, exist_ok=True)
    differences.sort_values([*groups, "fold"]).to_csv(out / "E8_diferencas_por_fold.csv", index=False)
    summary.to_csv(out / "E8_resumo.csv", index=False)
    print(f"{len(differences)} diferenças pareadas em {len(summary)} comparações de métricas.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-dir", type=Path, default=E3)
    parser.add_argument("--e4-dir", type=Path, default=E4)
    parser.add_argument("--e68-dir", type=Path, default=E68)
    parser.add_argument("--out", type=Path, default=E8)
    args = parser.parse_args()
    run(args.e3_dir, args.e4_dir, args.e68_dir, args.out)


if __name__ == "__main__":
    main()
