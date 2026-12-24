"""Protótipo: confirmar os gráficos descritivos centrais (atos A–C, 1–12).

Gera os PNGs em `output/prototype/` (pasta ignorada pelo git) e imprime uma
frase de insight por gráfico — serve para confirmar a lista final da seção 5
do plano antes de conectar a demo guiada no menu (2.2).

Uso:  python scripts/prototype_charts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem display no container: só salvar arquivos

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app import visualization as viz  # noqa: E402
from app.data_loader import S1_CLEAN_PATH, load_raw  # noqa: E402
from app.evaluation import evaluate_all  # noqa: E402
from app.features import MODEL_FEATURES, feature_pipeline  # noqa: E402
from app.models import train_all  # noqa: E402
from app.preprocessing import clean_pipeline, encode_categoricals  # noqa: E402

OUT = Path("output/prototype")


def save(number: int, df: pd.DataFrame) -> None:
    """Gera o PNG do gráfico `number` e mostra o título na saída."""
    title = dict(viz.CHART_INDEX)[number]
    print(f"  {number:>2}. {title}")
    fig = viz.CHART_FUNCS[number](df)
    path = OUT / f"chart_{number:02d}.png"
    # Sem bbox_inches="tight": o PNG sai com exatamente FIG_* px
    # (19.8" × 10.24" @ 100 dpi = 1980 × 1024).
    fig.savefig(path, dpi=viz.FIG_DPI)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(S1_CLEAN_PATH, low_memory=False)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Gerando gráficos descritivos (atos A–C) a partir de {S1_CLEAN_PATH}\n")

    save(1, df)
    save(2, df)
    print(f"      insight: média de adoção = {df['ai_adoption_rate'].mean():.1f}\n")
    save(3, df)
    stages = (df["ai_adoption_stage"].value_counts(normalize=True)
              .reindex(viz.STAGE_ORDER) * 100)
    print(f"      insight: {stages.idxmax()} domina ({stages.max():.1f}% das respostas)\n")
    save(4, df)
    tools = df["ai_primary_tool"].value_counts(normalize=True) * 100
    print(f"      insight: {tools.idxmax()} é a ferramenta mais usada ({tools.max():.1f}%)\n")
    save(5, df)
    by_ind = df.groupby("industry")["ai_adoption_rate"].mean()
    print(f"      insight: {by_ind.idxmax()} lidera (média {by_ind.max():.1f})\n")
    save(6, df)
    by_reg = df.groupby("region")["ai_adoption_rate"].mean()
    print(f"      insight: região no topo = {by_reg.idxmax()} ({by_reg.max():.1f})\n")
    save(7, df)
    by_size = df.groupby("company_size")["ai_adoption_rate"].mean()
    print(f"      insight: porte no topo = {by_size.idxmax()} ({by_size.max():.1f})\n")
    save(8, df)
    trend = df.groupby("survey_year")["ai_adoption_rate"].mean()
    print(f"      insight: adoção {trend.iloc[0]:.1f} ({trend.index[0]}) -> "
          f"{trend.iloc[-1]:.1f} ({trend.index[-1]})\n")
    save(9, df)
    corr_y = df[viz.CORR_COLS].corr()["ai_adoption_rate"].drop("ai_adoption_rate")
    print(f"      insight: o que mais anda junto com a adoção = {corr_y.idxmax()} "
          f"(r={corr_y.max():.2f})\n")
    save(10, df)
    growth = (df.groupby("ai_adoption_stage")["revenue_growth_percent"].mean()
              .reindex(viz.STAGE_ORDER))
    print(f"      insight: crescimento {growth['none']:.1f}% (none) -> "
          f"{growth['full']:.1f}% (full)\n")
    save(11, df)
    r = df["ai_training_hours"].corr(df["productivity_change_percent"])
    print(f"      insight: treinamento × produtividade r = {r:.2f}\n")
    save(12, df)
    balance = df["jobs_created"].sum() - df["jobs_displaced"].sum()
    print(f"      insight: saldo de empregos no painel = {balance:+,.0f} (criados − deslocados)\n")
    save(13, df)
    inv = df["ai_budget_percentage"] * df["annual_revenue_usd_millions"]
    print(f"      insight: mediana = {inv.median():,.0f}, máximo = {inv.max():,.0f} "
          f"— poucas empresas concentram o investimento\n")
    save(14, df)
    top_inv = df.assign(inv=inv).groupby("industry")["inv"].mean().idxmax()
    print(f"      insight: setor que mais investe = {top_inv}\n")
    save(15, df)
    by_stage = (df.assign(inv=inv).groupby("ai_adoption_stage")["inv"].mean()
                .reindex(viz.STAGE_ORDER))
    print(f"      insight: full investe {by_stage['full'] / by_stage['none']:.1f}x mais que none "
          f"(média)\n")
    save(16, df)
    pos = inv > 0
    r_log = np.log10(inv[pos]).corr(df.loc[pos, "ai_adoption_rate"])
    print(f"      insight: r(log investimento, adoção) = {r_log:.2f}\n")

    # Atos D–E (17–21): dependem dos modelos — roda o pipeline completo.
    print("Gerando gráficos de resultado (atos D–E, pipeline completo)...\n")
    raw = load_raw()
    clean, _ = clean_pipeline(raw)
    encoded, _ = encode_categoricals(clean, save=False)
    s3, _ = feature_pipeline(encoded, save=False)
    models, splits, _ = train_all(s3)
    _, metrics = evaluate_all(models, splits, s3)
    for number in range(17, 22):
        title = dict(viz.CHART_INDEX)[number]
        print(f"  {number:>2}. {title}")
        fig = viz.build_result_figure(number, metrics, models["lr"])
        fig.savefig(OUT / f"chart_{number:02d}.png", dpi=viz.FIG_DPI)
        plt.close(fig)

    print(f"\nConcluído: {len(viz.CHART_FUNCS) + len(viz.RESULT_CHARTS)} gráficos em {OUT}/")


if __name__ == "__main__":
    main()
