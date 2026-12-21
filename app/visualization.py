"""Funções de gráfico (opções 2.2 e 8).

Índice completo (17 gráficos) definido no plano, seção 5:
  - Atos A–C (1–12): descritivos — implementados aqui.
  - Atos D–E (13–17): modelagem/conclusão — dependem dos modelos treinados
    (opção 5) e serão implementados junto com as opções 5–8.

Convenção: cada gráfico é uma função PURA que recebe um DataFrame e devolve a
Figure — mostrar (menu) ou salvar (protótipo/notebook) fica com o chamador
("1 lógica, 2 frontends").

Tamanho/resolução: centralizado nas constantes FIG_* abaixo. Regra de ouro do
matplotlib: pixels = polegadas × dpi. Com 19,8" × 10,24" a 100 dpi cada figura
sai com exatamente 1980×1024 px.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from app.features import add_engineered_features

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Tamanho/resolução padrão (todos os gráficos seguem estes valores).
# ---------------------------------------------------------------------------
FIG_WIDTH_IN = 19.8     # polegadas (largura)
FIG_HEIGHT_IN = 10.24   # polegadas (altura)
FIG_DPI = 100           # px = polegadas × dpi  ->  1980 × 1024 px

# Tipografia proporcional à figura maior.
plt.rcParams.update({
    "figure.titlesize": 22,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})


def new_fig():
    """Cria figure+axes no tamanho padrão (1980×1024 px @100dpi)."""
    return plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
                        constrained_layout=True)


# Índice dos gráficos (título -> número) usado pelo menu 2.2.
CHART_INDEX = [
    (1, "Ficha do dataset"),
    (2, "Distribuição da adoção"),
    (3, "Estágios de adoção"),
    (4, "Ferramentas de IA usadas"),
    (5, "Adoção por indústria"),
    (6, "Adoção por região"),
    (7, "Adoção por porte"),
    (8, "Tendência 2023–2026"),
    (9, "Correlação preditores × resultados"),
    (10, "Resultados por estágio"),
    (11, "Treinamento × produtividade"),
    (12, "Impacto no emprego"),
    (13, "Investimento em IA: distribuição"),
    (14, "Investimento por setor"),
    (15, "Investimento por estágio"),
    (16, "Investimento × adoção"),
    (17, "Regressão: predito × observado"),
    (18, "O que mais pesa (coeficientes)"),
    (19, "Confusão do Naive Bayes"),
    (20, "Desempenho por classe"),
    (21, "Síntese do estudo"),
]

# Gráficos do ato de modelagem: dependem de modelos treinados (opções 5–8).
PENDING_CHARTS = {17, 18, 19, 20, 21}

STAGE_ORDER = ["none", "pilot", "partial", "full"]

# Colunas do heatmap de correlação (subset legível das numéricas-chave).
CORR_COLS = [
    "ai_adoption_rate", "ai_maturity_score", "ai_budget_percentage",
    "ai_training_hours", "num_ai_tools_used", "years_using_ai",
    "ai_investment_per_employee", "productivity_change_percent",
    "revenue_growth_percent", "cost_reduction_percent",
    "customer_satisfaction", "ai_failure_rate", "employee_satisfaction_score",
]


# ---------------------------------------------------------------------------
# Ato A — Abertura
# ---------------------------------------------------------------------------
def chart_1_ficha(df: pd.DataFrame) -> plt.Figure:
    """1. Ficha do dataset — cartão textual (mesmo conteúdo da opção 1)."""
    from app.data_loader import quality_report

    fig, ax = new_fig()
    ax.axis("off")
    ax.text(0.5, 0.5, quality_report(df), ha="center", va="center",
            fontsize=15, family="monospace")
    ax.set_title("1. Ficha do dataset", fontsize=22, pad=16)
    return fig


# ---------------------------------------------------------------------------
# Ato B — Panorama
# ---------------------------------------------------------------------------
def chart_2_distribuicao(df: pd.DataFrame) -> plt.Figure:
    """2. Distribuição da adoção — histograma + KDE."""
    fig, ax = new_fig()
    sns.histplot(df["ai_adoption_rate"], kde=True, bins=40, ax=ax)
    mean = df["ai_adoption_rate"].mean()
    ax.axvline(mean, color="crimson", ls="--", lw=2, label=f"média {mean:.1f}")
    ax.set_title("2. Distribuição da taxa de adoção de IA")
    ax.set_xlabel("ai_adoption_rate")
    ax.set_ylabel("registros")
    ax.legend()
    return fig


def chart_3_estagios(df: pd.DataFrame) -> plt.Figure:
    """3. Estágios de adoção — barras com % das respostas."""
    counts = (df["ai_adoption_stage"].value_counts(normalize=True)
              .reindex(STAGE_ORDER) * 100)
    fig, ax = new_fig()
    bars = ax.bar(counts.index, counts.values, width=0.55,
                  color=sns.color_palette("viridis", len(counts)))
    ax.bar_label(bars, fmt="%.1f%%", fontsize=14, padding=4)
    ax.set_title("3. Estágios de adoção de IA")
    ax.set_xlabel("estágio")
    ax.set_ylabel("% das respostas")
    return fig


def chart_4_ferramentas(df: pd.DataFrame) -> plt.Figure:
    """4. Ferramentas de IA usadas — pizza (ai_primary_tool)."""
    counts = df["ai_primary_tool"].value_counts()
    explode = [0.06 if i == 0 else 0.0 for i in range(len(counts))]
    fig, ax = new_fig()
    ax.pie(counts.values, labels=counts.index, autopct="%.1f%%",
           startangle=90, counterclock=False, explode=explode,
           colors=sns.color_palette("pastel", len(counts)),
           textprops={"fontsize": 14})
    ax.set_title("4. Ferramentas de IA mais usadas")
    return fig


def chart_5_industria(df: pd.DataFrame) -> plt.Figure:
    """5. Adoção por indústria — boxplot ordenado pela mediana."""
    order = (df.groupby("industry")["ai_adoption_rate"].median()
             .sort_values(ascending=False).index)
    fig, ax = new_fig()
    sns.boxplot(data=df, x="industry", y="ai_adoption_rate", order=order, ax=ax)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("5. Adoção de IA por indústria")
    return fig


def chart_6_regiao(df: pd.DataFrame) -> plt.Figure:
    """6. Adoção por região — barras horizontais da média."""
    means = df.groupby("region")["ai_adoption_rate"].mean().sort_values()
    fig, ax = new_fig()
    bars = ax.barh(means.index, means.values,
                   color=sns.color_palette("muted", len(means)))
    ax.bar_label(bars, fmt="%.1f", fontsize=14, padding=4)
    ax.set_title("6. Adoção média por região")
    ax.set_xlabel("adoção média")
    return fig


def chart_7_porte(df: pd.DataFrame) -> plt.Figure:
    """7. Adoção por porte — barras da média (ordem natural)."""
    means = (df.groupby("company_size")["ai_adoption_rate"].mean()
             .reindex(["Startup", "SME", "Enterprise"]))
    fig, ax = new_fig()
    bars = ax.bar(means.index, means.values, width=0.5,
                  color=sns.color_palette("muted", len(means)))
    ax.bar_label(bars, fmt="%.1f", fontsize=14, padding=4)
    ax.set_title("7. Adoção média por porte")
    ax.set_ylabel("adoção média")
    return fig


def chart_8_tendencia(df: pd.DataFrame) -> plt.Figure:
    """8. Tendência 2023–2026 — linha da média anual."""
    trend = df.groupby("survey_year")["ai_adoption_rate"].mean()
    fig, ax = new_fig()
    ax.plot(trend.index, trend.values, marker="o", markersize=9, lw=2.5)
    for x, y in trend.items():
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=15)
    ax.set_xticks(trend.index)
    ax.set_title("8. Tendência da adoção de IA (2023–2026)")
    ax.set_ylabel("adoção média")
    ax.set_ylim(0, None)
    return fig


# ---------------------------------------------------------------------------
# Ato C — Vale a pena?
# ---------------------------------------------------------------------------
def chart_9_correlacao(df: pd.DataFrame) -> plt.Figure:
    """9. Correlação preditores × resultados — heatmap."""
    corr = df[CORR_COLS].corr()
    fig, ax = new_fig()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, ax=ax, annot_kws={"size": 12})
    ax.set_title("9. Correlação preditores × resultados")
    return fig


def chart_10_resultados(df: pd.DataFrame) -> plt.Figure:
    """10. Resultados de negócio por estágio — barras múltiplas."""
    metrics = (df.groupby("ai_adoption_stage")
               [["productivity_change_percent", "revenue_growth_percent",
                 "cost_reduction_percent"]]
               .mean().reindex(STAGE_ORDER))
    fig, ax = new_fig()
    metrics.plot(kind="bar", ax=ax, rot=0, width=0.7)
    ax.set_title("10. Resultados de negócio por estágio de adoção")
    ax.set_ylabel("% (média)")
    ax.legend(title="métrica", fontsize=12)
    return fig


def chart_11_treinamento(df: pd.DataFrame) -> plt.Figure:
    """11. Treinamento × produtividade — scatter (amostra p/ leveza)."""
    sample = df.sample(n=min(8000, len(df)), random_state=42)
    fig, ax = new_fig()
    ax.scatter(sample["ai_training_hours"], sample["productivity_change_percent"],
               s=18, alpha=0.4)
    ax.set_title("11. Treinamento × produtividade")
    ax.set_xlabel("ai_training_hours")
    ax.set_ylabel("productivity_change_percent")
    return fig


def chart_12_empregos(df: pd.DataFrame) -> plt.Figure:
    """12. Impacto no emprego — barras pareadas (média por empresa)."""
    means = {
        "deslocados": df["jobs_displaced"].mean(),
        "criados": df["jobs_created"].mean(),
        "requalificados": df["reskilled_employees"].mean(),
    }
    fig, ax = new_fig()
    bars = ax.bar(means.keys(), means.values(), width=0.5,
                  color=sns.color_palette("muted", 3))
    ax.bar_label(bars, fmt="%.1f", fontsize=14, padding=4)
    ax.set_title("12. Impacto no emprego (média por empresa)")
    ax.set_ylabel("funcionários (média)")
    return fig


# ---------------------------------------------------------------------------
# Ato C — Feature engenheirada (investimento_absoluto, gráficos 13–16)
# ---------------------------------------------------------------------------
def chart_13_investimento_hist(df: pd.DataFrame) -> plt.Figure:
    """13. Distribuição do investimento absoluto — histograma em log."""
    out = add_engineered_features(df)
    x = out.loc[out["investimento_absoluto"] > 0, "investimento_absoluto"]
    fig, ax = new_fig()
    sns.histplot(x, bins=40, log_scale=True, ax=ax)
    med = x.median()
    ax.axvline(med, color="crimson", ls="--", lw=2, label=f"mediana {med:,.0f}")
    ax.set_title("13. Investimento absoluto em IA (escala log; empresas com valor > 0)")
    ax.set_xlabel("investimento_absoluto (log)")
    ax.legend()
    return fig


def chart_14_investimento_setor(df: pd.DataFrame) -> plt.Figure:
    """14. Investimento por setor — boxplot em log, ordenado pela mediana."""
    out = add_engineered_features(df)
    order = (out.groupby("industry")["investimento_absoluto"].median()
             .sort_values(ascending=False).index)
    fig, ax = new_fig()
    sns.boxplot(data=out, x="industry", y="investimento_absoluto",
                order=order, ax=ax)
    ax.set_yscale("log")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("14. Investimento absoluto por setor (escala log)")
    ax.set_xlabel("industry")
    ax.set_ylabel("investimento_absoluto (log)")
    return fig


def chart_15_investimento_estagio(df: pd.DataFrame) -> plt.Figure:
    """15. Investimento médio por estágio — barras (em mil)."""
    out = add_engineered_features(df)
    means = (out.groupby("ai_adoption_stage")["investimento_absoluto"].mean()
             .reindex(STAGE_ORDER)) / 1000
    fig, ax = new_fig()
    bars = ax.bar(means.index, means.values, width=0.55,
                  color=sns.color_palette("viridis", len(means)))
    ax.bar_label(bars, fmt="%.0f mil", fontsize=14, padding=4)
    ax.set_title("15. Investimento médio em IA por estágio de adoção")
    ax.set_ylabel("investimento_absoluto (mil)")
    return fig


def chart_16_investimento_adocao(df: pd.DataFrame) -> plt.Figure:
    """16. Investimento × adoção — scatter em log com linha de tendência."""
    out = add_engineered_features(df)
    positives = out[out["investimento_absoluto"] > 0]
    sample = positives.sample(n=min(8000, len(positives)), random_state=42)
    fig, ax = new_fig()
    sns.regplot(data=sample, x="investimento_absoluto", y="ai_adoption_rate",
                logx=True, scatter_kws={"s": 18, "alpha": 0.4},
                line_kws={"color": "crimson", "lw": 2}, ax=ax)
    ax.set_title("16. Investimento absoluto × taxa de adoção (eixo x em log)")
    ax.set_xlabel("investimento_absoluto (log)")
    ax.set_ylabel("ai_adoption_rate")
    return fig


# ---------------------------------------------------------------------------
# Registro + exibição
# ---------------------------------------------------------------------------
CHART_FUNCS = {
    1: chart_1_ficha,
    2: chart_2_distribuicao,
    3: chart_3_estagios,
    4: chart_4_ferramentas,
    5: chart_5_industria,
    6: chart_6_regiao,
    7: chart_7_porte,
    8: chart_8_tendencia,
    9: chart_9_correlacao,
    10: chart_10_resultados,
    11: chart_11_treinamento,
    12: chart_12_empregos,
    13: chart_13_investimento_hist,
    14: chart_14_investimento_setor,
    15: chart_15_investimento_estagio,
    16: chart_16_investimento_adocao,
}


def show_chart(number: int, df: pd.DataFrame) -> None:
    """Exibe um gráfico pelo número (bloqueante, janela interativa)."""
    func = CHART_FUNCS.get(number)
    if func is None:
        raise NotImplementedError(
            "Gráfico do ato de modelagem (17–21): depende dos modelos "
            "treinados — será implementado com as opções 5–8."
        )
    func(df)
    plt.show()
