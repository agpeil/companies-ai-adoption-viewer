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
import numpy as np
import pandas as pd
import seaborn as sns

from app.features import MODEL_FEATURES, add_engineered_features
from app.models import STAGE_LABELS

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
# Ato D — Modelagem (17–20) e E — Conclusão (21)
# Esses gráficos recebem as MÉTRICAS da opção 6 (e o modelo para o 18),
# não o DataFrame — a análise já foi feita; aqui é só a narrativa visual.
# ---------------------------------------------------------------------------
def chart_17_predito_observado(metrics: dict) -> plt.Figure:
    """17. Regressão: predito × observado (linha 45° = perfeição)."""
    y_te = metrics["y_test"]
    pred = metrics["y_pred"]
    idx = np.random.default_rng(42).choice(len(y_te), size=min(8000, len(y_te)),
                                          replace=False)
    fig, ax = new_fig()
    ax.scatter(y_te.iloc[idx], pred[idx], s=18, alpha=0.3)
    ax.plot([0, 100], [0, 100], color="crimson", ls="--", lw=2,
            label="predição perfeita (45°)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("ai_adoption_rate real")
    ax.set_ylabel("ai_adoption_rate previsto")
    ax.set_title(f"17. Regressão: predito × observado (R² = {metrics['r2']:.3f})")
    ax.legend()
    return fig


def chart_18_coeficientes(coefs: pd.Series) -> plt.Figure:
    """18. O que mais pesa na adoção — coeficientes da regressão (ordenados)."""
    coefs = coefs.sort_values()
    fig, ax = new_fig()
    colors = ["crimson" if v < 0 else "steelblue" for v in coefs.values]
    bars = ax.barh(coefs.index, coefs.values, color=colors)
    ax.bar_label(bars, fmt="%+.2f", fontsize=11, padding=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("18. O que mais pesa na adoção (coeficientes da regressão)")
    ax.set_xlabel("coeficiente")
    return fig


def chart_19_confusao(metrics: dict) -> plt.Figure:
    """19. Confusão do Naive Bayes — heatmap 4×4 (contagens)."""
    cm = metrics["confusion"]
    fig, ax = new_fig()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", square=True, ax=ax,
                xticklabels=STAGE_LABELS, yticklabels=STAGE_LABELS,
                annot_kws={"size": 14})
    ax.set_title("19. Confusão do Naive Bayes (linha = real, coluna = previsto)")
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    return fig


def chart_20_desempenho_classe(metrics: dict) -> plt.Figure:
    """20. Desempenho do NB por classe — precision/recall/F1."""
    cm = metrics["confusion"]
    rows = {}
    for i, label in enumerate(STAGE_LABELS):
        tp = cm[i, i]
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        rows[label] = [precision, recall, f1]
    table = pd.DataFrame(rows, index=["precision", "recall", "f1"]).T
    fig, ax = new_fig()
    table.plot(kind="bar", ax=ax, rot=0, width=0.7)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=11, padding=3)
    ax.set_ylim(0, 1)
    ax.set_title("20. Desempenho do NB por classe (precision / recall / F1)")
    ax.set_ylabel("valor")
    ax.legend(fontsize=12)
    return fig


def chart_21_sintese(metrics: dict) -> plt.Figure:
    """21. Síntese do estudo — cartões com os números que fecham a história."""
    lr, nb, comp = metrics["lr"], metrics["nb"], metrics["compare"]
    err_reduction = (1 - lr["mae"] / lr["naive_mae"]) * 100
    neighbor_ok = int(metrics["nb"]["confusion"][0, 3]) + int(metrics["nb"]["confusion"][3, 0]) == 0
    bin_row = comp[comp["alvo"].str.startswith("binário")].iloc[0]

    cards = [
        ("A regressão funciona", f"R² = {lr['r2']:.3f} e erro típico {err_reduction:.0f}% menor que chutar a média"),
        ("A classificação é honesta", f"acurácia {nb['accuracy']:.2f} · macro-F1 {nb['macro_f1']:.2f} (classes raras pesam)"),
        ("Os erros do NB são vizinhos" if neighbor_ok else "Erros do NB",
         "zero confusões none↔full: quando erra, erra entre estágios próximos"),
        ("Simplificar a pergunta ajuda", f"binário 'avançado × básico': macro-F1 {bin_row['macro-F1']:.3f}"),
        ("Limitações", "dados sintéticos · estágio é faixa da taxa contínua · full = 1% do painel"),
    ]
    fig, ax = new_fig()
    ax.axis("off")
    y = 0.86
    for title, text in cards:
        ax.text(0.06, y, f"• {title} — {text}", fontsize=16, va="center")
        y -= 0.17
    ax.set_title("21. Síntese do estudo: vale a pena, para quem investe", fontsize=22)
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

# Gráficos dos atos D–E (17–21): recebem métricas/modelo, não DataFrame.
RESULT_CHARTS = {
    17: chart_17_predito_observado,
    18: chart_18_coeficientes,
    19: chart_19_confusao,
    20: chart_20_desempenho_classe,
    21: chart_21_sintese,
}

# ---------------------------------------------------------------------------
# Demo guiada (opção 0 do menu 2.2): arco mostro -> pergunto -> investigo ->
# modelo -> concluo. Cada gráfico tem 1–2 frases de narrativa (números reais
# do S0 fixo) e o Enter avança.
# ---------------------------------------------------------------------------
NARRATIVE = {
    1: "O painel tem 158.432 registros limpos de 10.000 empresas (2023–2026). "
       "O S0 chegou com 9.128 linhas de sujeira controlada: duplicatas, buracos e typos.",
    2: "A adoção média é de 36,4% — o mercado está na metade da jornada. "
       "Há uma cauda de empresas avançadas e outra de retardatárias.",
    3: "Só 3,6% nunca experimentaram IA e 1,1% chegaram ao full. "
       "O grosso do mercado está no meio do caminho: pilot e partial.",
    4: "ChatGPT é a ferramenta mais usada (30,7%), com Claude e Gemini atrás. "
       "Ferramentas internas ainda são minoria.",
    5: "Technology lidera com 42,2% de adoção média; Finanças e Saúde vêm atrás. "
       "Agricultura fecha a fila.",
    6: "Oceania e América do Norte estão no topo; África e América do Sul engatinham.",
    7: "Enterprise adota mais (42,7%) — tem mais recursos. "
       "Startups ficam para trás, apesar da fama de inovadoras.",
    8: "A adoção subiu de 33,4% (2023) para 39,2% (2026): "
       "crescimento constante de ~2 p.p. ao ano.",
    9: "O que mais anda junto com a adoção é a maturidade de IA (r = 0,84), "
       "seguida de orçamento e treinamento — adoção é investimento contínuo.",
    10: "O retorno cresce com o estágio: crescimento de receita vai de 0,5% (none) "
        "a 10,5% (full). Adotar mais, rende mais.",
    11: "Treinamento e produtividade andam juntos (r = 0,63): "
        "capacitar pessoas é o que converte adoção em ganho.",
    12: "O saldo é positivo: +1,02 milhão de vagas criadas além das deslocadas. "
        "A IA desloca, mas cria mais.",
    13: "O investimento é concentrado: mediana de 1.389 contra máximo de 230.933. "
        "Poucas empresas gastam muito; a maioria, pouco.",
    14: "Technology investe mais em termos absolutos — coerente com sua liderança de adoção.",
    15: "Full investe 24,6 vezes mais que none: investimento e estágio se reforçam.",
    16: "Investir mais anda com adotar mais (r = 0,31 em log) — "
        "por isso essa feature entrou no modelo.",
    17: "O modelo explica 82,5% da variação da adoção; "
        "os pontos se alinham à diagonal de 45°.",
    18: "O que mais pesa: ferramentas em uso (+1,97 por ferramenta) "
        "e orçamento de IA (+0,99 por ponto percentual).",
    19: "O NB nunca confunde none com full: os erros ficam entre vizinhos (pilot↔partial).",
    20: "As classes raras são o ponto fraco (full: F1 = 0,28): "
        "pouco exemplo, pouco aprendizado.",
    21: "Vale a pena — adoção paga em produtividade e receita, "
        "principalmente para quem investe em treinamento e ferramentas.",
}

DEMO_ACTS = [
    ("A. Abertura — mostro", [1]),
    ("B. Panorama — pergunto", [2, 3, 4, 5, 6, 7, 8]),
    ("C. Vale a pena? — investigo", [9, 10, 11, 12, 13, 14, 15, 16]),
    ("D. Modelagem", [17, 18, 19, 20]),
    ("E. Conclusão", [21]),
]

# De onde cada gráfico tira os dados (dentro do pacote de métricas da opção 6).
RESULT_INPUTS = {
    17: "lr",        # métricas da regressão
    18: "coefs",     # coeficientes do modelo (não vem das métricas)
    19: "nb",        # métricas da classificação
    20: "nb",        # idem (matriz de confusão)
    21: "bundle",    # o pacote completo (lr + nb + experimento)
}


def build_result_figure(number: int, metrics: dict, model=None) -> plt.Figure:
    """Monta a Figure de um gráfico 17–21 a partir das métricas (opção 6).

    Única exceção: o 18 (coeficientes) lê do modelo treinado, não das métricas.
    """
    key = RESULT_INPUTS[number]
    if key == "coefs":
        coefs = pd.Series(model.coef_, index=MODEL_FEATURES)
        return RESULT_CHARTS[number](coefs)
    if key == "bundle":
        return RESULT_CHARTS[number](metrics)
    return RESULT_CHARTS[number](metrics[key])


def show_chart(number: int, df: pd.DataFrame) -> None:
    """Exibe um gráfico descritivo (1–16), em janela interativa."""
    func = CHART_FUNCS.get(number)
    if func is None:
        raise ValueError(f"Gráfico {number} não é descritivo (1–16).")
    func(df)
    plt.show()


def show_result_chart(number: int, metrics: dict, model=None) -> None:
    """Exibe um gráfico de resultado (17–21) a partir das métricas da opção 6."""
    build_result_figure(number, metrics, model)
    plt.show()
