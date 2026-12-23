"""Feature engineering + seleção (opção 4).

Lista congelada (decisão de 20/12/2026, medida em scripts/prototype_features.py):
  As 6 candidatas do plano (seção 3) foram testadas no modelo principal —
  Linear Regression prevendo `ai_adoption_rate` com as 22 numéricas, split
  temporal 2023–2025/2026. Só `investimento_absoluto` subiu o R² de teste
  (+0,0008: 0,8241 -> 0,8248). As demais foram descartadas por redundância:
    - intensidade_capacitacao   (+0,0002, corr 0,90 com preditor existente)
    - investimento_por_projeto  (+0,0000)
    - ferramentas_por_ano       (-0,0000)
    - saldo_empregos            (-0,0000)
    - adocao_media_setor_lag    (-0,0004)
  Ficam documentadas como "testadas e descartadas" na seção de Feature
  Selection do relatório (o protótipo em scripts/ as reproduz).

Aqui também vive a lista BASE_PREDICTORS (22 numéricas) — fonte única para o
protótipo, a opção 4 e a opção 5.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.data_loader import S3_FEATURES_PATH

# As 22 numéricas do modelo principal (28 do projeto − alvo − 3 temporais − 2 outcomes).
BASE_PREDICTORS = [
    "annual_revenue_usd_millions", "ai_training_hours", "ai_budget_percentage",
    "ai_maturity_score", "ai_failure_rate", "ai_investment_per_employee",
    "remote_work_percentage", "employee_satisfaction_score",
    "task_automation_rate", "time_saved_per_week", "cost_reduction_percent",
    "customer_satisfaction", "num_employees", "years_using_ai",
    "num_ai_tools_used", "ai_projects_active", "jobs_displaced", "jobs_created",
    "reskilled_employees", "regulatory_compliance_score",
    "ai_risk_management_score", "innovation_score",
]

# Feature congelada para o modelo principal (opção 4 -> S3).
FROZEN_FEATURES = ["investimento_absoluto"]

# Lista final do modelo: 22 + 1 (decisão do plano, seção 3).
MODEL_FEATURES = BASE_PREDICTORS + FROZEN_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria a feature congelada: investimento em US$ (não apenas % do orçamento).

    investimento_absoluto = ai_budget_percentage × annual_revenue_usd_millions
    """
    df = df.copy()
    df["investimento_absoluto"] = (
        df["ai_budget_percentage"] * df["annual_revenue_usd_millions"]
    )
    return df


def select_features(
    df: pd.DataFrame, target: str = "ai_adoption_rate", top_n: int = 22,
) -> tuple[pd.Series, list[str]]:
    """Ranking das features numéricas por |correlação| com o alvo.

    Devolve (ranking, selecionadas): o ranking é a Série com o r assinado
    (direção da relação), ordenada por valor absoluto; `selecionadas` são as
    `top_n` colunas de maior |r| (identificadores ficam de fora).
    """
    corr = df.select_dtypes(include="number").corr()[target].drop(
        labels=[target, "response_id"], errors="ignore",
    )
    ranking = corr.reindex(corr.abs().sort_values(ascending=False).index)
    selected = ranking.head(top_n).index.tolist()
    return ranking, selected


def feature_pipeline(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, str]:
    """Opção 4 completa: feature engenheirada + ranking + salvar S3.

    Entrada: S2 codificado (96 colunas). Saída: S3 (97 colunas) + relatório.
    """
    out = add_engineered_features(df)
    ranking, selected = select_features(out)
    n_cols_start = df.shape[1]

    if save:
        Path(S3_FEATURES_PATH).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(S3_FEATURES_PATH, index=False)

    top = ranking.head(25)
    lines = [
        "=" * 60,
        "FEATURE ENGINEERING & SELEÇÃO (opção 4)",
        "=" * 60,
        "Feature engenheirada (lista congelada, plano seção 3):",
        "  investimento_absoluto = ai_budget_percentage × annual_revenue_usd_millions",
        "  (única mantida das 6 candidatas — +0,0008 de R² no teste)",
        "-" * 60,
        f"Ranking de correlação com ai_adoption_rate (top {len(top)} por |r|):",
    ]
    for i, (col, r) in enumerate(top.items(), start=1):
        mark = " *" if col in MODEL_FEATURES else ""
        lines.append(f"  {i:>2}. {col:28s} {r:+6.3f}{mark}")
    lines += [
        "  (* = está na lista congelada do modelo: 22 + investimento_absoluto)",
        "Obs.: o topo do ranking tem armadilhas — ai_adoption_stage e os outcomes "
        "(productivity_change_percent, revenue_growth_percent) são CONSEQUÊNCIAS "
        "da adoção, não preditores (leakage); a lista congelada os exclui de propósito.",
        "-" * 60,
        f"investimento_absoluto: posição {int((ranking.index == 'investimento_absoluto').argmax()) + 1} "
        f"do ranking (r = {ranking['investimento_absoluto']:+.3f})",
        f"Sobreposição top-22 por correlação × lista congelada: "
        f"{sum(c in selected for c in BASE_PREDICTORS)}/{len(BASE_PREDICTORS)}",
        f"Colunas: {n_cols_start} -> {out.shape[1]}",
        f"Células vazias: {int(out.isna().sum().sum())}",
        "-" * 60,
        f"Arquivo salvo: {S3_FEATURES_PATH}" if save else "Arquivo NÃO salvo.",
        "=" * 60,
    ]
    return out, "\n".join(lines)
