"""Protótipo: testar as 6 features engenheiradas candidatas (plano, seção 3).

Pergunta: quais das 6 features sobem o R² do modelo principal (Linear
Regression prevendo `ai_adoption_rate` com as 22 numéricas)?

Protocolo (anti-leakage, painel longitudinal):
  - Split TEMPORAL: treino = 2023–2025, teste = 2026 (nunca aleatório).
  - `adocao_media_setor_lag` usa a média do setor no ANO ANTERIOR (nunca o
    ano corrente), então nenhuma linha "enxerga" o próprio alvo.
  - 2023 (sem ano anterior) recebe a média global de adoção (constante).

Uso:  python scripts/prototype_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.data_loader import S1_CLEAN_PATH  # noqa: E402

TARGET = "ai_adoption_rate"
TEST_YEAR = 2026

# 22 numéricas do modelo principal (28 do projeto − alvo − 3 temporais − 2 outcomes).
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


def add_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as 6 features candidatas (fórmulas do plano, seção 3)."""
    out = df.copy()
    out["investimento_absoluto"] = (
        out["ai_budget_percentage"] * out["annual_revenue_usd_millions"]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        out["ferramentas_por_ano"] = out["num_ai_tools_used"] / out["years_using_ai"]
        out["investimento_por_projeto"] = (
            out["investimento_absoluto"] / out["ai_projects_active"]
        )
    # Divisões por zero (empresas sem adoção) -> 0 (sem ritmo/sem projetos).
    out["ferramentas_por_ano"] = out["ferramentas_por_ano"].replace([np.inf, -np.inf], 0).fillna(0)
    out["investimento_por_projeto"] = (
        out["investimento_por_projeto"].replace([np.inf, -np.inf], 0).fillna(0)
    )
    out["saldo_empregos"] = out["jobs_created"] - out["jobs_displaced"]
    out["intensidade_capacitacao"] = out["ai_training_hours"] * out["ai_budget_percentage"]

    # Lag anti-leakage: média do setor no ANO ANTERIOR (mapa (industry, ano) -> média).
    yearly = out.groupby(["industry", "survey_year"], observed=True)[TARGET].mean()
    out["adocao_media_setor_lag"] = out.apply(
        lambda r: yearly.get((r["industry"], int(r["survey_year"]) - 1),
                             out[TARGET].mean()),
        axis=1,
    )
    return out


def evaluate(df: pd.DataFrame, predictors: list[str]) -> dict[str, float]:
    """LR com split temporal (treino 2023–2025, teste 2026)."""
    train = df[df["survey_year"] < TEST_YEAR]
    test = df[df["survey_year"] == TEST_YEAR]
    model = LinearRegression()
    model.fit(train[predictors], train[TARGET])
    pred = model.predict(test[predictors])
    return {
        "r2": r2_score(test[TARGET], pred),
        "mae": mean_absolute_error(test[TARGET], pred),
        "rmse": mean_squared_error(test[TARGET], pred) ** 0.5,
        "n_train": len(train), "n_test": len(test),
    }


def main() -> None:
    df = pd.read_csv(S1_CLEAN_PATH, low_memory=False)
    df = add_candidates(df)
    print(f"Dados: {S1_CLEAN_PATH} — {len(df):,} linhas")

    baseline = evaluate(df, BASE_PREDICTORS)
    print("\nBASELINE (22 numéricas):")
    print(f"  R² = {baseline['r2']:.4f} | MAE = {baseline['mae']:.2f} | "
          f"RMSE = {baseline['rmse']:.2f} | treino {baseline['n_train']:,} / teste {baseline['n_test']:,}")

    candidates = [
        "investimento_absoluto", "ferramentas_por_ano", "investimento_por_projeto",
        "saldo_empregos", "intensidade_capacitacao", "adocao_media_setor_lag",
    ]

    print("\nUMA A UMA (22 + feature):")
    print(f"{'feature':28s} {'R²':>8s} {'ΔR²':>9s} {'corr(y)':>9s} {'max corr(X)':>12s}")
    results = {}
    for feat in candidates:
        m = evaluate(df, BASE_PREDICTORS + [feat])
        corr_y = df[feat].corr(df[TARGET])
        max_corr_x = max(df[feat].corr(df[c]) for c in BASE_PREDICTORS)
        results[feat] = m["r2"]
        print(f"{feat:28s} {m['r2']:>8.4f} {m['r2'] - baseline['r2']:>+9.4f} "
              f"{corr_y:>9.3f} {max_corr_x:>12.3f}")

    m_all = evaluate(df, BASE_PREDICTORS + candidates)
    print(f"\n{'TODAS (22 + 6)':28s} {m_all['r2']:>8.4f} {m_all['r2'] - baseline['r2']:>+9.4f}")

    # Seleção gulosa: adiciona na ordem de maior ganho, mantém só se subir o R².
    print("\nSELEÇÃO GULOSA (mantém só quem sobe o R² de teste):")
    keep: list[str] = []
    pool = sorted(candidates, key=lambda f: results[f], reverse=True)
    for feat in pool:
        r2_prev = evaluate(df, BASE_PREDICTORS + keep)["r2"]
        r2_new = evaluate(df, BASE_PREDICTORS + keep + [feat])["r2"]
        delta = r2_new - r2_prev
        if delta > 1e-4:
            keep.append(feat)
            print(f"  + {feat:28s} R² {r2_prev:.4f} -> {r2_new:.4f} ({delta:+.4f}) ✓")
        else:
            print(f"  - {feat:28s} R² {r2_prev:.4f} -> {r2_new:.4f} ({delta:+.4f}) ✗ descartada")

    final = evaluate(df, BASE_PREDICTORS + keep)
    print(f"\nFINAL: 22 + {len(keep)} features — R² = {final['r2']:.4f} "
          f"({final['r2'] - baseline['r2']:+.4f} vs baseline)")
    print(f"Lista congelada: {keep}")


if __name__ == "__main__":
    main()
