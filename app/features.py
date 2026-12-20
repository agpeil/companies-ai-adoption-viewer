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
"""

from __future__ import annotations

import pandas as pd

# Feature congelada para o modelo principal (opção 4 -> S3).
FROZEN_FEATURES = ["investimento_absoluto"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria a feature congelada: investimento em US$ (não apenas % do orçamento).

    investimento_absoluto = ai_budget_percentage × annual_revenue_usd_millions
    """
    df = df.copy()
    df["investimento_absoluto"] = (
        df["ai_budget_percentage"] * df["annual_revenue_usd_millions"]
    )
    return df


def select_features(df: pd.DataFrame, target: str, top_n: int = 22) -> list[str]:
    """Seleciona features por correlação com o alvo. (EM DESENVOLVIMENTO)"""
    raise NotImplementedError("Seleção de features: próximo checkpoint do plano.")
