"""Feature engineering + seleção (opção 4).

PENDENTE (checkpoint: testar as 6 features candidatas e congelar a lista).
Candidatas definidas no plano:
  investimento_absoluto = ai_budget_percentage × annual_revenue_usd_millions
  ferramentas_por_ano   = num_ai_tools_used ÷ years_using_ai
  investimento_por_projeto = investimento_absoluto ÷ ai_projects_active
  saldo_empregos        = jobs_created − jobs_displaced
  intensidade_capacitacao = ai_training_hours × ai_budget_percentage
  adocao_media_setor_lag = média da adoção do setor no ano anterior (anti-leakage)
"""

from __future__ import annotations

import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as colunas engenheiradas. (EM DESENVOLVIMENTO)"""
    raise NotImplementedError("Feature engineering: próximo checkpoint do plano.")


def select_features(df: pd.DataFrame, target: str, top_n: int = 22) -> list[str]:
    """Seleciona features por correlação com o alvo. (EM DESENVOLVIMENTO)"""
    raise NotImplementedError("Seleção de features: próximo checkpoint do plano.")
