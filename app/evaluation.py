"""Avaliação dos modelos (opção 6).

PENDENTE (checkpoint: métricas com split temporal 2023–2025 / 2026).
  - Regressão: R², MAE, RMSE
  - Classificação: acurácia, matriz de confusão, macro-F1 (dados desbalanceados)
"""

from __future__ import annotations


def evaluate(models: dict, X_test, y_test) -> dict:
    """Calcula as métricas dos modelos treinados. (EM DESENVOLVIMENTO)"""
    raise NotImplementedError("Avaliação: próximo checkpoint do plano.")
