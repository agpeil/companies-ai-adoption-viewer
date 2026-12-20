"""Funções de gráfico (opções 2.2 e 8).

PENDENTE (checkpoint: os ~16 gráficos do índice da seção 5 do plano).
Cada gráfico é uma função separada; a demo guiada é um for sobre a lista.
"""

from __future__ import annotations

import pandas as pd

# Índice dos gráficos planejados (título -> função futura).
CHART_INDEX = [
    (1, "Ficha do dataset"),
    (2, "Distribuição da adoção"),
    (3, "Estágios de adoção"),
    (4, "Adoção por indústria"),
    (5, "Adoção por região"),
    (6, "Adoção por porte"),
    (7, "Tendência 2023–2026"),
    (8, "Correlação preditores × resultados"),
    (9, "Resultados por estágio"),
    (10, "Treinamento × produtividade"),
    (11, "Impacto no emprego"),
    (12, "Regressão: predito × observado"),
    (13, "O que mais pesa (coeficientes)"),
    (14, "Confusão do Naive Bayes"),
    (15, "Desempenho por classe"),
    (16, "Síntese do estudo"),
]


def show_chart(number: int, df: pd.DataFrame = None) -> None:
    """Exibe um gráfico pelo número. (EM DESENVOLVIMENTO)"""
    raise NotImplementedError("Visualizações: próximo checkpoint do plano.")
