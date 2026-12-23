"""Estado compartilhado entre as opções do menu.

Como o enunciado permite executar as opções em qualquer ordem, cada opção
precisa saber o que já foi feito antes (dataset carregado? limpo? modelo
treinado?). Esta classe guarda esses dados e os "flags" correspondentes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class AppState:
    """Estado do programa — os DataFrames e modelos produzidos pelas opções."""

    raw: pd.DataFrame | None = None      # opção 1 (sujo, direto do CSV)
    clean: pd.DataFrame | None = None    # opção 3.1 (limpo)
    encoded: pd.DataFrame | None = None  # opção 3.2 (limpo + codificado)
    features: pd.DataFrame | None = None # opção 4 (com features engenheiradas)
    X: pd.DataFrame | None = None        # matriz de preditores pronta
    y: pd.Series | None = None           # alvo (ai_adoption_rate)

    models: dict = field(default_factory=dict)  # {"lr": ..., "nb": ...}
    splits: dict = field(default_factory=dict)  # {"lr": (tr, te), "nb": (tr, te)}
    metrics: dict = field(default_factory=dict) # resultados da avaliação (opção 6)

    # ---- helpers de guarda (mensagens amigáveis no menu) ----
    def require_raw(self) -> bool:
        if self.raw is None:
            print("⚠️  Primeiro carregue o dataset (opção 1).")
            return False
        return True

    def require_clean(self) -> bool:
        if self.clean is None:
            print("⚠️  Primeiro limpe os dados (opção 3.1).")
            return False
        return True

    def require_model(self, name: str = "lr") -> bool:
        if name not in self.models:
            print("⚠️  Primeiro treine o modelo (opção 5).")
            return False
        return True

    def require_features(self) -> bool:
        if self.features is None:
            print("⚠️  Primeiro rode o feature engineering (opção 4).")
            return False
        return True
