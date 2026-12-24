"""Simulação de perfil de empresa (opção 7).

O usuário descreve uma empresa com poucos números-chave (o que não informar
entra com a mediana do treino) e o app encadeia os três modelos:

    1. Linear Regression -> taxa de adoção prevista (ai_adoption_rate).
    2. GaussianNB        -> estágio previsto (com probabilidades por classe).
    3. Regressão complementar (treinada na hora, só com dados de treino)
       -> produtividade esperada a partir da taxa prevista + drivers.

CONCLUSÃO DE DESIGN: a simulação usa os modelos como "especialistas"
encadeados — perfil -> adoção -> retorno. É a peça narrativa do estudo
("vale a pena? para quem?"): o usuário testa perfis e vê o retorno esperado
mudar junto com a adoção.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.features import MODEL_FEATURES
from app.models import STAGE_LABELS

# Campos que o usuário informa (o resto entra com a mediana do treino).
PROFILE_FIELDS: list[tuple[str, str]] = [
    ("ai_budget_percentage", "Orçamento de IA (% da receita)"),
    ("ai_training_hours", "Horas de treinamento por ano"),
    ("num_ai_tools_used", "Ferramentas de IA em uso"),
    ("years_using_ai", "Anos usando IA"),
    ("annual_revenue_usd_millions", "Receita anual (US$ milhões)"),
    ("num_employees", "Funcionários"),
]

# Regressão complementar: produtividade ~ taxa de adoção + drivers
# (plano, seção 3: "adoção + investimento + drivers").
COMPLEMENTARY_FEATURES = [
    "ai_adoption_rate", "ai_training_hours",
    "ai_budget_percentage", "num_ai_tools_used",
]


def build_profile_vector(train_df: pd.DataFrame, profile: dict[str, float]) -> pd.DataFrame:
    """Monta o vetor de 23 features: perfil informado + medianas do treino.

    `investimento_absoluto` é recomputado (orçamento × receita) para manter a
    consistência com a feature congelada.
    """
    values = {feat: float(train_df[feat].median()) for feat in MODEL_FEATURES}
    values.update({k: float(v) for k, v in profile.items()})
    values["investimento_absoluto"] = (
        values["ai_budget_percentage"] * values["annual_revenue_usd_millions"]
    )
    return pd.DataFrame([{feat: values[feat] for feat in MODEL_FEATURES}])


def predict_profile(
    models: dict, train_df: pd.DataFrame, profile: dict[str, float],
) -> dict:
    """Devolve taxa prevista, estágio previsto (+probas) e produtividade esperada."""
    vector = build_profile_vector(train_df, profile)

    # 1) Taxa de adoção (LR).
    rate = float(np.clip(models["lr"].predict(vector)[0], 0.0, 100.0))

    # 2) Estágio (NB) + probabilidades por classe.
    stage_code = int(models["nb"].predict(vector)[0])
    proba = dict(zip(STAGE_LABELS, models["nb"].predict_proba(vector)[0]))

    # 3) Produtividade esperada (regressão complementar, treinada só no treino).
    comp = LinearRegression()
    comp.fit(train_df[COMPLEMENTARY_FEATURES],
             train_df["productivity_change_percent"])
    comp_vector = {
        "ai_adoption_rate": rate,
        "ai_training_hours": vector["ai_training_hours"].iloc[0],
        "ai_budget_percentage": vector["ai_budget_percentage"].iloc[0],
        "num_ai_tools_used": vector["num_ai_tools_used"].iloc[0],
    }
    comp_df = pd.DataFrame([comp_vector])
    productivity = float(np.clip(comp.predict(comp_df)[0], 0.0, 40.0))

    return {
        "rate": rate,
        "stage": STAGE_LABELS[stage_code],
        "proba": proba,
        "productivity": productivity,
        "vector": vector,
    }


def profile_report(result: dict, profile: dict[str, float], defaults: dict) -> str:
    """Relatório amigável da simulação (impresso pelo menu)."""
    lines = [
        "=" * 60,
        "SIMULAÇÃO DE PERFIL (opção 7)",
        "=" * 60,
        "Perfil informado (restante = mediana do treino):",
    ]
    for col, label in PROFILE_FIELDS:
        val = profile.get(col)
        if val is None:
            lines.append(f"  {label:34s} : {defaults[col]:,.1f}  (padrão)")
        else:
            lines.append(f"  {label:34s} : {val:,.1f}")
    lines += [
        "-" * 60,
        "RESULTADOS:",
        f"  Taxa de adoção prevista : {result['rate']:.1f}  (Linear Regression)",
        f"  Estágio previsto        : {result['stage']} "
        f"(confiança {result['proba'][result['stage']] * 100:.1f}%)",
        "  Probabilidades por estágio:",
    ]
    for label, p in result["proba"].items():
        lines.append(f"     {label:9s} {p * 100:5.1f}%")
    lines += [
        f"  Produtividade esperada  : +{result['productivity']:.1f}%  "
        "(regressão complementar)",
        "-" * 60,
        f"Leitura: esse perfil tende ao estágio '{result['stage']}' com "
        f"produtividade esperada de +{result['productivity']:.1f}%.",
        "=" * 60,
    ]
    return "\n".join(lines)
