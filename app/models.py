"""Treino dos modelos (opção 5).

Split temporal obrigatório (anti-leakage de painel): treino 2023–2025, teste
2026 — NUNCA embaralhar as linhas (cada empresa aparece ~15 vezes; um split
aleatório deixaria o modelo "decorar" as empresas em vez de aprender o padrão).

Os dois modelos usam os MESMOS 23 preditores (lista congelada na opção 4):

  - Linear Regression: y = ai_adoption_rate (contínua 0–100).
  - GaussianNB:        y = ai_adoption_stage (ordinal 0–3, codificado na 3.2).

CONCLUSÃO DE DESIGN (a validar com números na opção 6): ai_adoption_stage é
uma faixa derivada de ai_adoption_rate — o "classificador perfeito" desse alvo
seria regressão + cortes na taxa, não um classificador puro. O NB assume
independência entre features (que os dados violam: orçamento, maturidade e
ferramentas são correlacionados), então esperamos acertos concentrados nas
classes majoritárias (pilot/partial) e erros VIZINHOS (pilot<->partial), não
extremos — limitação estrutural a discutir no relatório.
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB

from app.features import MODEL_FEATURES

TARGET_REG = "ai_adoption_rate"      # alvo da regressão (contínuo)
TARGET_NB = "ai_adoption_stage"      # alvo da classificação (ordinal 0–3)
STAGE_LABELS = ["none", "pilot", "partial", "full"]
TEST_YEAR = 2026                     # ano de teste (tudo antes é treino)


def split_temporal(
    df: pd.DataFrame, test_year: int = TEST_YEAR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treino = anos anteriores; teste = ano final (nunca aleatório)."""
    train = df[df["survey_year"] < test_year]
    test = df[df["survey_year"] == test_year]
    return train, test


def train_regression(
    df: pd.DataFrame,
) -> tuple[LinearRegression, tuple[pd.DataFrame, pd.DataFrame], pd.Series, float]:
    """Linear Regression: ai_adoption_rate ~ 23 features congeladas."""
    train, test = split_temporal(df)
    model = LinearRegression()
    t0 = time.perf_counter()
    model.fit(train[MODEL_FEATURES], train[TARGET_REG])
    elapsed_ms = (time.perf_counter() - t0) * 1000
    coefs = (pd.Series(model.coef_, index=MODEL_FEATURES)
             .sort_values(key=abs, ascending=False))
    return model, (train, test), coefs, elapsed_ms


def train_naive_bayes(
    df: pd.DataFrame,
) -> tuple[GaussianNB, tuple[pd.DataFrame, pd.DataFrame], pd.Series, float]:
    """GaussianNB: ai_adoption_stage (0–3) ~ os mesmos 23 preditores."""
    train, test = split_temporal(df)
    model = GaussianNB()
    t0 = time.perf_counter()
    model.fit(train[MODEL_FEATURES], train[TARGET_NB])
    elapsed_ms = (time.perf_counter() - t0) * 1000
    priors = pd.Series(model.class_prior_,
                       index=[STAGE_LABELS[i] for i in model.classes_])
    return model, (train, test), priors, elapsed_ms


def train_all(df: pd.DataFrame) -> tuple[dict, dict, str]:
    """Treina os dois modelos e devolve (modelos, splits, relatório).

    - modelos: {"lr": ..., "nb": ...}
    - splits : {"lr": (treino, teste), "nb": (treino, teste)} — a opção 6 usa
    - relatório: texto impresso pelo menu (sem métricas — isso é a opção 6)
    """
    lr, split_lr, coefs, t_lr = train_regression(df)
    nb, split_nb, priors, t_nb = train_naive_bayes(df)

    n_tr = len(split_lr[0])
    n_te = len(split_lr[1])

    lines = [
        "=" * 60,
        "TREINAMENTO DOS MODELOS (opção 5)",
        "=" * 60,
        f"Split temporal (anti-leakage): treino 2023–2025 = {n_tr:,} | "
        f"teste 2026 = {n_te:,}",
        "-" * 60,
        f"LINEAR REGRESSION (alvo: {TARGET_REG})",
        f"  preditores: {len(MODEL_FEATURES)} (22 numéricas + investimento_absoluto)",
        f"  intercepto: {lr.intercept_:+.2f}",
        "  top-5 coeficientes (por |valor|):",
    ]
    for col, val in coefs.head(5).items():
        lines.append(f"     {col:28s} {val:+8.3f}")
    lines += [
        f"  treino: {t_lr:.0f} ms",
        "-" * 60,
        f"NAIVE BAYES (GaussianNB, alvo: {TARGET_NB})",
        "  preditores: os mesmos 23",
        "  priors das classes (frequência no treino):",
    ]
    for label, p in priors.items():
        lines.append(f"     {label:8s} {p * 100:5.1f}%")
    lines += [
        f"  treino: {t_nb:.0f} ms",
        "-" * 60,
        "Modelos prontos — avalie com a opção 6.",
        "=" * 60,
    ]
    return {"lr": lr, "nb": nb}, {"lr": split_lr, "nb": split_nb}, "\n".join(lines)
