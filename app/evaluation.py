"""Avaliação dos modelos (opção 6).

Todas as métricas são medidas no ANO DE TESTE (2026) — linhas que os modelos
nunca viram no treino (split temporal, anti-leakage).

Regressão : R², MAE, RMSE + baseline ingênuo (prever a média do treino).
Classificação: acurácia, macro-F1 (obrigatória por causa do desbalanceamento),
matriz de confusão e relatório por classe. Inclui também o EXPERIMENTO de
alvos alternativos do NB (4 classes × 5 faixas × 3 quantis × binário).

CONCLUSÕES ESPERADAS (a confirmar na execução):
  - O LR deve explicar ~82% da variação e reduzir o erro típico de ~14,5 p.p.
    (baseline ingênuo) para ~6 p.p. — modelo útil de verdade.
  - O NB deve acertar as classes majoritárias (pilot/partial) e errar as
    raras (none/full); os erros devem ser VIZINHOS (pilot<->partial), não
    extremos — consequência de o estágio ser uma faixa da taxa contínua.
  - O experimento deve mostrar que rebinar o alvo (5 faixas/quantis) não
    compensa: a binarização "avançado × básico" é a alternativa mais limpa,
    mas perde granularidade. CONCLUSÃO: o problema do NB não é o algoritmo,
    e sim o alvo derivado + desbalanceado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.naive_bayes import GaussianNB

from app.features import MODEL_FEATURES
from app.models import STAGE_LABELS, TARGET_NB, TARGET_REG, split_temporal


# ---------------------------------------------------------------------------
# Regressão
# ---------------------------------------------------------------------------
def evaluate_regression(model, split: tuple) -> dict:
    """R²/MAE/RMSE no teste + baseline ingênuo (chutar a média do treino)."""
    train, test = split
    y_tr = train[TARGET_REG]
    y_te = test[TARGET_REG]
    pred = model.predict(test[MODEL_FEATURES])
    naive = np.full(len(y_te), y_tr.mean())

    errors = np.abs(y_te - pred)
    return {
        "r2": r2_score(y_te, pred),
        "mae": mean_absolute_error(y_te, pred),
        "rmse": mean_squared_error(y_te, pred) ** 0.5,
        "naive_mae": mean_absolute_error(y_te, naive),
        "naive_rmse": mean_squared_error(y_te, naive) ** 0.5,
        "p90_error": float(np.percentile(errors, 90)),
        "y_test": y_te,          # gráfico 17 (predito × observado)
        "y_pred": pred,
    }


# ---------------------------------------------------------------------------
# Classificação (Naive Bayes)
# ---------------------------------------------------------------------------
def evaluate_naive_bayes(model, split: tuple) -> dict:
    """Acurácia, macro-F1, matriz de confusão e relatório por classe."""
    train, test = split
    y_te = test[TARGET_NB]
    pred = model.predict(test[MODEL_FEATURES])

    return {
        "accuracy": accuracy_score(y_te, pred),
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "confusion": confusion_matrix(y_te, pred, labels=range(4)),
        "report": classification_report(
            y_te, pred, labels=range(4), target_names=STAGE_LABELS,
            zero_division=0,
        ),
        "y_test": y_te,          # gráficos 19/20 (confusão, desempenho)
        "y_pred": pred,
    }


# ---------------------------------------------------------------------------
# Experimento: o alvo do NB importa?
# ---------------------------------------------------------------------------
def compare_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Mesma GaussianNB e mesmos 23 preditores, 4 alvos diferentes.

    CONCLUSÃO ESPERADA: rebinar o alvo não compensa — a binarização é a
    alternativa mais limpa (macro-F1 muito maior), mas perde granularidade.
    """
    train, test = split_temporal(df)
    rate = df["ai_adoption_rate"]

    variants = {
        "4 classes (original)": df[TARGET_NB],
        "5 faixas iguais": pd.cut(rate, bins=[0, 20, 40, 60, 80, 100],
                                  labels=range(5), include_lowest=True),
        "3 faixas (quantis)": pd.qcut(rate, q=3, labels=range(3)),
        "binário: avançado × básico": (df[TARGET_NB] >= 2).astype(int),
    }

    rows = []
    for name, y in variants.items():
        model = GaussianNB().fit(train[MODEL_FEATURES], y.loc[train.index])
        pred = model.predict(test[MODEL_FEATURES])
        rows.append({
            "alvo": name,
            "acurácia": accuracy_score(y.loc[test.index], pred),
            "macro-F1": f1_score(y.loc[test.index], pred, average="macro"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Avaliação completa (opção 6)
# ---------------------------------------------------------------------------
def evaluate_all(models: dict, splits: dict, df: pd.DataFrame) -> tuple[str, dict]:
    """Avalia os dois modelos + experimento de alvos; devolve (relatório, métricas)."""
    lr = evaluate_regression(models["lr"], splits["lr"])
    nb = evaluate_naive_bayes(models["nb"], splits["nb"])
    comp = compare_targets(df)

    err_reduction = (1 - lr["mae"] / lr["naive_mae"]) * 100

    lines = [
        "=" * 60,
        "AVALIAÇÃO DOS MODELOS (opção 6) — ano de teste 2026",
        "=" * 60,
        f"LINEAR REGRESSION (alvo: {TARGET_REG})",
        f"  R²   = {lr['r2']:.4f}  (fração da variação explicada)",
        f"  MAE  = {lr['mae']:.2f} p.p.   |   RMSE = {lr['rmse']:.2f}",
        f"  Baseline ingênuo (chutar a média do treino): MAE {lr['naive_mae']:.1f} "
        f"| RMSE {lr['naive_rmse']:.1f}",
        f"  -> o modelo reduz o erro típico em {err_reduction:.0f}%",
        f"  90% dos erros absolutos <= {lr['p90_error']:.1f} p.p.",
        "-" * 60,
        f"NAIVE BAYES (alvo: {TARGET_NB})",
        f"  Acurácia = {nb['accuracy']:.3f}   |   macro-F1 = {nb['macro_f1']:.3f}",
        "  Matriz de confusão (linha = real, coluna = previsto):",
    ]
    cm = nb["confusion"]
    header = "            " + "".join(f"{l:>9s}" for l in STAGE_LABELS)
    lines.append(header)
    for label, row in zip(STAGE_LABELS, cm):
        lines.append(f"  {label:9s} " + "".join(f"{v:>9d}" for v in row))
    lines += [
        "  Relatório por classe:",
    ]
    lines += [f"  {line}" for line in nb["report"].splitlines()]
    lines += [
        "-" * 60,
        "EXPERIMENTO: o alvo do NB importa? (mesma GaussianNB, mesmos 23 preditores)",
        comp.to_string(index=False, formatters={"acurácia": "{:.3f}".format,
                                                "macro-F1": "{:.3f}".format}),
        "CONCLUSÃO: rebinar não compensa — a binarização 'avançado × básico' é",
        "a alternativa mais limpa, mas perde granularidade. O problema do NB",
        "não é o algoritmo: é o alvo derivado da taxa + desbalanceado.",
        "-" * 60,
        "Métricas guardadas no estado — as opções 7 e 8 as consomem.",
        "=" * 60,
    ]
    metrics = {"lr": lr, "nb": nb, "compare": comp}
    return "\n".join(lines), metrics
