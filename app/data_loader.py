"""Carregamento do dataset e relatórios de qualidade (opções 1 e 2.1)."""

from __future__ import annotations

import pandas as pd

# Convenção de arquivos por estágio do pipeline (S0 → S3):
#   S0 = raw sujo (raiz, rastreado no git) — gerado por inject_dirty_data.py
#   S1 = limpo          (opção 3.1)        — salvo pelo clean_pipeline
#   S2 = codificado     (opção 3.2)        — salvo pelo encode_categoricals
#   S3 = features       (opção 4)          — salvo pelo feature pipeline
S0_RAW_PATH = "company_ai_adoption_s0_raw.csv"
S1_CLEAN_PATH = "data/company_ai_adoption_s1_clean.csv"
S2_ENCODED_PATH = "data/company_ai_adoption_s2_encoded.csv"
S3_FEATURES_PATH = "data/company_ai_adoption_s3_features.csv"

# Colunas que, por projeto, deveriam ser numéricas (usadas no diagnóstico de tipos).
NUMERIC_COLUMNS = [
    "ai_adoption_rate", "annual_revenue_usd_millions", "ai_training_hours",
    "ai_budget_percentage", "ai_maturity_score", "ai_failure_rate",
    "ai_investment_per_employee", "remote_work_percentage",
    "employee_satisfaction_score", "task_automation_rate", "time_saved_per_week",
    "productivity_change_percent", "revenue_growth_percent",
    "cost_reduction_percent", "customer_satisfaction", "num_employees",
    "years_using_ai", "num_ai_tools_used", "ai_projects_active", "jobs_displaced",
    "jobs_created", "reskilled_employees", "regulatory_compliance_score",
    "ai_risk_management_score", "innovation_score", "survey_year",
    "company_founding_year", "company_age",
]

CATEGORICAL_COLUMNS = [
    "country", "region", "industry", "company_size", "company_age_group",
    "quarter", "ai_adoption_stage", "data_privacy_level", "ai_ethics_committee",
    "ai_primary_tool", "ai_use_case", "survey_source", "data_collection_method",
]


def load_raw(path: str = S0_RAW_PATH) -> pd.DataFrame:
    """Carrega o dataset raw (com sujeira controlada).

    `low_memory=False` é obrigatório: colunas com tipos mistos (ex.: texto
    injetado em colunas numéricas) fazem o pandas reclamar na leitura padrão.
    """
    return pd.read_csv(path, low_memory=False)


def quality_report(df: pd.DataFrame) -> str:
    """Ficha de qualidade do DataFrame: forma, tipos, duplicatas e missing."""
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    # Colunas numéricas lidas como texto (sinal de texto injetado em número).
    mixed = [c for c in NUMERIC_COLUMNS
             if c in df.columns and pd.api.types.is_string_dtype(df[c])]

    lines = [
        "=" * 60,
        "FICHA DO DATASET",
        "=" * 60,
        f"Linhas: {n_rows:,}   |   Colunas: {n_cols}",
        f"Linhas duplicadas: {dup_rows:,}",
        f"Células vazias: {missing_cells:,} "
        f"({missing_cells / total_cells * 100:.3f}% do total)",
        f"Colunas numéricas com tipo misto (texto injetado): {mixed if mixed else 'nenhuma'}",
        "-" * 60,
        "Tipos de dados presentes:",
    ]
    for dtype, count in df.dtypes.value_counts().items():
        lines.append(f"  {str(dtype):12s} : {count:>3} colunas")
    lines.append("-" * 60)
    lines.append("Categorias por coluna categórica (contagens anormais = typos):")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            lines.append(f"  {col:24s} : {df[col].nunique():>3} valores distintos")
    lines.append("=" * 60)
    return "\n".join(lines)


def basic_statistics(df: pd.DataFrame) -> str:
    """Estatísticas básicas (opção 2.1): describe + relatório de missing."""
    lines = ["=" * 60, "ESTATÍSTICAS BÁSICAS", "=" * 60]
    numeric = [c for c in NUMERIC_COLUMNS if c in df.columns]
    lines.append("\n[Variáveis numéricas — resumo]")
    lines.append(df[numeric].describe().round(2).to_string())
    lines.append("\n[Valores ausentes por coluna (top 10)]")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        lines.append("  Nenhuma coluna com valores ausentes.")
    else:
        for col, n in missing.head(10).items():
            lines.append(f"  {col:28s} : {n:,} ({n / len(df) * 100:.2f}%)")
    lines.append("=" * 60)
    return "\n".join(lines)
