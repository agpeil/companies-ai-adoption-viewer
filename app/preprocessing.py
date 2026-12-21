"""Pré-processamento: limpeza (opção 3.1) + encoding (opção 3.2).

Pipeline da limpeza (cada etapa prepara a próxima):
  1. fix_column_types  -> converte texto injetado em colunas numéricas
  2. fix_duplicates    -> remove linhas duplicadas
  3. fix_outliers      -> valores fora do domínio documentado viram missing
  4. fix_typos         -> variações de grafia viram a categoria canônica
  5. impute_missing    -> preenche MCAR (mediana/moda) e MAR (por grupo)

A sujeira é CONTROLADA (injetada por scripts/inject_dirty_data.py), então os
mapeamentos abaixo cobrem exatamente as variações que existem no raw.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types as pd_types

from app.data_loader import S1_CLEAN_PATH, S2_ENCODED_PATH

# ---------------------------------------------------------------------------
# 1) Tipos numéricos corrompidos por texto
# ---------------------------------------------------------------------------
# Palavras numéricas encontradas em colunas numéricas (injetadas como erro de tipo).
WORD_NUMBERS = {"five": 5.0, "two": 2.0, "dois": 2.0, "one": 1.0, "um": 1.0}

# Padrão de separador de milhar no estilo "10.000" (evita confundir com decimal).
_THOUSANDS_DOT = re.compile(r"^\d{1,3}(\.\d{3})+$")

# Célula "pura" = número direto (ex.: "5", "5.0", "123"). O resto precisa de reparo.
_PURE_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def _is_corrupted(value) -> bool:
    """True se a célula de texto não é um número puro (precisa de reparo)."""
    if not isinstance(value, str):
        return False
    return not _PURE_NUMBER.match(value.strip())


def _to_number(value):
    """Converte uma célula possivelmente textual para número (ou NaN)."""
    if not isinstance(value, str):
        return value
    s = value.strip().lower()
    if s in ("", "n/a", "?", "nan", "null", "none"):
        return np.nan
    if s in WORD_NUMBERS:
        return WORD_NUMBERS[s]
    if _THOUSANDS_DOT.match(s):
        s = s.replace(".", "")          # "10.000" -> 10000
    s = s.replace(",", "")              # "1,234" -> 1234
    try:
        return float(s)
    except ValueError:
        return np.nan


def fix_column_types(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Normaliza colunas numéricas que foram lidas como texto."""
    df = df.copy()
    fixed = 0
    for col in NUMERIC_DOMAINS:  # mesmas 28 colunas numéricas do projeto
        if col not in df.columns:
            continue
        if not pd_types.is_string_dtype(df[col]):
            continue  # já numérica: nada a fazer
        before = df[col].astype("string")
        corrupt = before.notna() & before.map(_is_corrupted)
        fixed += int(corrupt.sum())  # células que realmente precisavam de reparo
        df[col] = df[col].map(_to_number).astype("float64")
    return df, fixed


# ---------------------------------------------------------------------------
# 2) Duplicatas
# ---------------------------------------------------------------------------
def fix_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove linhas duplicadas exatas (mesmo response_id, mesmos valores)."""
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, n_before - len(df)


# ---------------------------------------------------------------------------
# 3) Outliers (valores fora do domínio documentado no README)
# ---------------------------------------------------------------------------
NUMERIC_DOMAINS: dict[str, tuple[float, float]] = {
    "ai_adoption_rate": (0.0, 100.0),
    "ai_budget_percentage": (0.0, 25.0),
    "ai_training_hours": (0.0, 80.0),
    "ai_failure_rate": (0.0, 40.0),
    "ai_investment_per_employee": (0.0, 1_900_000.0),
    "remote_work_percentage": (0.0, 100.0),
    "employee_satisfaction_score": (0.0, 10.0),
    "task_automation_rate": (0.0, 100.0),
    "time_saved_per_week": (0.0, 40.0),
    "productivity_change_percent": (0.0, 40.0),
    "revenue_growth_percent": (-20.0, 40.0),  # documentado -5..30 (margem)
    "cost_reduction_percent": (0.0, 25.0),
    "customer_satisfaction": (0.0, 10.0),
    "num_employees": (1.0, 50_000.0),         # 0 é impossível
    "years_using_ai": (0.0, 10.0),
    "num_ai_tools_used": (1.0, 6.0),
    "ai_projects_active": (0.0, 20.0),
    "ai_maturity_score": (0.0, 1.0),
    "regulatory_compliance_score": (0.0, 100.0),
    "ai_risk_management_score": (0.0, 100.0),
    "innovation_score": (0.0, 100.0),
    "jobs_displaced": (0.0, 3_000.0),
    "jobs_created": (0.0, 3_000.0),
    "reskilled_employees": (0.0, 5_000.0),
    "annual_revenue_usd_millions": (0.5, 12_000.0),
    "survey_year": (2023.0, 2026.0),
    "company_founding_year": (1980.0, 2026.0),
    "company_age": (0.0, 50.0),
}


def fix_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Valores fora do domínio documentado viram missing (imputados depois)."""
    df = df.copy()
    n_bad = 0
    for col, (lo, hi) in NUMERIC_DOMAINS.items():
        if col not in df.columns:
            continue
        # só conta valores que existem e estão fora do domínio (NaN não conta)
        bad = df[col].notna() & ~df[col].between(lo, hi)
        n_bad += int(bad.sum())
        df.loc[bad, col] = np.nan
    return df, n_bad


# ---------------------------------------------------------------------------
# 4) Typos em categorias -> categoria canônica (lookup, não merge)
# ---------------------------------------------------------------------------
# Variações conhecidas (do inject_dirty_data.py). Valor None = irrecuperável.
CATEGORY_MAP: dict[str, dict[str, str | None]] = {
    "country": {
        "brazil": "Brazil",
        "brasil": "Brazil",
        "usa": "USA",            # "USA " -> strip -> "USA" -> lower -> "usa"
        "unkown": None,
    },
    "industry": {
        "tech": "Technology",
        "manufactur.": "Manufacturing",
        "manufactur": "Manufacturing",
    },
    "company_size": {
        "startup": "Startup",
        "sme": "SME",
        "enterprise": "Enterprise",
    },
}

# Conjuntos canônicos por coluna (do resumo-ai_company_adoption.md).
# Segunda rede de segurança: qualquer valor fora desta lista vira missing.
CANONICAL_VALUES: dict[str, set[str]] = {
    "country": {
        "Argentina", "Australia", "Brazil", "Canada", "Chile", "China", "Colombia",
        "Egypt", "France", "Germany", "India", "Indonesia", "Italy", "Japan",
        "Kenya", "Malaysia", "Netherlands", "New Zealand", "Nigeria", "Philippines",
        "Poland", "Singapore", "South Africa", "South Korea", "Spain", "Sweden",
        "Thailand", "UK", "USA", "Vietnam",
    },
    "region": {"Africa", "Asia", "Europe", "North America", "Oceania", "South America"},
    "industry": {
        "Agriculture", "Consulting", "Education", "Finance", "Healthcare",
        "Logistics", "Manufacturing", "Retail", "Technology",
    },
    "company_size": {"Startup", "SME", "Enterprise"},
    "company_age_group": {"0-5 years", "6-15 years", "16-30 years", "30+ years"},
    "quarter": {"Q1", "Q2", "Q3", "Q4"},
    "ai_adoption_stage": {"none", "pilot", "partial", "full"},
    "data_privacy_level": {"Low", "Medium", "High"},
    "ai_ethics_committee": {"Yes", "No"},
    "ai_primary_tool": {
        "ChatGPT", "Claude", "Custom Internal AI", "Gemini", "GitHub Copilot", "Other",
    },
    "ai_use_case": {
        "Customer Support", "Fraud Detection", "HR Automation", "Marketing Automation",
        "Medical Diagnostics", "Predictive Maintenance", "Software Development",
        "Supply Chain Optimization",
    },
    "survey_source": {
        "WEF Survey", "McKinsey Report", "Internal Corporate Survey", "LinkedIn Poll",
    },
    "data_collection_method": {
        "API Scrape", "Online Survey", "Phone Interview", "Research Compilation",
    },
}

_UNKNOWN = "__irrecuperavel__"


def _canonicalize(series: pd.Series, col: str) -> pd.Series:
    """Aplica strip + lookup de typos + validação contra o conjunto canônico."""
    stripped = series.astype("string").str.strip()
    lowered = stripped.str.lower()

    lut = {k.lower(): (v if v is not None else _UNKNOWN)
           for k, v in CATEGORY_MAP.get(col, {}).items()}
    out = lowered.map(lut)
    # Não encontrado no lookup: mantém o valor original (apenas sem espaços).
    out = out.where(out.notna(), stripped)
    # Mapeado como irrecuperável: vira missing.
    out = out.replace(_UNKNOWN, pd.NA)
    # Rede de segurança: valor fora do conjunto canônico vira missing.
    canonical = CANONICAL_VALUES.get(col)
    if canonical:
        out = out.where(out.isin(canonical), pd.NA)
    return out


def fix_typos(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Canonicaliza todas as colunas categóricas (strip + lookup + validação)."""
    df = df.copy()
    n_fixed = 0
    for col in CANONICAL_VALUES:
        if col not in df.columns:
            continue
        original = df[col].astype("string").str.strip()
        result = _canonicalize(df[col], col)
        changed = ((original != result) & original.notna() & result.notna()) \
            | (original.notna() & result.isna())
        n_fixed += int(changed.sum())
        df[col] = result
    return df, n_fixed


# ---------------------------------------------------------------------------
# 5) Missing values (MCAR + MAR)
# ---------------------------------------------------------------------------
def impute_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Imputação por estratégia, na ordem certa.

    1. MAR: empresas em ai_adoption_stage == "none" não registram uso de IA
       -> years_using_ai = 0; treinamento/budget = mediana do grupo none.
    2. MCAR: numéricas -> mediana; categóricas -> moda.
    """
    df = df.copy()
    n_imputed = 0

    # 1. MAR (condicionado ao estágio)
    none_mask = df["ai_adoption_stage"] == "none"
    for col in ["years_using_ai"]:
        n_imputed += int(df.loc[none_mask, col].isna().sum())
        df.loc[none_mask, col] = df.loc[none_mask, col].fillna(0.0)
    for col in ["ai_training_hours", "ai_budget_percentage"]:
        med = df.loc[none_mask, col].median()
        n_imputed += int(df.loc[none_mask, col].isna().sum())
        df.loc[none_mask, col] = df.loc[none_mask, col].fillna(med)

    # 2. MCAR (aleatório)
    for col in NUMERIC_DOMAINS:
        if col in df.columns and df[col].isna().any():
            n_imputed += int(df[col].isna().sum())
            df[col] = df[col].fillna(df[col].median())
    for col in CANONICAL_VALUES:
        if col in df.columns and df[col].isna().any():
            n_imputed += int(df[col].isna().sum())
            df[col] = df[col].fillna(df[col].mode()[0])

    return df, n_imputed


# ---------------------------------------------------------------------------
# Pipeline completo + salvamento
# ---------------------------------------------------------------------------
def clean_pipeline(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, str]:
    """Executa a limpeza completa e devolve (df_limpo, relatório)."""
    n_start, n_cols = df.shape
    missing_start = int(df.isna().sum().sum())

    df, n_type = fix_column_types(df)
    df, n_dups = fix_duplicates(df)
    df, n_outliers = fix_outliers(df)
    df, n_typos = fix_typos(df)
    df, n_imputed = impute_missing(df)

    if save:
        Path(S1_CLEAN_PATH).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(S1_CLEAN_PATH, index=False)

    report = [
        "=" * 60,
        "RELATÓRIO DA LIMPEZA (antes × depois)",
        "=" * 60,
        f"Linhas: {n_start:,} -> {len(df):,}  "
        f"({n_dups:,} duplicatas removidas)",
        f"Células vazias: {missing_start:,} -> {int(df.isna().sum().sum()):,}",
        "-" * 60,
        f"Erros de tipo corrigidos : {n_type:>6,}",
        f"Outliers anulados (-> NaN): {n_outliers:>6,}",
        f"Typos/categorias corrig.: {n_typos:>6,}",
        f"Valores imputados        : {n_imputed:>6,}",
        "-" * 60,
        f"Arquivo salvo: {S1_CLEAN_PATH}" if save else "Arquivo NÃO salvo.",
        "=" * 60,
    ]
    return df, "\n".join(report)


# ---------------------------------------------------------------------------
# 6) Encoding das categóricas (opção 3.2): ordinal + binário + one-hot
# ---------------------------------------------------------------------------
# Ordinal: categorias COM ordem natural (mapeadas in-place, escala crescente).
ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "ai_adoption_stage": {"none": 0, "pilot": 1, "partial": 2, "full": 3},
    "company_size": {"Startup": 0, "SME": 1, "Enterprise": 2},
    "company_age_group": {"0-5 years": 0, "6-15 years": 1, "16-30 years": 2, "30+ years": 3},
    "data_privacy_level": {"Low": 0, "Medium": 1, "High": 2},
    "quarter": {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4},
}

# Binário: sim/não -> 0/1.
BINARY_MAPS: dict[str, dict[str, int]] = {
    "ai_ethics_committee": {"No": 0, "Yes": 1},
}

# One-hot: categorias SEM ordem natural (drop_first evita colinearidade
# perfeita com o intercepto da regressão linear).
ONEHOT_COLS = [
    "country", "region", "industry", "ai_primary_tool",
    "ai_use_case", "survey_source", "data_collection_method",
]


def encode_categoricals(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, str]:
    """Transforma as colunas categóricas em numéricas (opção 3.2).

    Estratégia por tipo de categoria:
      - Ordinal  (ordem natural)  -> mapeada in-place para escala 0..n.
      - Binário  (sim/não)        -> mapeada in-place para 0/1.
      - One-hot  (sem ordem)      -> expandida em k-1 colunas binárias
        (drop_first), cada uma nomeada `coluna_valor`.

    Exige o dataset limpo (3.1): os valores já são canônicos, então os
    mapeamentos cobrem tudo; se algo escapar, o relatório sinaliza.
    """
    df = df.copy()
    n_cols_start = df.shape[1]

    # 1) Ordinal + 2) Binário (in-place).
    unexpected = 0
    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        df[col] = df[col].map(mapping)
        unexpected += int(df[col].isna().sum())

    # 3) One-hot (drop_first): conta as colunas novas antes de expandir.
    n_unique = {col: int(df[col].nunique()) for col in ONEHOT_COLS}
    df = pd.get_dummies(df, columns=ONEHOT_COLS, drop_first=True)
    total_oh = sum(max(n_unique[col] - 1, 0) for col in ONEHOT_COLS)

    if save:
        Path(S2_ENCODED_PATH).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(S2_ENCODED_PATH, index=False)

    def _render(mapping: dict[str, int]) -> str:
        return "  ".join(f"{k}→{v}" for k, v in mapping.items())

    lines = [
        "=" * 60,
        "RELATÓRIO DO ENCODING (categóricas → numéricas)",
        "=" * 60,
        "Ordinal (ordem natural, in-place):",
    ]
    for col, mapping in ORDINAL_MAPS.items():
        lines.append(f"  {col:24s} : {_render(mapping)}")
    lines.append("Binário (0/1, in-place):")
    for col, mapping in BINARY_MAPS.items():
        lines.append(f"  {col:24s} : {_render(mapping)}")
    lines.append("One-hot (drop_first=True):")
    for col in ONEHOT_COLS:
        lines.append(f"  {col:24s} : {n_unique[col]} categorias -> {n_unique[col] - 1} colunas")
    lines += [
        "-" * 60,
        f"Categóricas processadas : {len(ORDINAL_MAPS) + len(BINARY_MAPS) + len(ONEHOT_COLS)}",
        f"  ordinal (in-place)     : {len(ORDINAL_MAPS)}",
        f"  binário (in-place)     : {len(BINARY_MAPS)}",
        f"  one-hot (novas colunas): {total_oh}",
        f"Colunas: {n_cols_start} -> {df.shape[1]}",
        f"Células vazias: {int(df.isna().sum().sum())}",
    ]
    if unexpected:
        lines.append(
            f"⚠️  {unexpected} valores fora dos mapeamentos (virariam NaN) — "
            "não deveria acontecer após a limpeza 3.1."
        )
    lines += [
        "-" * 60,
        f"Arquivo salvo: {S2_ENCODED_PATH}" if save else "Arquivo NÃO salvo.",
        "=" * 60,
    ]
    return df, "\n".join(lines)
