"""Injeta sujeira controlada no dataset limpo, gerando um arquivo "raw".

Estratégia (decidida com o grupo):
  - O CSV original (`company_ai_adoption.csv`) fica **INTACTO**.
  - A sujeira é adicionada como **NOVAS LINHAS** (não alteramos nenhuma linha
    existente), simulando "novos registros chegando com problema de qualidade".
  - O total de linhas sujas é **aleatório a cada execução**, entre 7.500 e
    10.000, distribuído aleatoriamente entre os 6 tipos abaixo.

Tipos de sujeira injetada:
  1. Duplicatas            -> cópias exatas de linhas existentes.
  2. Missing MCAR          -> NaN aleatório em colunas numéricas-chave.
  3. Missing MAR           -> empresas em `ai_adoption_stage == "none"` com
                              NaN em `years_using_ai`, `ai_training_hours` e
                              `ai_budget_percentage` (sem adoção, não registram).
  4. Outliers              -> valores impossíveis fora do domínio documentado.
  5. Erro de tipo          -> texto em coluna numérica (força limpeza/dtype).
  6. Typos em categóricas  -> variações de escrita/grafia.

Saída:
  - `company_ai_adoption_s0_raw.csv`  ->  original (150.000) + linhas sujas.

Uso:
    python scripts/inject_dirty_data.py [--seed 42]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
BASE = "original-dataset/company_ai_adoption.csv"
OUT = "company_ai_adoption_s0_raw.csv"

# Intervalo (inclusivo) do total de linhas sujas por execução.
TOTAL_MIN, TOTAL_MAX = 7_500, 10_000

# Pesos-base por tipo (mantêm as proporções relativas originais).
# Ordem: duplicatas, MCAR, MAR, outliers, erro de tipo, typos.
BASE_WEIGHTS = np.array([1000, 2500, 1500, 1000, 750, 750], dtype=float)

# Colunas afetadas por cada tipo.
MCAR_COLS = [
    "ai_training_hours",
    "ai_budget_percentage",
    "ai_investment_per_employee",
    "remote_work_percentage",
    "customer_satisfaction",
]
MAR_COLS = ["years_using_ai", "ai_training_hours", "ai_budget_percentage"]


def split_dirty(total: int, rng: np.random.Generator) -> list[int]:
    """Divide `total` em 6 cotas aleatórias (Dirichlet) somando exatamente total."""
    props = rng.dirichlet(BASE_WEIGHTS)
    counts = (props * total).astype(int)
    counts[-1] += total - counts.sum()  # corrige arredondamento
    return counts.tolist()


# ---------------------------------------------------------------------------
# Geradores de sujeira
# ---------------------------------------------------------------------------
def make_duplicates(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Cópias exatas (mantêm response_id/company_id -> duplicatas reais)."""
    return df.sample(n=n, random_state=rng).copy()


def make_mcar(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Missing completamente aleatório: NaN em algumas colunas numéricas."""
    batch = df.sample(n=n, random_state=rng).copy()
    # ~40% das células-alvo viram NaN => ~2 valores ausentes por linha, em média.
    for col in MCAR_COLS:
        mask = rng.random(len(batch)) < 0.40
        batch.loc[mask, col] = np.nan
    return batch


def make_mar(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Missing condicionado ao estágio: empresas sem adoção não têm esses campos."""
    pool = df[df["ai_adoption_stage"] == "none"]
    batch = pool.sample(n=n, random_state=rng, replace=True).copy()
    batch[MAR_COLS] = np.nan
    return batch


def make_outliers(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Valores impossíveis, fora do domínio documentado no README."""
    batch = df.sample(n=n, random_state=rng).copy()
    # ai_adoption_rate deve estar em [0, 100].
    batch.loc[:, "ai_adoption_rate"] = rng.choice([150.0, -5.0, 999.0], size=len(batch))
    # revenue_growth_percent documentado entre -5 e 30.
    batch.loc[:, "revenue_growth_percent"] = rng.choice([-999.0, 500.0], size=len(batch))
    # num_employees não pode ser zero.
    batch.loc[:, "num_employees"] = 0
    # satisfação está em escala 0-10.
    batch.loc[:, "customer_satisfaction"] = -1.0
    return batch


def make_type_errors(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Texto onde deveria haver número -> coluna passa a ser lida como object."""
    batch = df.sample(n=n, random_state=rng).copy()
    batch["num_employees"] = rng.choice(
        ["1,234", "N/A", "  ", "10.000"], size=len(batch)
    )
    batch["years_using_ai"] = rng.choice(["five", "?", "dois"], size=len(batch))
    return batch


def make_typos(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Variações de grafia em colunas categóricas."""
    batch = df.sample(n=n, random_state=rng).copy()
    batch["country"] = rng.choice(
        ["brazil", "USA ", "Brasil", "unkown"], size=len(batch)
    )
    batch["industry"] = rng.choice(["Tech", "tech ", "Manufactur."], size=len(batch))
    batch["company_size"] = rng.choice(["startup", "SME ", "enterprise"], size=len(batch))
    return batch


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Injeta sujeira controlada no dataset.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Fixar a semente (opcional, para reproduzir uma execução específica).",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)  # sem --seed, aleatório a cada execução

    df = pd.read_csv(BASE, low_memory=False)
    print(f"Base limpa:        {df.shape[0]:,} linhas x {df.shape[1]} colunas")

    # Total aleatório + divisão aleatória entre os 6 tipos.
    total_dirty = int(rng.integers(TOTAL_MIN, TOTAL_MAX + 1))
    n_dups, n_mcar, n_mar, n_outliers, n_type, n_typos = split_dirty(total_dirty, rng)

    # 1. Duplicatas mantêm o response_id original (cópias reais).
    dups = make_duplicates(df, n_dups, rng)

    # 2. Demais sujeiras são "novos registros" -> response_id sequencial novo.
    dirty_others = pd.concat(
        [
            make_mcar(df, n_mcar, rng),
            make_mar(df, n_mar, rng),
            make_outliers(df, n_outliers, rng),
            make_type_errors(df, n_type, rng),
            make_typos(df, n_typos, rng),
        ],
        ignore_index=True,
    )
    start_id = df["response_id"].max() + 1
    dirty_others["response_id"] = range(start_id, start_id + len(dirty_others))

    # 3. Embaralha a porção suja (dups + demais), sem tocar nos response_id.
    tail = pd.concat([dups, dirty_others], ignore_index=True)
    tail = tail.sample(frac=1.0, random_state=rng).reset_index(drop=True)

    # 4. Monta o raw: original intacto + porção suja embaralhada.
    raw = pd.concat([df, tail], ignore_index=True)
    raw.to_csv(OUT, index=False)

    # ---- Relatório do que foi injetado ----
    missing_cells = raw.isna().sum().sum()
    n_rows = len(raw)
    n_dup_rows = raw.duplicated().sum()
    print(f"Total de sujeira:  {total_dirty:,} linhas (aleatório entre {TOTAL_MIN:,} e {TOTAL_MAX:,})")
    print(f"  duplicatas:       {n_dups:,}")
    print(f"  missing MCAR:     {n_mcar:,}")
    print(f"  missing MAR:      {n_mar:,}")
    print(f"  outliers:         {n_outliers:,}")
    print(f"  erro de tipo:     {n_type:,}")
    print(f"  typos:            {n_typos:,}")
    print(f"Raw gerado:        {n_rows:,} linhas x {raw.shape[1]} colunas")
    print(f"Células ausentes:  {missing_cells:,} ({(missing_cells / (n_rows * raw.shape[1])) * 100:.3f}% das células)")
    print(f"Linhas duplicadas: {n_dup_rows:,}")
    print(f"Arquivo salvo:     {OUT}")


if __name__ == "__main__":
    main()
