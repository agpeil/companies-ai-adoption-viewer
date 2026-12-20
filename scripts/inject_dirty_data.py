"""Injeta sujeira controlada no dataset limpo, gerando um arquivo "raw".

Estratégia (decidida com o grupo):
  - O CSV original (`company_ai_adoption.csv`) fica **INTACTO**.
  - A sujeira é adicionada como **NOVAS LINHAS** (não alteramos nenhuma linha
    existente), simulando "novos registros chegando com problema de qualidade".
  - Tudo é **dinâmico**: sem `--seed`, cada execução sorteia um "perfil de
    sujeira" diferente — total de linhas (7.500–10.000), divisão entre os
    6 tipos, fração de células atacadas por linha e variantes de typo/outlier.
    Resultado: o raw e os números da limpeza mudam a cada rodada.
  - Com `--seed texto`, a rodada é **exatamente reproduzível** (use para
    fixar os números que serão citados no relatório). O texto é convertido
    numa semente numérica via SHA-256 (numpy só aceita inteiro; hash() do
    Python não serve porque muda a cada processo).

Tipos de sujeira injetada:
  1. Duplicatas            -> cópias exatas de linhas existentes.
  2. Missing MCAR          -> NaN aleatório em colunas numéricas-chave.
  3. Missing MAR           -> empresas em `ai_adoption_stage == "none"` com
                               NaN em `years_using_ai`, `ai_training_hours` e
                               `ai_budget_percentage` (sem adoção, não registram).
  4. Outliers              -> valores impossíveis fora do domínio documentado.
  5. Erro de tipo          -> texto em coluna numérica (força limpeza/dtype).
  6. Typos em categóricas  -> variações de escrita/grafia.

IMPORTANTE (sincronia): os "pools" de variantes abaixo são cobertos pela
limpeza em `app/preprocessing.py` (WORD_NUMBERS, CATEGORY_MAP, domínios).
Se adicionar uma variante nova aqui, adicione o reparo lá também.

Escolha deliberada: NÃO usamos "NA", "NULL", "null", "None", "" (vazio) nos
pools de erro de tipo — o pd.read_csv converte essas variantes em NaN
automaticamente na leitura, então elas nunca exercitariam o reparo de dtype
(entrariam como "célula vazia", não "erro de tipo"). Missing de verdade já
vem dos geradores MCAR/MAR; "N/A" é mantido de propósito como exemplo de
marcador textual que o parser engole.

Saída:
  - `company_ai_adoption_s0_raw.csv`  ->  original (150.000) + linhas sujas.

Uso:
    python scripts/inject_dirty_data.py            # sujeira nova a cada rodada
    python scripts/inject_dirty_data.py --seed fixed  # reproduzível (relatório)
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
BASE = "original-dataset/company_ai_adoption.csv"
OUT = "company_ai_adoption_s0_raw.csv"

# Intervalo (inclusivo) do total de linhas sujas por execução.
TOTAL_MIN, TOTAL_MAX = 7_500, 10_000

# Nenhum tipo fica de fora em rodada alguma: cota mínima por tipo.
FLOOR = 200

# Colunas afetadas por cada tipo.
MCAR_COLS = [
    "ai_training_hours",
    "ai_budget_percentage",
    "ai_investment_per_employee",
    "remote_work_percentage",
    "customer_satisfaction",
]
MAR_COLS = ["years_using_ai", "ai_training_hours", "ai_budget_percentage"]

# Pools de variantes (valores possíveis por célula atacada).
OUTLIER_SPECS: dict[str, list[float]] = {
    "ai_adoption_rate":       [150.0, -5.0, 999.0],
    "revenue_growth_percent": [-999.0, 500.0],
    "num_employees":          [0.0, -1.0],
    "customer_satisfaction":  [-1.0, 15.0],
}
TYPE_ERROR_POOLS: dict[str, list[str]] = {
    "num_employees":  ["1,234", "10.000", "2.500", "N/A", "  ", "abc"],
    "years_using_ai": ["five", "two", "one", "dois", "um", "?", "dois "],
}
TYPO_POOLS: dict[str, list[str]] = {
    "country":      ["brazil", "Brasil", "USA ", "uSA", "unkown", "BRAZIL"],
    "industry":     ["Tech", "tech ", "Manufactur.", "manufactur"],
    "company_size": ["startup", "SME ", "enterprise", "Startup "],
}


def seed_from_text(text: str) -> int:
    """Converte uma string qualquer numa semente inteira, de forma estável.

    SHA-256 garante o mesmo número em qualquer máquina/processo (diferente do
    hash() do Python, que é randomizado por execução). Aceita também números
    puros, para manter compatibilidade com o uso antigo (--seed 42).
    """
    if text.isdigit():
        return int(text)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def split_dirty(total: int, rng: np.random.Generator) -> tuple[list[int], np.ndarray]:
    """Divide `total` em 6 cotas com pesos sorteados a cada execução.

    Os pesos variam de rodada em rodada, então a composição da sujeira
    (quanto é duplicata, quanto é outlier...) muda sempre. O piso FLOOR
    garante que todos os 6 tipos apareçam — a limpeza sempre tem serviço.
    """
    weights = rng.uniform(0.5, 3.0, size=6)          # perfil sorteado da rodada
    props = rng.dirichlet(weights)
    counts = (props * total).astype(int)
    counts[-1] += total - counts.sum()               # soma exata após arredondar
    counts = np.maximum(counts, FLOOR)               # cota mínima por tipo
    excess = int(counts.sum() - total)
    if excess > 0:
        counts[int(np.argmax(counts))] -= excess     # devolve o excedente
    counts[-1] += total - counts.sum()               # garantia final
    return counts.tolist(), weights


# ---------------------------------------------------------------------------
# Geradores de sujeira
# ---------------------------------------------------------------------------
def make_duplicates(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Cópias exatas (mantêm response_id/company_id -> duplicatas reais)."""
    return df.sample(n=n, random_state=rng).copy()


def make_mcar(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Missing completamente aleatório: NaN em algumas colunas numéricas.

    A probabilidade de ataque é sorteada POR COLUNA e POR EXECUÇÃO, então o
    total de células vazias muda de rodada em rodada.
    """
    batch = df.sample(n=n, random_state=rng).copy()
    for col in MCAR_COLS:
        p = rng.uniform(0.15, 0.60)                  # perfil da rodada
        mask = rng.random(len(batch)) < p
        batch.loc[mask, col] = np.nan
    return batch


def make_mar(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Missing condicionado ao estágio: empresas sem adoção não têm esses campos.

    O conjunto de colunas apagadas (2 ou 3 das 3) também é sorteado.
    """
    pool = df[df["ai_adoption_stage"] == "none"]
    batch = pool.sample(n=n, random_state=rng, replace=True).copy()
    k = int(rng.integers(2, 4))
    cols = list(rng.choice(MAR_COLS, size=k, replace=False))
    batch[cols] = np.nan
    return batch


def make_outliers(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Valores impossíveis, fora do domínio documentado no README.

    Cada coluna é atacada numa fração aleatória das linhas (sorteada por
    execução), então o número de células anuladas pela limpeza varia.
    """
    batch = df.sample(n=n, random_state=rng).copy()
    for col, values in OUTLIER_SPECS.items():
        p = rng.uniform(0.4, 0.9)
        mask = rng.random(len(batch)) < p
        batch.loc[mask, col] = rng.choice(values, size=int(mask.sum()))
    return batch


def make_type_errors(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Texto onde deveria haver número -> coluna passa a ser lida como object."""
    batch = df.sample(n=n, random_state=rng).copy()
    for col, pool in TYPE_ERROR_POOLS.items():
        batch[col] = batch[col].astype(object)  # aceita strings no ataque mascarado
        p = rng.uniform(0.5, 1.0)
        mask = rng.random(len(batch)) < p
        batch.loc[mask, col] = rng.choice(pool, size=int(mask.sum()))
    return batch


def make_typos(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Variações de grafia em colunas categóricas."""
    batch = df.sample(n=n, random_state=rng).copy()
    for col, pool in TYPO_POOLS.items():
        p = rng.uniform(0.6, 1.0)
        mask = rng.random(len(batch)) < p
        batch.loc[mask, col] = rng.choice(pool, size=int(mask.sum()))
    return batch


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Injeta sujeira controlada no dataset.")
    parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="Texto fixo para reproduzir a rodada (use: --seed fixed). "
             "Sem ele, o perfil de sujeira é novo a cada execução.",
    )
    args = parser.parse_args()

    seed = seed_from_text(args.seed) if args.seed is not None else None
    rng = np.random.default_rng(seed)  # sem --seed, perfil novo a cada execução
    mode = f"seed={args.seed}" if args.seed is not None else "aleatório (sem seed)"

    df = pd.read_csv(BASE, low_memory=False)
    print(f"Base limpa:        {df.shape[0]:,} linhas x {df.shape[1]} colunas")
    print(f"Modo:              {mode}")

    # Total aleatório + divisão aleatória entre os 6 tipos (perfil da rodada).
    total_dirty = int(rng.integers(TOTAL_MIN, TOTAL_MAX + 1))
    (n_dups, n_mcar, n_mar, n_outliers, n_type, n_typos), weights = split_dirty(total_dirty, rng)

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
    print(f"Perfil da rodada:  pesos sorteados {np.round(weights, 2).tolist()}")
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
