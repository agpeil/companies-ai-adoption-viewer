"""Gera notebooks/analise.ipynb — o documento narrativo completo.

O notebook É o relatório: cada trecho tem (a) código com conclusões como
comentários (exigência da professora), (b) interpretação em markdown do que
aquela saída significa para o estudo. A narrativa dos gráficos vem do
viz.NARRATIVE (mesma fonte da demo guiada) — 1 lógica, 2 frontends.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import visualization as viz  # noqa: E402

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------
md("""# Adoção de IA nas Empresas — análise completa

> Trabalho 2 · Programação para Data Science
>
> Dataset: painel **sintético/compilado** (Kaggle, licença CC0) — 150.000 registros × 43 variáveis,
> 10.000 empresas acompanhadas por 4 anos (2023–2026), ~15 respostas por empresa.
>
> **Pergunta central do estudo: adotar IA vale a pena — e para quem?**
>
> *Este notebook é o documento final: contém o código, as interpretações de cada etapa
> (em texto) e as conclusões da análise (também como comentários no código, conforme o
> enunciado). O script interativo `main.py` é o mesmo estudo em formato de menu.*""")

md("""## Setup — "1 lógica, 2 frontends"

Este notebook importa as **mesmas funções** do menu interativo (`main.py`): toda a lógica vive
em `app/` (`data_loader`, `preprocessing`, `features`, `models`, `evaluation`, `predictions`,
`visualization`). Os números aqui são **idênticos** aos do script.

O dado de trabalho é o **S0** — `company_ai_adoption_s0_raw.csv` (raiz): o original Kaggle
(intocado em `original-dataset/`) + ~9.000 linhas de sujeira controlada, injetadas com
`--seed fixed` (reprodutível: qualquer um regenera o mesmo arquivo).""")

code("""%matplotlib inline
import os
import sys
from pathlib import Path

# Garante o repo na raiz do sys.path E do cwd (o notebook vive em notebooks/,
# mas os caminhos do app/ são relativos à raiz do projeto).
ROOT = Path.cwd().resolve()
if not (ROOT / "app").exists() and (ROOT.parent / "app").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from app import visualization as viz
from app.data_loader import load_raw, quality_report
from app.evaluation import evaluate_all
from app.features import feature_pipeline
from app.models import train_all
from app.predictions import PROFILE_FIELDS, predict_profile, profile_report
from app.preprocessing import clean_pipeline, encode_categoricals""")

# ---------------------------------------------------------------------------
md("""## 1. Carregar o S0 (raw sujo)

A sujeira é **controlada** (gerada por `scripts/inject_dirty_data.py`): duplicatas, missing
MCAR/MAR, outliers, erros de tipo e typos — adicionada como *novas linhas*, simulando
"registros chegando com má qualidade". A ficha de qualidade mostra o tamanho do estrago.""")

code("""# CONCLUSÃO desta etapa: o S0 chega com 159.128 linhas (9.128 a mais que o
# original), 3.458 células vazias e 696 duplicatas — sujeira controlada,
# em escala pequena (~2% das linhas), mas suficiente para exercitar a limpeza.
raw = load_raw()
print(quality_report(raw))""")

md("""**Interpretação:** o dataset de trabalho é o original + sujeira injetada como *novas
linhas* (nenhuma linha original foi alterada). As colunas numéricas com tipo misto
(`num_employees`, `years_using_ai`) são o sinal de texto injetado onde deveria haver número — o
primeiro alvo da limpeza.""")

# ---------------------------------------------------------------------------
md("""## 2. Limpeza (opção 3.1)

Pipeline de 5 passos encadeados: **tipos** (texto injetado em colunas numéricas) →
**duplicatas** → **outliers** (fora do domínio documentado viram missing) → **typos**
(lookup + validação contra os valores canônicos) → **imputação** (MAR por estágio primeiro,
depois MCAR com mediana/moda). Salva o estágio S1.""")

code("""# Limpeza completa (5 passos encadeados). CONCLUSÃO (S0 fixo): 696 duplicatas
# removidas; 3.458 células vazias -> 0; 4.002 erros de tipo reparados; 5.111 typos
# canonicalizados; 5.672 valores imputados. S1 fica com 158.432 linhas e 0 missing.
clean, report = clean_pipeline(raw, save=True)
print(report)""")

md("""**Interpretação:** a limpeza removeu ~0,4% das linhas (duplicatas) e preencheu todas as
células vazias. Os outliers "anulados" (4.100 fora do domínio) viraram missing e foram
imputados em seguida — ninguém fica de fora, mas os valores impossíveis não contaminam as
análises. O S1 é a base de tudo que vem depois.""")

# ---------------------------------------------------------------------------
md("""## 3. Encoding (opção 3.2)

Categóricas viram números: **ordinal** para as com ordem natural (estágio, porte, faixa
etária, privacidade, trimestre), **binário** para sim/não (comitê de ética) e **one-hot**
com `drop_first` para as sem ordem (país, região, setor, ferramenta, caso de uso, fonte,
método). Salva o estágio S2.""")

code("""# Encoding das 13 categóricas. CONCLUSÃO: 43 -> 96 colunas 100% numéricas
# (5 ordinais + 1 binária + 60 one-hot); só company_id segue texto (identificador).
# drop_first evita colinearidade perfeita com o intercepto da regressão.
encoded, report = encode_categoricals(clean, save=True)
print(report)""")

md("""**Interpretação:** os modelos (Linear Regression e Naive Bayes) só aceitam números — este
passo é a ponte final. A escolha da técnica importa: estágio de adoção tem ordem natural
(ordinal), país não tem (one-hot). Encoding errado pioraria a métrica.""")

# ---------------------------------------------------------------------------
md("""## 4. Feature Engineering & Seleção (opção 4)

**Lista congelada:** das 6 candidatas testadas, só `investimento_absoluto` =
`ai_budget_percentage` × `annual_revenue_usd_millions` subiu o R² de teste.

O ranking de correlação mostra a **armadilha de leakage**: `ai_adoption_stage` e os outcomes
(`productivity_change_percent`, `revenue_growth_percent`) lideram a lista, mas são
**consequências** da adoção, não preditores — a lista congelada os exclui de propósito.
Salva o estágio S3.""")

code("""# Feature congelada + ranking de correlação. CONCLUSÃO: investimento_absoluto
# é a 19ª mais correlacionada (r = +0,28); o topo do ranking (estágio +0,86 e os
# outcomes) é leakage — usar a resposta/consequência para prever a resposta infla
# o R² artificialmente (0,745 -> 0,847 no teste do plano), por isso ficam de fora.
features_df, report = feature_pipeline(encoded, save=True)
print(report)""")

md("""**Interpretação:** uma seleção ingênua por correlação escolheria `ai_adoption_stage` — que é
a própria taxa "embrulhada" em faixas. Usá-la seria **data leakage**: o modelo parece melhor
no teste, mas falha na prática (no mundo real o estágio não é conhecido antes de prever a
taxa). A lista final do modelo (22 numéricas + `investimento_absoluto`) evita essa armadilha.""")

# ---------------------------------------------------------------------------
md("""## 5. Treinamento (opção 5)

Split **temporal anti-leakage** (treino 2023–2025, teste 2026 — nunca aleatório, porque o
painel tem ~15 linhas por empresa). Linear Regression prevê a taxa de adoção; GaussianNB
prevê o estágio; os dois usam os **mesmos 23 preditores**.""")

code("""# Treino dos dois modelos no split temporal. CONCLUSÃO dos coeficientes: o que
# mais pesa na adoção é o Nº de ferramentas em uso (+1,97 por ferramenta) e o
# orçamento de IA (+0,99 por p.p.) — adotar é investir em ferramentas e dinheiro.
# Os priors do NB (none 4,1% ... full 0,9%) já anunciam o desbalanceamento.
models, splits, report = train_all(features_df)
print(report)""")

md("""**Interpretação:** o split temporal é obrigatório neste painel: embaralhar as linhas deixaria
a mesma empresa no treino e no teste (o modelo decoraria a empresa em vez de aprender o
padrão). Os coeficientes já contam uma história — ferramentas e orçamento dominam.""")

# ---------------------------------------------------------------------------
md("""## 6. Avaliação (opção 6)

Tudo é medido no **ano de teste** (2026). A classificação é avaliada com **macro-F1**
(obrigatória pelo desbalanceamento) e o relatório inclui o experimento de alvos
alternativos do NB.""")

code("""# Avaliação no ano de teste. CONCLUSÕES: (1) LR explica 82,5% da variação e
# reduz o erro típico em 60% vs. chutar a média — modelo útil de verdade;
# (2) NB tem acurácia 0,61 e macro-F1 0,47; a confusão acontece SÓ entre vizinhos
# (zero células none<->full) — o estágio é faixa da taxa contínua;
# (3) binarizar o alvo ("avançado × básico") sobe a macro-F1 para 0,75: o gargalo
# do NB é o alvo derivado + desbalanceado, não o algoritmo.
report, metrics = evaluate_all(models, splits, features_df)
print(report)""")

md("""**Interpretação:** a regressão entrega valor real (erro típico ~4,8 p.p. numa escala de
0–100). O NB é honesto: as classes raras (full = 1,1%) são seu ponto fraco — pouco exemplo,
pouco aprendizado — mas quando erra, erra "de pertinho" (pilot↔partial), nunca confundindo
extremos. O experimento de alvos fecha a discussão: simplificar a pergunta melhora a métrica,
mas perde granularidade.""")

# ---------------------------------------------------------------------------
md("""## 7. A história em 5 atos

*mostro → pergunto → investigo → modelo → concluo* — 21 gráficos, cada um com sua
narrativa. Os 16 primeiros são descritivos; os 5 últimos consomem as métricas acima.""")

ACT_CONCLUSIONS = {
    "A. Abertura — mostro":
        "**Conclusão do ato:** temos um painel rico e limpo — 158.432 registros prontos "
        "para sustentar a análise.",
    "B. Panorama — pergunto":
        "**Conclusão do ato:** a adoção é desigual — concentrada em tecnologia, países ricos "
        "e empresas grandes, crescendo ~2 p.p. ao ano. A pergunta que fica: esse padrão paga?",
    "C. Vale a pena? — investigo":
        "**Conclusão do ato:** o retorno cresce com o estágio (receita 0,5% → 10,5%) e com o "
        "investimento (full investe 24,6× mais que none) — os descritivos sustentam a hipótese "
        "\"adotar mais, rende mais\".",
    "D. Modelagem":
        "**Conclusão do ato:** o modelo prevê bem (R² 0,825) e os erros do classificador são "
        "vizinhos — limitação estrutural de um alvo que é faixa de variável contínua.",
    "E. Conclusão":
        "**Conclusão do ato:** vale a pena, para quem investe — em ferramentas, orçamento e "
        "treinamento.",
}

for act, numbers in viz.DEMO_ACTS:
    md(f"### {act}")
    for n in numbers:
        title = dict(viz.CHART_INDEX)[n]
        md(f"**{n}. {title}** — {viz.NARRATIVE[n]}")
        if n in viz.RESULT_CHARTS:
            code(f"fig = viz.build_result_figure({n}, metrics, models['lr'])\nfig")
        else:
            code(f"fig = viz.CHART_FUNCS[{n}](clean)\nfig")
    md(ACT_CONCLUSIONS[act])

# ---------------------------------------------------------------------------
md("""## 8. Simulação de perfil (opção 7)

Dois perfis opostos respondem o "vale a pena? para quem?": o usuário informa 6 campos-chave
(o restante entra com a mediana do treino) e os 3 modelos encadeiam a resposta —
perfil → adoção → retorno.""")

code("""# Simulação encadeando os 3 modelos. CONCLUSÃO: entre o perfil conservador
# (orçamento 2%, 1 ferramenta) e o agressivo (20%, 6 ferramentas) a taxa prevista
# vai de 19,6 a 62,5 e a produtividade esperada de +2,1% a +19,7% — o retorno
# marginal da adoção é grande para quem investe.
train_df = splits["lr"][0]
defaults = {col: float(train_df[col].median()) for col, _ in PROFILE_FIELDS}

conservador = {"ai_budget_percentage": 2.0, "num_ai_tools_used": 1.0,
               "ai_training_hours": 5.0, "years_using_ai": 1.0}
agressivo = {"ai_budget_percentage": 20.0, "num_ai_tools_used": 6.0,
             "ai_training_hours": 60.0, "years_using_ai": 8.0}

print(profile_report(predict_profile(models, train_df, conservador), conservador, defaults))
print()
print(profile_report(predict_profile(models, train_df, agressivo), agressivo, defaults))""")

md("""**Interpretação:** os mesmos modelos treinados respondem perguntas novas — é o uso prático
do estudo. A diferença de +17,6 p.p. de produtividade entre os dois perfis resume a resposta
da pergunta central.""")

# ---------------------------------------------------------------------------
md("""## 9. Conclusões e limitações (resumo final)

**O que os dados mostram:**

- **A regressão funciona:** R² ≈ 0,825 — explica 82,5% da variação da adoção e reduz o erro
  típico em ~60% frente ao baseline ingênuo (chutar a média); 90% dos erros ≤ 9,9 p.p.
- **A classificação é honesta:** acurácia ≈ 0,61 e macro-F1 ≈ 0,47; a matriz de confusão tem
  **zero** erros entre extremos (none↔full) — quando o NB erra, erra entre estágios vizinhos.
- **O gargalo do NB é o alvo, não o algoritmo:** o estágio é uma faixa da taxa contínua;
  simplificar a pergunta (binário "avançado × básico") sobe a macro-F1 para ≈ 0,75.
- **Vale a pena:** entre um perfil conservador e um agressivo, a produtividade esperada vai
  de +2,1% a +19,7% — o retorno cresce com investimento em treinamento, orçamento e
  ferramentas.

**Limitações (declaradas):**

- Dados **sintéticos/compilados** — as conclusões valem como exercício analítico.
- **Correlação ≠ causalidade** — nada aqui estabelece efeito causal.
- **Classes raras** (full = 1,1%) limitam o aprendizado do classificador.
- O **GaussianNB assume independência** entre features — violada neste dataset
  (orçamento, maturidade e ferramentas são correlacionados): por isso a regressão domina.
- Unidades temporais ambíguas (`ai_training_hours`, orçamento) foram assumidas como **anuais**.""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb["metadata"]["language_info"] = {"name": "python", "version": "3.11"}

out = Path("notebooks/analise.ipynb")
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print(f"Notebook gerado: {out} ({len(cells)} células)")
