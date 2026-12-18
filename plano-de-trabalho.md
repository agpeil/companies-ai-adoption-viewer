# Plano de Trabalho — Menu obrigatório + Demo de Análise

> Projeto: **companies-ai-adoption-viewer** · Trabalho 2 · Programação para Data Science
>
> Objetivo: cumprir o **menu obrigatório** do enunciado (9 opções) e, ao mesmo
> tempo, oferecer uma **demo guiada** que percorre os gráficos na ordem com `Enter`.

## 1. Conceito: menu obrigatório + demo como submenu

O enunciado exige um menu por **funcionalidade**, com estas opções obrigatórias
(*"Students may add more options, but these are mandatory"*):

> **1. Load Dataset · 2. Data Exploration · 3. Data Preprocessing ·
> 4. Feature Engineering & Selection · 5. Train Model · 6. Evaluate Model ·
> 7. Make Predictions · 8. Visualize Results · 9. Exit**

A **demo guiada** (percorrer com `Enter`) e o **índice de gráficos** não
conflitam com isso: viram **submenu** dentro de *Data Exploration →
Visualizations*. Assim o programa cumpre 100% o enunciado **e** mantém a ideia da
apresentação narrativa.

## 2. Menu principal (obrigatório)

```
================  ADOÇÃO DE IA NAS EMPRESAS  ================
 1. Load Dataset
 2. Data Exploration
      2.1 Basic statistics           (ficha, describe, missing report)
      2.2 Visualizations             (submenu: demo + índice de gráficos)
 3. Data Preprocessing
      3.1 Missing value handling     (detecção + imputação)
      3.2 Encoding                   (one-hot / ordinal / label)
 4. Feature Engineering & Selection
 5. Train Model                      (Linear Regression / Naive Bayes)
 6. Evaluate Model                   (métricas + interpretação)
 7. Make Predictions                 (prever em dados novos)
 8. Visualize Results                (predito×observado, confusão, coeficientes)
 9. Exit
============================================================
```

- A opção **1 (Load Dataset)** lê `company_ai_adoption_raw.csv` (com sujeira) —
  o pré-processamento (opção 3) é que limpa e prepara os dados.
- As opções **2–8** são as etapas do pipeline de ML.
- A **demo** e o **índice de gráficos** ficam em **2.2 Visualizations**.

## 3. Submenu de visualizações (opção 2.2)

```
------------  VISUALIZAÇÕES  ------------
 0. ▶ Demo guiada (Enter avança)
 ----------------------------------------
 1.  Contexto & ficha do dataset
 2.  Distribuição da adoção de IA
 3.  Estágios de adoção (desbalanceamento)
 4.  Adoção por indústria
 5.  Adoção por região
 6.  Adoção por porte
 7.  Tendência temporal (2023–2026)
 8.  Correlação dos preditores (heatmap)
 9.  Investimento × adoção
10.  Treinamento × adoção
11.  Maturidade × adoção (multicolinearidade)
12.  Treinamento × produtividade
13.  Impacto no emprego (deslocados × criados)
14.  Regressão: predito × observado + métricas
15.  Regressão: o que mais pesa (coeficientes)
16.  Classificação: matriz de confusão
17.  Classificação: desempenho por classe
18.  Conclusão: síntese dos fatores
 Q.  Voltar
-----------------------------------------
```

- A **opção 0** é a demo: atravessa os gráficos na ordem com `Enter`.
- As **opções 1–18** são o "índice" — o usuário pode saltar direto pra qualquer gráfico.

## 4. Arco narrativo (a "linha da história" do `Enter`)

Organizar em **6 atos**, cada um respondendo uma pergunta explícita:

| Ato | Pergunta que responde | Gráficos |
|---|---|---|
| **A. Contexto** | "Do que se trata e de onde vêm os dados?" | ficha do dataset (não é gráfico) |
| **B. Panorama** | "Como está a adoção hoje?" | 2–6 |
| **C. A pergunta** | "Ela está crescendo? O que explica isso?" | 7 |
| **D. Relações** | "Quais fatores se associam à adoção?" | 8–13 |
| **E. Modelagem** | "Dá pra prever? Com que precisão? O que mais importa?" | 14–17 |
| **F. Conclusão** | "Qual a resposta final?" | 18 |

Lógica: **mostro → pergunto → investigo → modelo → respondo**. Isso transforma a demo numa
apresentação, não numa lista solta de gráficos.

## 5. Índice detalhado dos gráficos

> Legenda: ★ = essencial · ○ = opcional (corta se precisar enxugar).

| # | Título | Tipo | Variáveis | Insight que mostra |
|---|---|---|---|---|
| 1 | Ficha do dataset | cartão/tabela | — | 150k×43, 10k empresas, 0% missing (original) |
| 2 | Distribuição da adoção | histograma + KDE | `ai_adoption_rate` | adota ~30–40 na média |
| 3 | Estágios de adoção | barplot | `ai_adoption_stage` | partial 52.5% (desbalanceamento) |
| 4 | Adoção por indústria ★ | boxplot | `industry` × `ai_adoption_rate` | Technology lidera (42.5) |
| 5 | Adoção por região | barplot | `region` | Oceania (39.4) / NA (39.2) no topo |
| 6 | Adoção por porte | barplot | `company_size` | Enterprise (42.8) ≫ Startup (34.9) |
| 7 | Tendência temporal ★ | linha | `survey_year`/`quarter` | 33.5 (2023) → 39.2 (2026) |
| 8 | Correlação preditores × alvo ★ | heatmap | top preditores | maturidade 0.84, budget 0.74 |
| 9 | Investimento × adoção | scatter + tendência | `ai_budget_percentage` × alvo | corr 0.74 |
| 10 | Treinamento × adoção | scatter | `ai_training_hours` × alvo | corr 0.73 |
| 11 | Maturidade × adoção ○ | scatter | `ai_maturity_score` × alvo | corr 0.84 + alerta multicolinearidade |
| 12 | Treinamento × produtividade ★ | scatter | `ai_training_hours` × `productivity_change_percent` | ROI da capacitação |
| 13 | Impacto no emprego | barplot pareado | `jobs_displaced` × `jobs_created` | balanço de empregos |
| 14 | Regressão: predito × observado ★ | scatter + linha 45° | predito × `ai_adoption_rate` | + tabela MAE/RMSE/R² |
| 15 | O que mais pesa ★ | barplot horizontal | coeficientes da regressão | fatores que mais impulsionam |
| 16 | Matriz de confusão | heatmap 4×4 | `ai_adoption_stage` | onde o Naive Bayes erra |
| 17 | Desempenho por classe | barplot | macro-F1 / recall por classe | falha em `full`/`none` |
| 18 | Síntese final | resumo visual | top fatores | a resposta da pergunta |

São **17 gráficos + 1 ficha**, agrupados em 6 atos. Para apresentação com limite de tempo,
dá pra cortar para ~12 mantendo os ★.

## 6. Cuidados técnicos

1. **Dado "raw" (sujeira controlada):** o `Load Dataset` lê
   `company_ai_adoption_raw.csv`, que contém o original + 7.500–10.000 linhas
   sujas (duplicatas, missing MCAR/MAR, outliers, erros de tipo, typos) injetadas
   por `scripts/inject_dirty_data.py`. Ler com `low_memory=False` (colunas de tipo
   misto) e limpar na opção *Data Preprocessing*.
2. **Agregados (indústria/região/país):** nos gráficos *descritivos* (atos B–D),
   calcular a média sobre o painel inteiro é ok — é só descrição. O **data
   leakage** só aparece quando esses agregados viram *features do modelo* (aí
   precisam ser `lagged`, usando só o passado). Mencionar isso nos gráficos 8/11
   e no relatório.
3. **Validação anti-leakage no painel:** split **temporal** (treina 2023–2025,
   testa 2026) ou `GroupKFold` por `company_id`. Nunca `train_test_split`
   aleatório por linha (misturaria as ~15 respostas da mesma empresa).
4. **Imputação sem leakage:** calcular média/mediana **só no treino**
   (`fit_transform` no treino, `transform` no teste). Para missing MAR
   (condicionado ao estágio), imputar **por grupo** (média por setor/estágio).
5. **`ai_adoption_stage` é derivado de `ai_adoption_rate`** — ao modelar o
   estágio, não usar a taxa contínua como preditor (leakage direto).
6. **Multicolinearidade:** `ai_maturity_score`/`ai_budget_percentage`/
   `ai_training_hours`/`task_automation_rate` fortemente correlacionados —
   considerar regularização (Ridge/Lasso) ou seleção de features.
7. **Sequência "next (Enter)":** usar `input("Enter para continuar...")` entre um
   `plt.show()` e o próximo. Cada gráfico vira uma função
   (`plot_distribuicao()`, `plot_industria()`, ...), e o menu é um `dict`
   mapeando número → função. A demo é um `for` sobre a lista de funções na ordem.

## 7. Próximos passos

- [x] Definir conceito: menu obrigatório (9 opções) + demo como submenu.
- [x] Criar o script de injeção de sujeira (`scripts/inject_dirty_data.py`).
- [ ] Montar o esqueleto do menu (`main.py` ou módulo `analysis/`).
- [ ] Implementar `Load Dataset` + relatório de qualidade (antes/depois da limpeza).
- [ ] Implementar `Data Preprocessing` (missing + encoding) sobre o `raw`.
- [ ] Implementar as funções de plot na ordem do índice.
- [ ] Implementar modelos (Linear Regression + Naive Bayes) com validação anti-leakage.
- [ ] Escolher biblioteca: matplotlib puro ou seaborn.
- [ ] Definir saída: interativa (janela) + salvar PNG em `output/`.
- [ ] Escrever o **notebook** (`.ipynb`) em paralelo ao script (entrega exige os dois).
