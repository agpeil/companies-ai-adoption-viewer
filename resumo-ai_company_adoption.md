# Resumo — `ai_company_adoption.csv` (para compartilhar com o grupo)

> Dataset candidato ao Trabalho 2 · Programação para Data Science
>
> **Fonte:** [Global AI Adoption & Workforce Impact Dataset (Kaggle)](https://www.kaggle.com/datasets/mohankrishnathalla/global-ai-adoption-and-workforce-impact-dataset/data) — Mohan Krishna Thalla · licença CC0: Public Domain.

## O que é

Pesquisa sobre **adoção de IA em empresas**: 10.000 empresas acompanhadas ao longo de **4 anos** (2023–2026), com resposta por trimestre (~15 respostas por empresa). Estrutura de painel longitudinal.

## Ficha rápida

| Característica | Valor |
|---|---|
| Linhas × colunas | 150.000 × 43 |
| Linhas duplicadas | 0 |
| Células vazias | **0%** (nenhuma) |
| Erros de leitura | nenhum |
| Tipos de dados | 15 contínuas · 14 discretas/int · 14 categóricas/texto |

## As 43 variáveis por categoria

### Categóricas nominais (com suas categorias)

| Variável | Nº de categorias | Categorias |
|---|---|---|
| `country` | 30 | Argentina, Australia, Brazil, Canada, Chile, China, Colombia, Egypt, France, Germany, India, Indonesia, Italy, Japan, Kenya, Malaysia, Netherlands, New Zealand, Nigeria, Philippines, Poland, Singapore, South Africa, South Korea, Spain, Sweden, Thailand, UK, USA, Vietnam |
| `region` | 6 | Africa, Asia, Europe, North America, Oceania, South America |
| `industry` | 9 | Agriculture, Consulting, Education, Finance, Healthcare, Logistics, Manufacturing, Retail, Technology |
| `ai_primary_tool` | 6 | ChatGPT, Claude, Custom Internal AI, Gemini, GitHub Copilot, Other |
| `ai_use_case` | 8 | Customer Support, Fraud Detection, HR Automation, Marketing Automation, Medical Diagnostics, Predictive Maintenance, Software Development, Supply Chain Optimization |
| `survey_source` | 4 | WEF Survey, McKinsey Report, Internal Corporate Survey, LinkedIn Poll |
| `data_collection_method` | 4 | API Scrape, Online Survey, Phone Interview, Research Compilation |

### Categóricas ordinais

| Variável | Categorias (em ordem) |
|---|---|
| `quarter` | Q1 → Q2 → Q3 → Q4 |
| `company_size` | Startup → SME → Enterprise |
| `company_age_group` | 0-5 years → 6-15 years → 16-30 years → 30+ years |
| `ai_adoption_stage` | none → pilot → partial → full |
| `data_privacy_level` | Low → Medium → High |

### Binária

- `ai_ethics_committee`: Yes / No

### Numéricas contínuas (15)

`ai_adoption_rate` (0–100), `annual_revenue_usd_millions`, `ai_training_hours`, `ai_budget_percentage`, `ai_maturity_score` (0–1), `ai_failure_rate`, `ai_investment_per_employee`, `remote_work_percentage`, `employee_satisfaction_score`, `task_automation_rate`, `time_saved_per_week`, `productivity_change_percent`, `revenue_growth_percent`, `cost_reduction_percent`, `customer_satisfaction`

### Numéricas discretas / contagens (14)

`num_employees`, `years_using_ai`, `num_ai_tools_used` (1–6), `ai_projects_active`, `jobs_displaced`, `jobs_created`, `reskilled_employees`, `regulatory_compliance_score` (0–100), `ai_risk_management_score` (0–100), `innovation_score` (0–100)

### Temporais

`survey_year` (2023–2026), `company_founding_year`, `company_age`

### Identificadores

`response_id` (linha), `company_id` (10.000 empresas)

## O que dá pra tirar dele

1. **Regressão (Linear Regression):** prever `ai_adoption_rate` ou `productivity_change_percent` / `revenue_growth_percent` a partir de ~30 preditores.
2. **Classificação (Naive Bayes):** `ai_adoption_stage` (4 classes) ou discretizar `ai_adoption_rate` em faixas.
3. **Feature engineering:**
   - `ai_budget_percentage` × `annual_revenue` → investimento absoluto em IA;
   - `num_ai_tools_used` ÷ `years_using_ai` → ritmo de adoção;
   - agregados por `industry`/`country` (taxa média de adoção do setor);
   - extrair componentes de `quarter`/`survey_year` (tendência temporal).
4. **Análises exploratórias interessantes:** adoção por indústria e região; relação entre treinamento (`ai_training_hours`) e produtividade; impacto no emprego (`jobs_displaced` × `jobs_created`); maturidade (`ai_maturity_score`) × falhas (`ai_failure_rate`).

## Por que ele encaixa no trabalho

- Cumpre **todos** os requisitos: ≥10k linhas (150k), ≥4 variáveis (43), **alvo numérico** (`ai_adoption_rate`) e **mistura de preditores** numéricos + categóricos.
- Qualidade perfeita (0% missing) → o esforço vai para análise e modelagem, não para limpeza.
- Tem alvo categórico natural (`ai_adoption_stage`) para o Naive Bayes.
- Tema atual (adoção de IA) — fácil de contextualizar no relatório.

## Atenção (ponto para discutir no relatório)

- Cada empresa aparece ~15 vezes (painel) → se criarmos features agregadas por empresa/indústria, é preciso **evitar leakage** (usar só informação do passado, não do próprio registro que está sendo previsto).
- Dados sintéticos/compilados — sem problema para o trabalho, mas vale citar na descrição do dataset.

## Análise exploratória inicial (EDA)

Resultados obtidos com pandas/numpy/sklearn sobre os 150.000 registros.

### 1. Os dois alvos são a mesma variável

`ai_adoption_stage` é exatamente o `ai_adoption_rate` discretizado em faixas:

| `ai_adoption_stage` | Faixa de `ai_adoption_rate` | Média |
|---|---|---|
| `none` | 0 – 9.99 | 5.14 |
| `pilot` | 10 – 34.99 | 25.42 |
| `partial` | 35 – 69.99 | 46.64 |
| `full` | 70 – 100 | 74.65 |

**Consequência:** ao prever `ai_adoption_stage`, **não usar `ai_adoption_rate` como preditor** (leakage direto — o preditor é a versão contínua do rótulo). A tarefa central é modelar a intensidade de adoção (contínua); o estágio é apenas um "binning" dela.

### 2. Multicolinearidade forte entre preditores

Os principais preditores estão fortemente correlacionados *entre si*, não só com o alvo:

| Par | Correlação |
|---|---|
| `ai_maturity_score` ↔ `ai_budget_percentage` | 0.82 |
| `ai_maturity_score` ↔ `ai_training_hours` | 0.82 |
| `ai_training_hours` ↔ `ai_failure_rate` | -0.74 |
| `task_automation_rate` ↔ `time_saved_per_week` | 0.79 |

O `ai_maturity_score` (corr 0.84 com o alvo) funciona como um índice composto de adoção. Na regressão isso deixa os coeficientes instáveis (VIF alto) e o modelo quase circular. **Opções:** removê-lo da regressão, aplicar regularização (Ridge/Lasso) ou reportar o modelo com e sem ele.

Correlação (Pearson) com `ai_adoption_rate` — top preditores:

| Preditivo | Corr |
|---|---|
| `ai_maturity_score` | 0.84 |
| `ai_budget_percentage` | 0.74 |
| `ai_training_hours` | 0.73 |
| `task_automation_rate` | 0.70 |
| `productivity_change_percent` | 0.67 |
| `ai_failure_rate` | -0.66 |

### 3. Desbalanceamento de classes (alvo do Naive Bayes)

| Classe | Proporção |
|---|---|
| `partial` | 52.5% |
| `pilot` | 42.9% |
| `none` | 3.5% |
| `full` | 1.1% |

Acurácia engana aqui (chutar sempre `partial` daria ~52%). O Naive Bayes puro tende a errar quase todo `full` e `none`.

### 4. Estrutura de painel e tendência temporal

- **10.000 empresas × 10–16 respostas** (média 15). Variância *dentro* da empresa (std ≈ 10.1) é comparável à *entre* empresas (≈ 10.7) → o tempo importa.
- **Tendência clara:** adoção média sobe de 33.5 (2023) → 39.2 (2026), e de Q1 (35.3) → Q4 (37.3).
- **Efeitos categóricos:** `Technology` (42.5) lidera entre indústrias; `Enterprise` (42.8) bem acima de `Startup` (34.9) e `SME` (34.8); `Oceania` (39.4) e `North America` (39.2) no topo regional.

## Métricas recomendadas

### Regressão (`ai_adoption_rate`, `productivity_change_percent`, `revenue_growth_percent`)

| Métrica | Por quê |
|---|---|
| **MAE** | interpretável (pontos percentuais); robusto a outliers |
| **RMSE** | penaliza erros grandes |
| **R²** | comparar sempre com o baseline de "prever a média" |

Evitar **MAPE** (o alvo chega a 0, o que explode a métrica).

### Classificação (`ai_adoption_stage`)

| Métrica | Por quê |
|---|---|
| **Macro-F1 / macro-recall** | peso igual às 4 classes, expõe o fraco desempenho em `full`/`none` |
| **Confusion matrix** (4×4) | mostra onde erra |
| **Precision/recall por classe** | foco em `full` e `none` |
| **Log-loss** | o Naive Bayes emite probabilidades — mede calibração |
| **Cohen's kappa** | acerto além do acaso (com 52% de maioria, acurácia pura mente) |

## Estratégia de validação (anti-leakage no painel)

1. **Split temporal:** treina em 2023–2025, testa em 2026 (forward chaining).
2. **`GroupKFold` por `company_id`** se quiser validação cruzada — a mesma empresa nunca fica em treino e teste ao mesmo tempo.
3. **Nunca** fazer `train_test_split` aleatório por linha (misturaria as ~15 respostas da mesma empresa).
4. Agregados por empresa/indústria devem ser **lagged** (só passado), nunca incluindo o registro que está sendo previsto.
