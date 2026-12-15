# Resumo — `ai_company_adoption.csv` (para compartilhar com o grupo)

> Dataset candidato ao Trabalho 2 · Programação para Data Science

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
