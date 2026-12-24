# companies-ai-adoption-viewer

## 👋 Boas-vindas

Bem-vindo(a) ao repositório **companies-ai-adoption-viewer** — projeto do **Trabalho 2 · Programação para Data Science**.

Este projeto explora a **adoção de Inteligência Artificial em empresas** a partir de um painel longitudinal sintético, com os objetivos centrais de:

- modelar a **adoção de IA** (regressão e classificação);
- medir o **retorno da adoção** sobre crescimento, produtividade, custos e satisfação;
- comparar **setores, portes e regiões** e entender os **fatores** que aceleram ou freiam a adoção.

Sinta-se à vontade para explorar os dados, reproduzir as análises e contribuir. Mãos à obra! 🚀

## 📚 Documentação (wiki)

A documentação de contexto completa — o dataset, o setup e a descrição de **cada item do menu** — está na **[wiki.md](wiki.md)**.

## 🚀 Setup

### Requisitos

- **Python 3.15.2** (ambiente de desenvolvimento do autor, macOS; o projeto requer Python 3.11+ — as checagens no container usam 3.11.2).
- Dependências (pinned em `requirements.txt`):

| Lib | Versão | Uso |
|---|---|---|
| pandas | 3.1.2 | manipulação e limpeza dos dados |
| numpy | 2.4.6 | base numérica |
| scikit-learn | 1.9.1 | Linear Regression, Naive Bayes e métricas |
| matplotlib | 3.11.2 | gráficos |
| seaborn | 0.13.2 | gráficos estatísticos |

### Instalação e execução

```bash
git clone https://github.com/andreguipeil/companies-ai-adoption-viewer.git
cd companies-ai-adoption-viewer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # menu interativo (9 opções)
```

### Regenerar os dados

```bash
python scripts/inject_dirty_data.py              # S0 com sujeira nova a cada rodada
python scripts/inject_dirty_data.py --seed fixed # S0 fixo — o citado no relatório
```

### Notas técnicas

- **pandas 3:** dtype textual é `str` (não `object`); o S0 tem colunas com tipos mistos — ler sempre com `pd.read_csv(..., low_memory=False)`.
- Toda a lógica fica em `app/`; `main.py` é só o frontend do menu e o notebook `notebooks/analise.ipynb` é o frontend narrativo (importa `app.*` — 1 lógica, 2 frontends).
- Valores como `"N/A"` e `"  "` são interpretados como `NaN` pelo pandas na leitura (comportamento padrão).

## 📊 Descrição do dataset

O arquivo **`company_ai_adoption.csv`** (em `original-dataset/`) contém **150.000 linhas × 43 colunas**, acompanhando **10.000 empresas** ao longo de **4 anos** (2023–2026), com uma resposta por trimestre (~15 respostas por empresa).

É uma **estrutura de painel longitudinal**: cada empresa (`company_id`) aparece repetidamente, o que permite analisar trajetórias e tendências ao longo do tempo.

> 📁 **Organização dos dados:** os arquivos originais do Kaggle ficam na pasta
> **`original-dataset/`**. O dataset de trabalho é o **`company_ai_adoption_s0_raw.csv`**
> (na raiz), que será carregado e **limpo** pelo programa — veja a seção abaixo.

| Característica | Valor |
|---|---|
| Linhas × colunas | 150.000 × 43 |
| Empresas únicas | 10.000 |
| Período | 2023–2026 (trimestral) |
| Linhas duplicadas | 0 |
| Células vazias | **0%** |
| Tipos de dados | 15 contínuas · 14 discretas/int · 14 categóricas/texto |

> **Fonte:** [Global AI Adoption & Workforce Impact Dataset — Kaggle](https://www.kaggle.com/datasets/mohankrishnathalla/global-ai-adoption-and-workforce-impact-dataset/data) (Mohan Krishna Thalla · licença **CC0: Public Domain**).
>
> **Nota:** os dados são **sintéticos/compilados** (gerados a partir de fontes como WEF Survey, McKinsey Report etc.).

## 🧹 Dataset "raw" (com sujeira controlada)

Para atender o requisito de **pré-processamento** do enunciado (missing value handling, encoding, limpeza), o dado limpo é usado como base para gerar uma versão **"raw"** com problemas de qualidade controlados:

| Arquivo | Origem | Conteúdo |
|---|---|---|
| `original-dataset/company_ai_adoption.csv` | Kaggle (original) | **Intacto** — 150.000 linhas, 0% missing, 0 duplicatas |
| `company_ai_adoption_s0_raw.csv` (raiz) | gerado por `scripts/inject_dirty_data.py` | Original + **7.500–10.000 linhas sujas** (total e perfil sorteados a cada execução) |
| `data/company_ai_adoption_s1_clean.csv` | app, opção 3.1 | S0 limpo — 0 missing, 0 duplicatas |
| `data/company_ai_adoption_s2_encoded.csv` | app, opção 3.2 | 100% numérico (one-hot / ordinal / binário) |
| `data/company_ai_adoption_s3_features.csv` | app, opção 4 | + features engenheiradas e seleção por correlação |

> **Convenção S0–S3:** cada etapa do pipeline salva um *snapshot* com nome canônico.
> O S0 **nunca é sobrescrito**; S1–S3 são regenerados em sequência pelo app (nunca editados à mão).

A injeção **não altera nenhuma linha existente** — adiciona *novas* linhas com problema, simulando "novos registros chegando com má qualidade":

| Tipo de sujeira | Exemplo |
|---|---|
| Duplicatas | cópias exatas (mesmo `response_id`) |
| Missing **MCAR** (aleatório) | `NaN` em `ai_training_hours`, `ai_budget_percentage`, `ai_investment_per_employee`, … |
| Missing **MAR** (condicional) | empresas `ai_adoption_stage == none` sem `years_using_ai` / horas / orçamento |
| Outliers | `ai_adoption_rate = 150`, `revenue_growth_percent = -999`, `num_employees = 0` |
| Erro de tipo | `num_employees = "1,234"`, `years_using_ai = "five"` |
| Typos | `"brazil"`, `"USA "`, `"Tech"`, `"startup"`, `"Manufactur."` |

### 🎲 Gerando o S0: modo dinâmico × modo fixo (seed)

A cada execução o injetor sorteia um **perfil de sujeira** diferente. O que varia por rodada:

| O que varia | Como |
|---|---|
| Total de linhas sujas | 7.500–10.000 (requisito do enunciado) |
| Composição entre os 6 tipos | pesos sorteados (Dirichlet) — uma rodada pode ser dominada por typos, outra por outliers |
| Fração de células atacadas | probabilidade sorteada por coluna (ex.: 15–60% das linhas no MCAR) |
| Variantes usadas | pools de typos, erros de tipo e outliers sorteados célula a célula |

Toda rodada inclui os 6 tipos (piso de 200 linhas por tipo), então a limpeza sempre exercita todas as etapas.

```bash
python scripts/inject_dirty_data.py              # modo dinâmico: S0 diferente a cada execução
python scripts/inject_dirty_data.py --seed fixed # modo fixo: SEMPRE o mesmo S0 (reprodutível)
```

- **Sem `--seed`** → útil no desenvolvimento, para ver sujeiras e números de limpeza diferentes a cada rodada.
- **`--seed fixed`** → gera sempre o **mesmo S0** — é o dataset citado no relatório (qualquer pessoa regenera e obtém os mesmos números de limpeza). A string é convertida numa semente numérica via **SHA-256** (o numpy só aceita inteiro, e `hash()` do Python mudaria a cada processo). Qualquer texto serve: `fixed` é a convenção deste projeto.

Relatório impresso pelo injetor (modo fixo):

```
Modo:              seed=fixed
Perfil da rodada:  pesos sorteados [2.67, 1.8, 0.74, 0.96, 2.33, 1.12]
Total de sujeira:  9,128 linhas (aleatório entre 7,500 e 10,000)
  duplicatas:       696
  missing MCAR:     1,552
  missing MAR:      200
  outliers:         200
  erro de tipo:     4,174
  typos:            2,306
```

> ⚠️ **Leitura:** o `raw` tem colunas com **tipos mistos** (`num_employees`,
> `years_using_ai`) — ler com `pd.read_csv(..., low_memory=False)` e normalizar
> os tipos no pré-processamento. Valores como `"N/A"` e `"  "` são interpretados
> como `NaN` pelo pandas (comportamento padrão).

## 🗂️ Arquivos complementares (opcionais)

Além do arquivo principal, o dataset original inclui dois arquivos de apoio, disponíveis em `original-dataset/` para análises futuras (merge por `country`/`industry`):

| Arquivo | Formato | Conteúdo |
|---|---|---|
| `original-dataset/country_ai_index.csv` | 30 × 8 | Indicadores macro por país: `gdp_per_capita`, `internet_penetration`, `digital_maturity_index`, `country_ai_policy`, `ai_patent_filings_2024`, `ai_researchers_per_million`. |
| `original-dataset/ai_industry_summary.csv` | 9 × 8 | Agregados por indústria: `avg_ai_adoption_rate`, `avg_productivity_change_percent`, `avg_ai_maturity_score`, `avg_ai_failure_rate`, `avg_jobs_displaced`, `avg_jobs_created`, `avg_customer_satisfaction`. |

> Mantidos em **background** — não fazem parte do fluxo principal, mas permitem enriquecer o modelo com contexto macro (por país) ou comparar setores sem recalcular os agregados.

## 🧪 Seção técnica — dicionário das variáveis

Abaixo, a descrição de cada uma das 43 variáveis, agrupadas por tema.

### Identificadores

| Variável | Tipo | Descrição |
|---|---|---|
| `response_id` | int (1–160.000) | Identificador único de cada registro (linha da pesquisa). |
| `company_id` | str (`COMP-00001`–`COMP-10000`) | Identificador único da empresa (10.000 empresas). |

### Variáveis temporais

| Variável | Tipo | Descrição |
|---|---|---|
| `survey_year` | int (2023–2026) | Ano em que a resposta foi coletada. |
| `quarter` | str (Q1–Q4) | Trimestre da coleta (ordinal). |
| `company_founding_year` | int (1990–2022) | Ano de fundação da empresa. |
| `company_age` | int (1–36) | Idade da empresa em anos. |
| `company_age_group` | str (ordinal) | Faixa etária: `0-5 years` → `6-15 years` → `16-30 years` → `30+ years`. |

### Perfil e mercado

| Variável | Tipo | Descrição |
|---|---|---|
| `country` | str (30 países) | País da empresa (ex.: Brazil, USA, Germany). |
| `region` | str (6 regiões) | Região geográfica: Africa, Asia, Europe, North America, Oceania, South America. |
| `industry` | str (9 setores) | Setor de atuação: Agriculture, Consulting, Education, Finance, Healthcare, Logistics, Manufacturing, Retail, Technology. |
| `company_size` | str (ordinal) | Porte da empresa: `Startup` → `SME` → `Enterprise`. |
| `num_employees` | int (10–19.970) | Número de funcionários. |
| `annual_revenue_usd_millions` | float (1,01–9.996,73) | Receita anual em milhões de dólares. |

### Adoção de IA (núcleo do estudo)

| Variável | Tipo | Descrição |
|---|---|---|
| `ai_adoption_rate` | float (0–100) | **Taxa de adoção de IA** da empresa — **alvo principal** da regressão. |
| `ai_adoption_stage` | str (ordinal) | Estágio de adoção: `none` → `pilot` → `partial` → `full` — **alvo da classificação**. É o `ai_adoption_rate` discretizado em faixas. |
| `years_using_ai` | int (0–10) | Há quantos anos a empresa usa IA. |
| `ai_primary_tool` | str (6) | Ferramenta principal de IA: ChatGPT, Claude, Custom Internal AI, Gemini, GitHub Copilot, Other. |
| `num_ai_tools_used` | int (1–6) | Quantidade de ferramentas de IA em uso. |
| `ai_use_case` | str (8) | Principal caso de uso: Customer Support, Fraud Detection, HR Automation, Marketing Automation, Medical Diagnostics, Predictive Maintenance, Software Development, Supply Chain Optimization. |
| `ai_projects_active` | int (0–20) | Número de projetos de IA ativos. |

### Investimento e capacitação

| Variável | Tipo | Descrição |
|---|---|---|
| `ai_training_hours` | float (0–80) | Horas de treinamento em IA por funcionário. Período de referência **não documentado na fonte** — provavelmente anual, mas pode ser trimestral. |
| `ai_budget_percentage` | float (0–25) | Percentual da receita investido em IA. Período de referência **não documentado na fonte** — provavelmente anual, mas pode ser trimestral. |
| `ai_investment_per_employee` | float (0–1,9M) | Investimento em IA por funcionário (em USD). Período de referência **não documentado na fonte** — provavelmente anual, mas pode ser trimestral. |
| `ai_maturity_score` | float (0–1) | Índice de maturidade de IA (score composto). |

### Risco e governança

| Variável | Tipo | Descrição |
|---|---|---|
| `ai_failure_rate` | float (0–40) | Taxa de falha dos projetos de IA (%). |
| `regulatory_compliance_score` | int (40–100) | Nível de conformidade regulatória. |
| `data_privacy_level` | str (ordinal) | Nível de privacidade de dados: `Low` → `Medium` → `High`. |
| `ai_ethics_committee` | str (Yes/No) | Possui comitê de ética de IA. |
| `ai_risk_management_score` | int (40–98) | Nível de gestão de riscos de IA. |

### Trabalho e satisfação

| Variável | Tipo | Descrição |
|---|---|---|
| `remote_work_percentage` | float (0–100) | Percentual de trabalho remoto. |
| `employee_satisfaction_score` | float (2,1–9,2) | Satisfação dos funcionários (escala 0–10). |
| `task_automation_rate` | float (0–59,63) | Percentual de tarefas automatizadas. |
| `time_saved_per_week` | float (0–19,15) | Horas economizadas por semana com automação. |
| `jobs_displaced` | int (0–2.417) | Empregos eliminados pela IA. |
| `jobs_created` | int (0–1.980) | Empregos criados pela IA. |
| `reskilled_employees` | int (0–3.881) | Funcionários requalificados para novas funções. |

### Resultados de negócio (alvos secundários)

| Variável | Tipo | Descrição |
|---|---|---|
| `productivity_change_percent` | float (0–34,36) | Variação percentual de produtividade. |
| `revenue_growth_percent` | float (-5–30) | Crescimento percentual da receita. |
| `cost_reduction_percent` | float (0–20,79) | Redução percentual de custos. |
| `customer_satisfaction` | float (1–9,76) | Satisfação do cliente (escala 0–10). |
| `innovation_score` | int (40–97) | Índice de inovação da empresa. |

### Metodologia da pesquisa

| Variável | Tipo | Descrição |
|---|---|---|
| `survey_source` | str (4) | Fonte da pesquisa: WEF Survey, McKinsey Report, Internal Corporate Survey, LinkedIn Poll. |
| `data_collection_method` | str (4) | Método de coleta: API Scrape, Online Survey, Phone Interview, Research Compilation. |

---

### 📌 Observações técnicas importantes

- **`ai_adoption_stage` é derivado de `ai_adoption_rate`** — ao modelar o estágio, **não use a taxa contínua como preditor** (leakage direto).
- **Multicolinearidade forte** entre `ai_maturity_score`, `ai_budget_percentage`, `ai_training_hours` e `task_automation_rate` — considerar regularização ou seleção de features.
- **Painel longitudinal:** validação deve usar split temporal ou `GroupKFold` por `company_id` (nunca split aleatório por linha).
- **Unidade temporal ambígua:** `ai_training_hours`, `ai_budget_percentage` e `ai_investment_per_employee` não têm o período documentado na fonte — assumir **anual** (alinhado à receita anual) e declarar a premissa no relatório.
- Para o **resumo executivo completo** e as análises de EDA, veja [`resumo-ai_company_adoption.md`](resumo-ai_company_adoption.md).
