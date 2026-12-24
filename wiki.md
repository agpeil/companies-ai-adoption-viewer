# Wiki — companies-ai-adoption-viewer

> Documentação de contexto do projeto: o dataset, o setup e o que cada item do menu faz.
> Fonte da verdade de decisões: `plano-de-trabalho.md` · Referência rápida: `README.md`.

## 1. O dataset (resumo)

Estudo do fenômeno de adoção de IA: painel longitudinal **sintético** com
**150.000 linhas × 43 colunas**, acompanhando **10.000 empresas** por **4 anos**
(2023–2026), uma resposta por trimestre (~15 por empresa).

| Característica | Valor |
|---|---|
| Tipos de dados | 15 contínuas · 14 discretas/int · 14 categóricas/texto + temporais e identificadores |
| Origem | Kaggle (licença CC0) — dados **sintéticos/compilados**, citar no relatório |
| Qualidade original | 0 linhas duplicadas, 0% células vazias, sem erros de leitura |

### Os alvos (o que os modelos respondem)

| Modelo | Alvo | Preditores | Pergunta do estudo |
|---|---|---|---|
| **Linear Regression** (obrigatório) | `ai_adoption_rate` (0–100) | 22 numéricas + `investimento_absoluto` | que perfil de empresa adota mais IA? |
| **Naive Bayes** (obrigatório) | `ai_adoption_stage` (none/pilot/partial/full) | numéricas + categóricas codificadas | em que estágio uma empresa está? |
| Linear Regression (complementar) | `productivity_change_percent` / `revenue_growth_percent` | adoção + investimento + drivers | "vale a pena?" — quanto retorna? |

> ⚠️ Estágios desbalanceados: partial 52,5% · pilot 42,9% · none 3,5% · full 1,1% — o NB deve ser avaliado com macro-F1.

### Arquivos por estágio (S0–S3)

Cada etapa do pipeline salva um *snapshot* com nome canônico (S0 nunca é sobrescrito;
S1–S3 são regenerados pelo app). O original Kaggle fica intocado em `original-dataset/`:

| Estágio | Arquivo | Conteúdo |
|---|---|---|
| S0 | `company_ai_adoption_s0_raw.csv` (raiz) | original + 7.500–10.000 linhas sujas (perfil sorteado por rodada; `--seed fixed` fixa) |
| S1 | `data/company_ai_adoption_s1_clean.csv` | saída da limpeza (3.1) |
| S2 | `data/company_ai_adoption_s2_encoded.csv` | saída do encoding (3.2) |
| S3 | `data/company_ai_adoption_s3_features.csv` | saída do feature engineering (4) |

## 2. Setup mínimo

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

## 3. O menu — o que cada item faz

### Índice

| # | Item | Subitens | Status |
|---|---|---|---|
| 1 | Load Dataset | — | ✅ implementado |
| 2 | Data Exploration | 2.1 estatísticas · 2.2 gráficos | 2.1 ✅ · 2.2 ✅ (21/21) |
| 3 | Data Preprocessing | 3.1 limpeza · 3.2 encoding | 3.1 ✅ · 3.2 ✅ |
| 4 | Feature Engineering & Selection | — | ✅ (ranking + S3) |
| 5 | Train Model | LR + NB | ✅ |
| 6 | Evaluate Model | métricas | ✅ |
| 7 | Make Predictions | simulação de perfil | ✅ |
| 8 | Visualize Results | gráficos finais | ✅ |
| 9 | Exit | — | ✅ |

### 1. Load Dataset

**O que é:** a porta de entrada — carrega o raw sujo (S0) para a memória e imprime a **ficha de qualidade**, para o usuário ver de cara o tamanho do estrago antes de qualquer limpeza.

**O que faz hoje:** lê `company_ai_adoption_s0_raw.csv` com `low_memory=False` (colunas com tipos mistos) e mostra: linhas × colunas, duplicatas, % de células vazias, tipos presentes, colunas numéricas com texto injetado e a contagem de valores distintos por coluna categórica (contagens anormais = sinal de typos).

**Entrada:** arquivo S0 em disco. **Saída:** DataFrame em memória (estado `raw` do app).

### 2. Data Exploration

**O que é:** a primeira olhada nos dados antes de transformar qualquer coisa — serve para entender o dataset e orientar as análises seguintes.

- **2.1 Basic statistics** ✅ — `describe` das 28 variáveis numéricas + relatório de missing (top 10 por coluna).
- **2.2 Visualizations** ✅ — submenu com **índice de 21 gráficos** (plano, seção 5): os **16 descritivos** (atos A–C: ficha, histograma da adoção, estágios, **pizza das ferramentas de IA**, boxplot por indústria, região, porte, tendência 2023–2026, heatmap de correlação, resultados por estágio, treinamento × produtividade, impacto no emprego e os **4 da feature `investimento_absoluto`**: distribuição em log, por setor, por estágio e investimento × adoção) e os **5 de resultado** (17–21: predito×observado, coeficientes, confusão, desempenho por classe, síntese — exigem a avaliação da opção 6). Os gráficos usam o dado limpo (3.1); sem limpeza, o menu avisa e usa o raw. A **demo guiada** (opção 0 do 2.2) ✅ — percorre os 21 gráficos em **5 atos** (Abertura → Panorama → Vale a pena? → Modelagem → Conclusão), com 1–2 frases de narrativa por gráfico (números reais do S0 fixo) e Enter avança; se a avaliação (opção 6) não foi feita, os atos D–E são pulados com aviso.

### 3. Data Preprocessing

**O que é:** transformar o S0 sujo em dado utilizável, em duas etapas encadeadas — a limpeza prepara o encoding.

- **3.1 Missing value handling** ✅ — pipeline de limpeza em 5 passos, na ordem: **tipos** (texto injetado em numéricas) → **duplicatas** → **outliers** (fora do domínio documentado viram missing) → **typos** (lookup + validação contra os valores canônicos) → **imputação** (MAR por estágio primeiro, depois MCAR com mediana/moda). Imprime relatório antes×depois e salva `s1_clean.csv`. No S0 fixo: 159.128 → 158.432 linhas; 3.458 células vazias → 0.
- **3.2 Encoding** ✅ — transforma as 13 categóricas em números, por tipo de categoria: **ordinal** para as com ordem (`ai_adoption_stage`: none→0 < pilot→1 < partial→2 < full→3; `company_size`, `company_age_group`, `data_privacy_level`, `quarter`), **binário** para sim/não (`ai_ethics_committee`) e **one-hot** com `drop_first` para as sem ordem (`country`, `region`, `industry`, `ai_primary_tool`, `ai_use_case`, `survey_source`, `data_collection_method`). Resultado: 43 → **96 colunas** 100% numéricas (só `company_id` fica como identificador) e salva `s2_encoded.csv`. Importa porque Linear Regression e Naive Bayes só aceitam números — e encoding errado piora a métrica. (`drop_first` evita colinearidade perfeita com o intercepto da regressão.)

### 4. Feature Engineering & Selection

**O que é:** criar colunas novas por fórmula e selecionar as que realmente ajudam o modelo.

**Lista congelada:** das 6 candidatas testadas (`scripts/prototype_features.py`, split temporal 2023–2025/2026), só **`investimento_absoluto` = `ai_budget_percentage` × `annual_revenue_usd_millions`** subiu o R² de teste (+0,0008: 0,8241 → 0,8248). As outras 5 (`intensidade_capacitacao`, `investimento_por_projeto`, `ferramentas_por_ano`, `saldo_empregos`, `adocao_media_setor_lag`) foram descartadas por redundância — entram no relatório como "testadas e descartadas".

**Implementado:** `feature_pipeline` em `app/features.py` — aplica a feature congelada, monta o **ranking de correlação** (top 25 por \|r\|, com `*` marcando a lista do modelo), mostra a posição de `investimento_absoluto` (19ª, r = +0,283) e salva `s3_features.csv` (96 → **97 colunas**). O relatório destaca a armadilha de leakage: `ai_adoption_stage` e os outcomes (`productivity_change_percent`, `revenue_growth_percent`) lideram o ranking, mas são consequências da adoção — por isso a lista congelada os exclui.

### 5. Train Model

**O que é:** treinar os dois modelos obrigatórios do enunciado.

**Implementado:** `app/models.py` — `split_temporal` (treino 2023–2025, teste 2026), `train_regression` e `train_naive_bayes`, ambos com os **mesmos 23 preditores**. O relatório imprime: tamanhos do split, top-5 coeficientes (ex.: `num_ai_tools_used` +1,97, `ai_budget_percentage` +0,99 — as ferramentas e o orçamento são os maiores pesos) e os priors das classes do NB. As **conclusões de design estão escritas como comentários** no módulo (exigência da professora): estágio é faixa derivada da taxa → o classificador perfeito seria regressão + cortes; NB espera-se bom nas classes gordas e com erros vizinhos (pilot↔partial).

- **Linear Regression** prevê `ai_adoption_rate` com as 22 numéricas + `investimento_absoluto`. Referência: **R² ≈ 0,825 · MAE 4,80 · RMSE 6,03** no split temporal (o baseline "chutar a média" erra ±14,5 p.p.).
- **Naive Bayes** classifica `ai_adoption_stage` em 4 classes usando as numéricas + categóricas codificadas.

**Regras de ouro (anti-leakage):** split **temporal** (treino 2023–2025, teste 2026) — nunca aleatório, porque o painel tem ~15 linhas por empresa; e `ai_adoption_stage` **nunca** entra como preditor de `ai_adoption_rate` (inflaria o R² de 0,745 para 0,847 artificialmente).

### 6. Evaluate Model

**O que é:** medir, no ano de teste (2026), se os modelos prestam.

**Implementado:** `app/evaluation.py` — métricas no ano de teste 2026. **LR: R² 0,8248 · MAE 4,79 · RMSE 6,02** (baseline ingênuo MAE 11,9 → erro reduzido 60%; 90% dos erros ≤ 9,9 p.p.). **NB: acurácia 0,608 · macro-F1 0,466** — a confusão se concentra **só entre vizinhos** (pilot↔partial: 8.254+1.594 células; **zero** confusão none↔full), confirmando que o estágio é faixa da taxa contínua. Inclui o **experimento de alvos** (mesma GaussianNB): 5 faixas iguais *piora* (macro-F1 0,422), quantis 0,582, **binário "avançado × básico" 0,749** — conclusão: o problema do NB é o alvo derivado + desbalanceado, não o algoritmo.

- Regressão: **R², MAE e RMSE**, comparados com o baseline ingênuo.
- Classificação: **matriz de confusão, acurácia e macro-F1** — a macro-F1 é obrigatória aqui por causa do desbalanceamento dos estágios.

### 7. Make Predictions

**Implementado:** `app/predictions.py` — o usuário informa 6 campos-chave (orçamento, treinamento, ferramentas, anos de IA, receita, funcionários; o restante entra com a **mediana do treino**) e o app **encadeia os 3 modelos**: LR → taxa prevista; NB → estágio com probabilidades por classe; regressão complementar → produtividade esperada. Exemplo real: perfil conservador (orçamento 2%, 1 ferramenta) → taxa 19,6, estágio `none` (89% de confiança), +2,1% de produtividade; perfil agressivo (20%, 6 ferramentas) → 62,5, `partial` (97,3%), +19,7% — a peça narrativa do *"vale a pena? para quem?"*.

**O que é:** usar os modelos fora do dataset — o usuário descreve uma empresa (setor, porte, orçamento de IA, horas de treinamento…) e o app devolve **três respostas**: taxa de adoção prevista (LR), estágio previsto (NB) e produtividade esperada (modelo complementar).

### 8. Visualize Results

**Implementado:** submenu próprio com os 5 gráficos — **17** predito×observado (linha 45° = perfeição, R² no título), **18** coeficientes ordenados (o que mais pesa), **19** confusão 4×4 em heatmap, **20** precision/recall/F1 por classe, **21** síntese em cartões (fecha a história com os números do estudo). Eles consomem as métricas da opção 6 via `build_result_figure` (exceção: o 18 lê os coeficientes do modelo treinado). Também acessíveis pelo 2.2 (exigem avaliação antes).

**O que é:** os gráficos finais da análise — **predito × observado** (onde o modelo acerta e erra), **coeficientes do modelo** (o que mais pesa na adoção) e a **síntese do estudo** (um painel que fecha a história). As figuras são salvas em `output/` para uso no relatório.

### 9. Exit

Encerra o programa com uma despedida. ✅
