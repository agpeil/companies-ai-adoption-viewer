# Plano de Trabalho — v3: Estudo do Fenômeno de Adoção de IA

> Projeto: **companies-ai-adoption-viewer** · Trabalho 2 · Programação para Data Science
>
> Atualizado em 19/12/2026 — v3 após ajuste da narrativa.
> Mudanças da v2: personagem virou **pesquisador** (não investidor); seções técnicas
> complexas removidas; pergunta central simplificada.

---

## 1. A história

**Personagem:** um analista/pesquisador de estratégia que está **estudando e investigando** o fenômeno de adoção de IA nas empresas. O objetivo é **entender o cenário atual**, o mercado e a adoção de IA.

**Pergunta central do trabalho:**

> **"Adotar IA vale a pena? Para quem (setor, porte, região)?"**

> 💡 *Ideia em maturação (pode voltar depois): "qual o nível ideal de adoção — no geral e por setor — e quem está mais longe dele?" A análise de ΔLucro por critérios que geraria esse número ficou fora desta versão por enquanto.*

**Resposta que o estudo entrega (esboço preliminar):**

> *"Vale a pena, com diferenças importantes: empresas maduras em adoção crescem ~10,5%/ano contra ~0,5% de quem não adota; o retorno varia por setor, porte e região; os fatores que mais explicam a adoção são investimento, treinamento e maturidade."*

> ⚠️ **Status deste esboço:** esses números vêm de **checagens exploratórias rápidas** feitas durante o design (scripts descartáveis). **O desenvolvimento do app ainda NÃO foi feito** — o programa vai reproduzir e confirmar essas conclusões formalmente, pelo pipeline do menu. O esboço acima é a *expectativa* do resultado; o resultado oficial é o que o app produzir.

---

## 2. O que o estudo analisa (sem fórmulas complexas)

Quatro blocos descritivos simples, todos por `groupby` + gráfico:

1. **Panorama da adoção** — distribuição da taxa, estágios, por indústria, região, porte e ao longo do tempo (2023–2026).
2. **Vale a pena?** — comparar resultados de negócio (crescimento de receita, produtividade, redução de custo, satisfação) **por estágio de adoção** e por setor.
3. **O que explica a adoção** — correlações e coeficientes: quais variáveis mais andam junto com a taxa (investimento, treinamento, maturidade…).
4. **Impacto no trabalho** — empregos deslocados × criados × requalificados.

---

## 3. Os modelos

| Modelo | Alvo (y) | Preditores (x) | Papel no estudo |
|---|---|---|---|
| **Linear Regression** (obrigatório) | `ai_adoption_rate` | **22 numéricas + `investimento_absoluto`** | prever a taxa de uma empresa pelo perfil dela; comparar previsto × real (quem está acima/abaixo do esperado) |
| **Naive Bayes** (obrigatório) | `ai_adoption_stage` | numéricas + categóricas codificadas | classificar empresas em none/pilot/partial/full |
| Linear Regression (complementar) | `productivity_change_percent` ou `revenue_growth_percent` | adoção + investimento + drivers | responder "quanto retorna?" — sustenta o "vale a pena?" |

**Decisão de features (já medida em checagem rápida):**

- Modelo com **22 numéricas**: R² = 0,825 · MAE 4,81 · RMSE 6,02 · treino 34 ms.
- Modelo completo (105): R² = 0,833 · MAE 4,70 · RMSE 5,88 · treino 582 ms (17× mais lento).
- **Conclusão:** as 22 numéricas entregam ~99% do desempenho — modelo principal enxuto; as 105 ficam como comparação na seção de Feature Selection.
- **Baseline burro:** chutar a média da adoção (36,4) erra ±14,5 p.p.; o modelo reduz o erro típico para ~±6 p.p.

**Features engenheiradas — testadas e congeladas** (medido em `scripts/prototype_features.py`,
split temporal 2023–2025/2026; baseline 22 numéricas: R² = 0,8241 · MAE 4,80 · RMSE 6,03):

| Feature (fórmula) | ΔR² (22+f) | Decisão |
|---|---|---|
| `investimento_absoluto` = `ai_budget_percentage` × `annual_revenue_usd_millions` | **+0,0008** | ✅ **CONGELADA** — única que sobe o R² de teste (0,8248) |
| `intensidade_capacitacao` = `ai_training_hours` × `ai_budget_percentage` | +0,0002 | ✗ descartada (redundante, corr 0,90 com preditor existente) |
| `investimento_por_projeto` = investimento absoluto ÷ `ai_projects_active` | +0,0000 | ✗ descartada |
| `ferramentas_por_ano` = `num_ai_tools_used` ÷ `years_using_ai` | −0,0000 | ✗ descartada |
| `saldo_empregos` = `jobs_created` − `jobs_displaced` | −0,0000 | ✗ descartada |
| `adocao_media_setor_lag` = média do setor no ano anterior | −0,0004 | ✗ descartada |

**Lista final congelada: 22 numéricas + `investimento_absoluto` (23 preditores).**
Narrativa para o relatório: as 22 já capturam ~99% do sinal — as 6 candidatas foram
testadas e descartadas por redundância (seção de Feature Selection).

**Números de referência (checagens rápidas, a confirmar no app):**

- Regressão simples adoção → produtividade: R² = 0,46 · b = 0,262 (inclinação quase igual em todos os setores: 0,255–0,269).
- Sequência didática: adoção (R² 0,46) → + treinamento (0,50) → + maturidade (0,55) → 4 variáveis (0,58) ≈ modelo completo de produtividade.
- Adoção → satisfação: R² = 0,11 (fraca); o que mais explica satisfação é **treinamento** (+0,34) e **baixa taxa de falha** (−0,34), não a adoção em si.
- **Leakage direto:** usar `ai_adoption_stage` para prever `ai_adoption_rate` infla o R² artificialmente (0,745 → 0,847 no teste simples) — nunca usar.
- Estágios (desbalanceamento para o NB): partial 52,5% · pilot 42,9% · none 3,5% · full 1,1%.

---

## 4. O menu (9 opções obrigatórias do enunciado) + entrada/saída

```
================  ADOÇÃO DE IA NAS EMPRESAS  ================
 1. Load Dataset                     (raw sujo + ficha)
 2. Data Exploration
      2.1 Basic statistics           (describe, missing, contagens)
      2.2 Visualizations             (submenu: demo guiada + índice)
 3. Data Preprocessing
      3.1 Missing value handling     (duplicatas, MCAR/MAR, outliers, typos)
      3.2 Encoding                   (one-hot / ordinal / binário)
 4. Feature Engineering & Selection  (fórmulas + correlação)
 5. Train Model                      (Linear Regression / Naive Bayes)
 6. Evaluate Model                   (R², MAE, RMSE / confusão, F1)
 7. Make Predictions                 (simular perfil de empresa)
 8. Visualize Results                (predito×observado, coeficientes, síntese)
 9. Exit
============================================================
```

| Opção | Entrada | Saída |
|---|---|---|
| 1. Load | `company_ai_adoption_s0_raw.csv` (sujo) | DataFrame + ficha (linhas, colunas, tipos, % missing) |
| 2.1 Statistics | DataFrame | describe, contagens, relatório de missing |
| 2.2 Visualizations | colunas escolhidas | figura + 1 frase de insight |
| 3.1 Missing | DataFrame com sujeira | DataFrame limpo + relatório antes×depois + salva `s1_clean.csv` |
| 3.2 Encoding | colunas categóricas | matriz numérica (one-hot/ordinal/binária) + salva `s2_encoded.csv` |
| 4. Features | colunas originais | colunas novas (fórmulas) + ranking por correlação + salva `s3_features.csv` |
| 5. Train | X + y + split temporal | modelos treinados + coeficientes |
| 6. Evaluate | modelos + teste 2026 | R²/MAE/RMSE · acurácia/confusão/F1 |
| 7. Predict | perfil de empresa (simulação) | taxa prevista, estágio previsto, produtividade esperada |
| 8. Visualize | previsões + reais + coeficientes | gráficos finais + síntese do estudo |

> **Arquivos por estágio (S0–S3)** — cada etapa salva um snapshot com nome canônico:
>
> | Estágio | Arquivo | Etapa |
> |---|---|---|
> | S0 | `company_ai_adoption_s0_raw.csv` (raiz, git) | raw sujo — **nunca é sobrescrito** |
> | S1 | `data/company_ai_adoption_s1_clean.csv` | saída da 3.1 (limpeza) |
> | S2 | `data/company_ai_adoption_s2_encoded.csv` | saída da 3.2 (encoding) |
> | S3 | `data/company_ai_adoption_s3_features.csv` | saída da 4 (features + seleção) |
>
> O original Kaggle fica em `original-dataset/` (é a *fonte*, não um estágio). S1–S3 são
> regeneráveis: sempre produzidos em sequência pelo app, nunca editados à mão.

---

## 5. Índice de gráficos (demo guiada em 2.2)

**Arco narrativo: mostro → pergunto → investigo → modelo → concluo.**

| Ato | # | Gráfico | Tipo | Pergunta do estudo |
|---|---|---|---|---|
| **A. Abertura** | 1 | Ficha do dataset | cartão | "O que tenho em mãos?" |
| **B. Panorama** | 2 | Distribuição da adoção | hist + KDE | "Como está o mercado?" (média ~36) |
| | 3 | Estágios de adoção | barplot | "Quem já chegou?" (partial domina) |
| | 4 | Ferramentas de IA usadas | pizza | "Qual ferramenta domina?" (ai_primary_tool) |
| | 5 | Adoção por indústria | boxplot | "Quais setores lideram?" (Technology 42,5) |
| | 6 | Adoção por região | barplot | "Onde no mundo?" (Oceania/NA no topo) |
| | 7 | Adoção por porte | barplot | "Que tipo de empresa?" (Enterprise 42,8) |
| | 8 | Tendência 2023–2026 | linha | "Está crescendo?" (33,5 → 39,2) |
| **C. Vale a pena?** | 9 | Correlação preditores × resultados | heatmap | "O que anda junto com o quê?" |
| | 10 | Resultados por estágio | barplot múltiplo | "Adotar mais rende?" (cresc. 0,5% → 10,5%) |
| | 11 | Treinamento × produtividade | scatter | "Capacitar paga?" |
| | 12 | Impacto no emprego | barplot pareado | "Desloca ou cria vagas?" |
| | 13 | Investimento em IA: distribuição | hist (log) | "Quanto as empresas investem?" |
| | 14 | Investimento por setor | boxplot (log) | "Quem investe mais?" |
| | 15 | Investimento por estágio | barplot | "Quanto investe cada estágio?" |
| | 16 | Investimento × adoção | scatter + tendência | "Investir mais anda com adotar mais?" |
| **D. Modelagem** | 17 | Regressão: predito × observado | scatter 45° | "Dá para prever a adoção?" (R² 0,83) |
| | 18 | O que mais pesa (coeficientes) | barplot h | "Que fatores mais explicam?" |
| | 19 | Confusão do Naive Bayes | heatmap 4×4 | "Onde a classificação erra?" |
| | 20 | Desempenho por classe | barplot | "Erra em que classes?" (full/none) |
| **E. Conclusão** | 21 | Síntese do estudo | resumo visual | "Vale a pena? Para quem?" |

> Atos A–C (1–16) são **descritivos** (implementados em `app/visualization.py`; os 13–16 usam a feature `investimento_absoluto`); atos D–E (17–21) dependem dos modelos treinados e vêm com as opções 5–8.

---

## 6. Cuidados técnicos (obrigatórios)

1. **Split temporal** (treino 2023–2025, teste 2026) ou `GroupKFold` por `company_id` — nunca `train_test_split` aleatório (painel: ~15 linhas por empresa).
2. **Leakage:** `ai_adoption_stage` é derivado de `ai_adoption_rate` — nunca usar um para prever o outro. Agregados só com informação do passado (lag). Imputação com médias calculadas **só no treino**.
3. **Dados sintéticos/compilados** (Kaggle, base WEF/McKinsey) — citar no relatório; conclusões valem como exercício analítico.
4. **Interpretação de métricas:** R² = fração da variação explicada (vs chutar a média); MAE = erro médio em p.p.; RMSE/MAE ≈ 1,25 = erros normais (sem outliers extraordinários). 90% dos erros ≤ 9,9 p.p.
5. **Desbalanceamento do NB:** full = 1,1% do painel — reportar macro-F1 e matriz de confusão, não só acurácia.
6. **Unidade temporal ambígua:** `ai_training_hours`, `ai_budget_percentage`, `ai_investment_per_employee` sem período documentado — assumir anual e declarar.

---

## 7. Estrutura do código (decidido)

**Estratégia: 1 lógica, 2 frontends** — as funções ficam em módulos; o `main.py` (menu) e o notebook (narrativa) importam os mesmos módulos. Nada de código duplicado.

```
companies-ai-adoption-viewer/
├── main.py                    # menu interativo (as 9 opções)
├── app/                       # ← a lógica (o "cérebro")
│   ├── __init__.py
│   ├── state.py               # classe AppState (guarda df/df_clean/X/y/modelos)
│   ├── data_loader.py         # carregar raw + ficha de qualidade
│   ├── preprocessing.py       # limpeza (3.1) + encoding (3.2)
│   ├── features.py            # feature engineering + seleção
│   ├── models.py              # Linear Regression + Naive Bayes
│   ├── evaluation.py          # métricas (R², MAE, confusão…)
│   ├── predictions.py         # simulação de perfil
│   └── visualization.py       # as ~16 funções de gráfico
├── notebooks/
│   └── analise.ipynb          # notebook que importa app.*
├── scripts/
│   └── inject_dirty_data.py   # já existe
├── original-dataset/          # já existe
├── output/                    # PNGs salvos
├── requirements.txt           # dependências (pandas, numpy, sklearn, matplotlib, seaborn)
├── README.md
└── plano-de-trabalho.md
```

**Paradigma:** programação estruturada (funções + módulos) — enunciado pede funções e menus; POO completa não agrega aqui. Única classe: `AppState` (estado compartilhado entre as opções do menu, com guards "carregue/treine primeiro").

**Ambiente (consertado em 19/12):** `.venv` recriado com **Python 3.11.2** + pandas 3.1.2, numpy 2.4.6, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 (ver `requirements.txt`). No PyCharm, selecionar o interpretador em `.venv/bin/python`.

**Notebook:** rodar no VSCode ou PyCharm Professional (ambos suportam `.ipynb`). PyCharm Community não abre notebook nativamente — nesse caso usar VSCode para o notebook e PyCharm para o script.

---

## 8. Checkpoints em ordem

### Fundamentos (concluído)
- [x] Dataset original em `original-dataset/` (Kaggle intacto + 2 arquivos de apoio).
- [x] `scripts/inject_dirty_data.py` gerando `company_ai_adoption_s0_raw.csv` (7.500–10.000 linhas sujas).
- [x] README com dicionário das 43 variáveis e descrição do dataset.
- [x] Design da narrativa v3: personagem pesquisador + pergunta central "vale a pena? para quem?".
- [x] Estrutura do código definida (pasta `app/` com módulos + notebook + requisitos).
- [x] Ambiente Python consertado: `.venv` com Python 3.11.2 + dependências instaladas + `requirements.txt`.

### Análise preparatória (próximo)
- [x] Testar as 6 features engenheiradas no modelo (quais sobem o R²) → **lista congelada: 22 + `investimento_absoluto`** (única com ΔR² > 0: +0,0008; detalhes na seção 3).
- [x] Confirmar os gráficos descritivos centrais em script de protótipo (`scripts/prototype_charts.py`): 16/16 gerados (PNGs em `output/prototype/`), insights batem com as referências da seção 5; pizza adicionada (#4 Ferramentas de IA) e os 4 gráficos da feature (#13–16).

### Implementação do app (main.py)
- [x] Esqueleto do menu (9 opções + submenus + demo com Enter).
- [x] Opção 1: Load Dataset + ficha de qualidade (antes/depois).
- [x] Opção 2.1: estatísticas básicas.
- [x] Opção 3.1: limpeza (duplicatas, missing MCAR/MAR, outliers, typos, tipos) + salvar `data/company_ai_adoption_s1_clean.csv`.
- [x] Opção 3.2: encoding (one-hot/ordinal/binário) + salvar `data/company_ai_adoption_s2_encoded.csv` (13 categóricas → 5 ordinal + 1 binária + 60 one-hot; 43 → 96 colunas).
- [x] Opção 4: feature engineering (fórmula congelada `investimento_absoluto`) + seleção por correlação + salvar `data/company_ai_adoption_s3_features.csv` (ranking top-25 no relatório, com destaque pras armadilhas de leakage no topo).
- [x] Opção 5: treinar Linear Regression (22 + `investimento_absoluto`) e Naive Bayes (GaussianNB, mesmos 23 preditores) com split temporal 2023–2025/2026 (118.852 treino / 39.580 teste) — relatório com top-5 coeficientes e priors das classes; modelos guardados no estado para as opções 6–8.
- [x] Opção 6: avaliar no teste 2026 — LR: R² 0,8248 · MAE 4,79 · RMSE 6,02 · erro típico reduzido 60% vs baseline ingênuo · 90% dos erros ≤ 9,9 p.p.; NB: acurácia 0,608 · macro-F1 0,466 · confusão só entre vizinhos (nenhuma célula none↔full) + experimento de alvos (5 faixas piora: 0,422; binário "avançado×básico" 0,749).
- [x] Opção 7: simulação de perfil (`app/predictions.py`) — 6 campos-chave (resto = mediana do treino) → taxa prevista (LR) + estágio com probabilidades (NB) + produtividade (regressão complementar). Demo: perfil conservador → taxa 19,6, none (89%), +2,1%; agressivo → 62,5, partial (97,3%), +19,7%.
- [x] Opção 8: gráficos finais 17–21 (predito×observado com R², coeficientes, confusão 4×4, desempenho por classe, síntese em cartões) — consomem as métricas da opção 6 via `build_result_figure`; submenu próprio na opção 8 e disponíveis no 2.2 (exigem avaliação).

### Entrega
- [x] Gráficos da demo (índice da seção 5) como funções com 1–2 frases de narrativa cada — `NARRATIVE` + `DEMO_ACTS` em `app/visualization.py`, demo guiada no submenu 2.2 (Enter avança, 5 atos).
- [x] Notebook (.ipynb) em paralelo ao script — `notebooks/analise.ipynb` (66 células: pipeline S0→S3 + treino + avaliação + 21 gráficos embutidos + simulação + conclusões/limitações), gerado por `scripts/build_notebook.py` (narrativa puxada do `viz.NARRATIVE`) e executado sem erros.
- [x] Relatório: **coberto pelo próprio notebook** (decisão do grupo) — interpretações em markdown após cada etapa, conclusões como comentários no código (exigência do enunciado), conclusão por ato dos gráficos e resumo final na seção 9 (métricas + limitações: sintético, causalidade, desbalanceamento).
- [x] Decidir saída: interativa (janela no menu) + salvar PNGs em `output/` (protótipo) + notebook com figuras embutidas.
