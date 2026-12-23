#!/usr/bin/env python3
"""companies-ai-adoption-viewer — menu principal.

Estudo do fenômeno de adoção de IA nas empresas (Trabalho 2 · Programação
para Data Science). O menu implementa as 9 opções obrigatórias do enunciado;
as opções em desenvolvimento exibem aviso amigável.
"""

from __future__ import annotations

from app.state import AppState
from app import data_loader, features, models, preprocessing, visualization

TITLE = "============  ADOÇÃO DE IA NAS EMPRESAS  ============"


def print_header() -> None:
    print()
    print(TITLE)
    print("Estudo do fenômeno de adoção de IA nas empresas")
    print("Dataset: painel 2023–2026 · 10.000 empresas · 150.000+ registros")


def print_main_menu() -> None:
    print(
        """
 1. Load Dataset
 2. Data Exploration
 3. Data Preprocessing
 4. Feature Engineering & Selection
 5. Train Model
 6. Evaluate Model
 7. Make Predictions
 8. Visualize Results
 9. Exit
"""
    )


# ---------------------------------------------------------------------------
# Opções do menu
# ---------------------------------------------------------------------------
def option_load(state: AppState) -> None:
    """1. Load Dataset: lê o raw sujo e mostra a ficha de qualidade."""
    print("\nCarregando dataset raw (com sujeira controlada)...")
    state.raw = data_loader.load_raw()
    print(data_loader.quality_report(state.raw))
    print(f"\n✅ Dataset carregado: {len(state.raw):,} linhas em memória.")


def submenu_exploration(state: AppState) -> None:
    """2. Data Exploration: estatísticas + visualizações."""
    if not state.require_raw():
        return
    while True:
        print(
            """
 ------------  DATA EXPLORATION  ------------
  2.1 Basic statistics    (describe + missing report)
  2.2 Visualizations      (submenu de gráficos)
  q. Voltar
 -------------------------------------------
"""
        )
        choice = input("Escolha: ").strip().lower()
        if choice == "q":
            return
        if choice == "2.1":
            print(data_loader.basic_statistics(state.raw))
        elif choice == "2.2":
            submenu_visualizations(state)
        else:
            print("Opção inválida.")


def submenu_visualizations(state: AppState) -> None:
    """2.2 Visualizations: índice dos gráficos (descritivos 1–12 disponíveis)."""
    while True:
        print("\n ------------  VISUALIZAÇÕES  ------------")
        print(" 0. ▶ Demo guiada (Enter avança)   [em breve]")
        print(" ----------------------------------------")
        for num, title in visualization.CHART_INDEX:
            marker = "  [modelos]" if num in visualization.PENDING_CHARTS else ""
            print(f" {num:>2}. {title}{marker}")
        print("  q. Voltar")
        print(" ----------------------------------------")
        choice = input("Escolha: ").strip().lower()
        if choice == "q":
            return
        if choice == "0":
            print("⚠️  Demo guiada em desenvolvimento (checkpoint: gráficos).")
            continue
        try:
            num = int(choice)
        except ValueError:
            print("Opção inválida.")
            continue
        title = dict(visualization.CHART_INDEX).get(num)
        if title is None:
            print("Gráfico inexistente.")
            continue
        if num in visualization.PENDING_CHARTS:
            print(f"\n📊 {title} — depende dos modelos treinados (opções 5–8).")
            continue
        if state.clean is None and state.raw is None:
            state.require_raw()
            continue
        df = state.clean if state.clean is not None else state.raw
        if state.clean is None:
            print("⚠️  Usando o dado RAW (sujo) — rode a 3.1 para ver o dado limpo.")
        print(f"\n📊 {title} — feche a janela do gráfico para continuar.")
        try:
            visualization.show_chart(num, df)
        except Exception as exc:
            print(f"⚠️  Não foi possível exibir a janela: {exc}")


def submenu_preprocessing(state: AppState) -> None:
    """3. Data Preprocessing: limpeza + encoding."""
    while True:
        print(
            """
 ------------  DATA PREPROCESSING  ------------
  3.1 Missing value handling   (limpeza completa + salvar CSV limpo)
  3.2 Encoding                 (one-hot / ordinal / binário + salvar CSV codificado)
  q. Voltar
 -------------------------------------------
"""
        )
        choice = input("Escolha: ").strip().lower()
        if choice == "q":
            return
        if choice == "3.1":
            if not state.require_raw():
                continue
            print("\nExecutando a limpeza (tipos -> duplicatas -> outliers -> typos -> missing)...")
            state.clean, report = preprocessing.clean_pipeline(state.raw, save=True)
            print(report)
        elif choice == "3.2":
            if not state.require_clean():
                continue
            print("\nExecutando o encoding (ordinal -> binário -> one-hot)...")
            state.encoded, report = preprocessing.encode_categoricals(state.clean, save=True)
            print(report)
        else:
            print("Opção inválida.")


def option_features(state: AppState) -> None:
    """4. Feature Engineering & Selection."""
    if state.encoded is None:
        print("⚠️  Primeiro rode o encoding (opção 3.2).")
        return
    print("\nExecutando feature engineering + seleção por correlação...")
    state.features, report = features.feature_pipeline(state.encoded, save=True)
    print(report)


def option_train(state: AppState) -> None:
    """5. Train Model."""
    if not state.require_features():
        return
    print("\nTreinando Linear Regression + Naive Bayes (split temporal 2023–2025/2026)...")
    state.models, state.splits, report = models.train_all(state.features)
    print(report)


def option_evaluate(state: AppState) -> None:
    """6. Evaluate Model."""
    print("⚠️  Em desenvolvimento (checkpoint: R²/MAE/RMSE + confusão/F1).")


def option_predict(state: AppState) -> None:
    """7. Make Predictions."""
    print("⚠️  Em desenvolvimento (checkpoint: simulação de perfil).")


def option_visualize(state: AppState) -> None:
    """8. Visualize Results."""
    print("⚠️  Em desenvolvimento (checkpoint: gráficos finais + síntese).")


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------
def main() -> None:
    state = AppState()
    print_header()
    print("\nBem-vindo(a)! Este estudo investiga se a adoção de IA vale a pena")
    print("e para quem (setor, porte, região). Carregue o dataset para começar.")

    while True:
        print_main_menu()
        choice = input("Opção: ").strip()
        if choice == "1":
            option_load(state)
        elif choice == "2":
            submenu_exploration(state)
        elif choice == "3":
            submenu_preprocessing(state)
        elif choice == "4":
            option_features(state)
        elif choice == "5":
            option_train(state)
        elif choice == "6":
            option_evaluate(state)
        elif choice == "7":
            option_predict(state)
        elif choice == "8":
            option_visualize(state)
        elif choice == "9":
            print("\nEncerrando. Até a próxima análise! 👋")
            break
        else:
            print("Opção inválida — escolha de 1 a 9.")


if __name__ == "__main__":
    main()
