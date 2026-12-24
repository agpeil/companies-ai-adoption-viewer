#!/usr/bin/env python3
"""companies-ai-adoption-viewer — menu principal.

Estudo do fenômeno de adoção de IA nas empresas (Trabalho 2 · Programação
para Data Science). O menu implementa as 9 opções obrigatórias do enunciado;
as opções em desenvolvimento exibem aviso amigável.
"""

from __future__ import annotations

from app.state import AppState
from app import (data_loader, evaluation, features, models, predictions,
                 preprocessing, visualization)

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


def run_guided_demo(state: AppState) -> None:
    """0. Demo guiada: percorre os 21 gráficos em 5 atos (Enter avança)."""
    have_metrics = bool(state.metrics)
    df = state.clean if state.clean is not None else state.raw
    if df is None:
        state.require_raw()
        return

    print("\n================  DEMO GUIADA  ================")
    print("A história em 5 atos: mostro → pergunto → investigo → modelo → concluo.")
    print("[Enter] = ver o gráfico · [q] = sair")
    for act, numbers in visualization.DEMO_ACTS:
        print(f"\n--- {act} ---")
        for num in numbers:
            title = dict(visualization.CHART_INDEX)[num]
            print(f"\n📊 {num:>2}. {title}")
            print(f"   {visualization.NARRATIVE[num]}")
            if num in visualization.RESULT_CHARTS and not have_metrics:
                print("   (gráfico disponível após avaliar os modelos — opção 6)")
                answer = input("\n   [Enter] continuar · [q] sair: ").strip().lower()
                if answer == "q":
                    return
                continue
            answer = input("\n   [Enter] ver gráfico · [q] sair: ").strip().lower()
            if answer == "q":
                return
            try:
                if num in visualization.RESULT_CHARTS:
                    visualization.show_result_chart(
                        num, state.metrics, state.models.get("lr"))
                else:
                    visualization.show_chart(num, df)
            except Exception as exc:
                print(f"   ⚠️  janela indisponível: {exc}")
    print("\n✅ Fim da demo — a resposta do estudo: vale a pena, para quem investe.")


def submenu_visualizations(state: AppState) -> None:
    """2.2 Visualizations: índice dos 21 gráficos."""
    while True:
        print("\n ------------  VISUALIZAÇÕES  ------------")
        print(" 0. ▶ Demo guiada (Enter avança)")
        print(" ----------------------------------------")
        for num, title in visualization.CHART_INDEX:
            print(f" {num:>2}. {title}")
        print("  q. Voltar")
        print(" ----------------------------------------")
        choice = input("Escolha: ").strip().lower()
        if choice == "q":
            return
        if choice == "0":
            run_guided_demo(state)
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
        if num in visualization.RESULT_CHARTS:
            if not state.metrics:
                print("⚠️  Gráficos 17–21 precisam da avaliação (opção 6).")
                continue
            print(f"\n📊 {title} — feche a janela do gráfico para continuar.")
            try:
                visualization.show_result_chart(num, state.metrics,
                                                state.models.get("lr"))
            except Exception as exc:
                print(f"⚠️  Não foi possível exibir a janela: {exc}")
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
    if not state.require_model("lr") or not state.require_model("nb"):
        return
    print("\nAvaliando os modelos no ano de teste (2026)...")
    report, state.metrics = evaluation.evaluate_all(
        state.models, state.splits, state.features)
    print(report)


def option_predict(state: AppState) -> None:
    """7. Make Predictions — simular um perfil de empresa."""
    if not state.require_model("lr") or not state.require_model("nb"):
        return
    train_df = state.splits["lr"][0]
    defaults = {col: float(train_df[col].median())
                for col, _ in predictions.PROFILE_FIELDS}

    print("\nDescreva a empresa (Enter = usar a mediana do treino):")
    profile: dict[str, float] = {}
    for col, label in predictions.PROFILE_FIELDS:
        raw = input(f"  {label} [{defaults[col]:,.1f}]: ").strip().replace(",", ".")
        if raw == "":
            continue  # mantém a mediana (padrão)
        try:
            profile[col] = float(raw)
        except ValueError:
            print(f"     ⚠️  valor inválido — usando o padrão {defaults[col]:,.1f}")

    result = predictions.predict_profile(state.models, train_df, profile)
    print(predictions.profile_report(result, profile, defaults))


def option_visualize(state: AppState) -> None:
    """8. Visualize Results — gráficos finais (17–21)."""
    if not state.metrics:
        print("⚠️  Primeiro avalie os modelos (opção 6).")
        return
    while True:
        print("\n ------------  VISUALIZAR RESULTADOS  ------------")
        for num, title in visualization.CHART_INDEX:
            if num in visualization.RESULT_CHARTS:
                print(f" {num:>2}. {title}")
        print("  q. Voltar")
        print(" ------------------------------------------------")
        choice = input("Escolha: ").strip().lower()
        if choice == "q":
            return
        try:
            num = int(choice)
        except ValueError:
            print("Opção inválida.")
            continue
        if num not in visualization.RESULT_CHARTS:
            print("Opção inválida — escolha entre 17 e 21.")
            continue
        title = dict(visualization.CHART_INDEX)[num]
        print(f"\n📊 {title} — feche a janela do gráfico para continuar.")
        try:
            visualization.show_result_chart(num, state.metrics,
                                            state.models.get("lr"))
        except Exception as exc:
            print(f"⚠️  Não foi possível exibir a janela: {exc}")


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
