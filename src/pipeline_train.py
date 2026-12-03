"""
pipeline_train.py
=================
Treino dos modelos de LTV com rastreamento de experimentos no **ClearML**.

O script:
1. Valida que o destino de tracking é o ClearML (falha em CI sem credenciais).
2. Cria uma Task imutável para a execução (histórico).
3. Treina os modelos e registra métricas em ``TASKS -> SCALARS``.
4. Seleciona o campeão por critério de negócio e o publica no Model Registry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.models import build_gemini_style_pipelines
from src.tracking import (
    build_task_name,
    init_clearml_task,
    is_clearml_configured,
    pick_champion,
    register_champion_model,
    report_model_metrics,
    validate_tracking_destination,
)

TARGET_COL = "LTV"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def _slug(name: str) -> str:
    """Normaliza o nome do modelo para uso como identificador/arquivo."""
    return name.replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")


def _train_and_evaluate(pipeline, x_train, y_train, x_test, y_test) -> dict[str, float]:
    """Treina um pipeline e devolve as métricas de regressão no holdout."""
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    return {
        "R2": float(r2_score(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAE": float(mean_absolute_error(y_test, y_pred)),
    }


def run_training(input_path: str) -> None:
    """Executa o treino completo dos modelos e o log no ClearML."""
    # 1. Valida o destino de tracking ANTES de qualquer treino.
    validate_tracking_destination()

    task = None
    if is_clearml_configured():
        try:
            task = init_clearml_task(build_task_name())
            print("ClearML inicializado para o projeto Hashtag-Lifetime-Value.")
        except Exception as exc:  # noqa: BLE001
            print(f"Aviso: não foi possível iniciar a Task no ClearML ({exc}).")
    else:
        print("Aviso: credenciais ClearML ausentes; execução local sem log remoto.")

    print(f"Lendo dados de: {input_path}")
    df = pd.read_csv(input_path)

    # Recria os atributos temporais esperados pelo preprocessor de src/models.py.
    if "data_compra" in df.columns:
        df["data_compra"] = pd.to_datetime(df["data_compra"])
        df["dia_semana_compra"] = df["data_compra"].dt.dayofweek
        df["mes_compra"] = df["data_compra"].dt.month
        print("Atributos temporais (mes_compra, dia_semana_compra) recriados.")

    x = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    if task is not None:
        task.connect(
            {
                "target": TARGET_COL,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train": int(len(x_train)),
                "n_test": int(len(x_test)),
                "n_features": int(x_train.shape[1]),
            },
            name="Configuração",
        )

    pipelines = build_gemini_style_pipelines()
    print(f"Iniciando treinamento de {len(pipelines)} modelos...")

    candidates: list[dict] = []
    for name, pipeline in pipelines.items():
        print(f"Treinando {name}...")
        metrics = _train_and_evaluate(pipeline, x_train, y_train, x_test, y_test)
        print(
            f"[{name}] R2: {metrics['R2']:.4f} | "
            f"RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f}"
        )

        candidates.append(
            {
                "name": name,
                "run_name": _slug(name),
                "pipeline": pipeline,
                "metrics": metrics,
            }
        )

        if task is not None:
            report_model_metrics(task, name, metrics)

    champion = pick_champion(candidates)
    print(
        f"Modelo campeão: {champion['name']} "
        f"(R2={champion['metrics']['R2']:.4f})"
    )

    if task is not None:
        try:
            register_champion_model(task, champion)
            print("Modelo campeão publicado no ClearML Model Registry.")
        except Exception as exc:  # noqa: BLE001
            print(f"Aviso: falha ao registrar o modelo campeão ({exc}).")

    print("Treinamento e log de experimentos concluídos!")


if __name__ == "__main__":
    input_file = "data/final/ltv_base_final.csv"
    if len(sys.argv) > 1:
        input_file = sys.argv[1]

    if not Path(input_file).exists():
        print(f"Erro: arquivo {input_file} não encontrado.")
        sys.exit(1)

    run_training(input_file)
