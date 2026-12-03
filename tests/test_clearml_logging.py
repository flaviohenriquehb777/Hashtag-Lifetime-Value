"""
Teste de integração do pipeline de treino com o ClearML (totalmente mockado).

Valida o fluxo de logging, seleção de campeão e fallback sem credenciais,
sem exigir acesso real ao servidor ClearML.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src import pipeline_train


@pytest.fixture
def synthetic_final_csv(tmp_path):
    """Gera um CSV final sintético compatível com o preprocessor do projeto."""
    n = 120
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "LTV": rng.uniform(100, 1000, n),
            "data_compra": pd.date_range("2023-01-01", periods=n, freq="D"),
            "valor_1_compra": rng.uniform(50, 500, n),
            "recorrente_1_compra": rng.integers(0, 2, n),
            "Produto Fonte": rng.choice(["Excel", "Power BI", "Python"], n),
            "Fonte Campanha": rng.choice(["Google", "Facebook", "Instagram"], n),
            "Sexo": rng.choice(["Masculino", "Feminino"], n),
            "Formacao": rng.choice(["Superior", "Médio"], n),
        }
    )
    path = tmp_path / "final.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_run_training_logs_metrics_and_registers_champion(
    synthetic_final_csv, monkeypatch
) -> None:
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "fake-access")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "fake-secret")

    fake_task = MagicMock()

    with patch.object(
        pipeline_train, "init_clearml_task", return_value=fake_task
    ) as mock_init, patch.object(
        pipeline_train, "report_model_metrics"
    ) as mock_report, patch.object(
        pipeline_train, "register_champion_model"
    ) as mock_register:
        pipeline_train.run_training(synthetic_final_csv)

    mock_init.assert_called_once()
    fake_task.connect.assert_called_once()
    # 4 modelos avaliados
    assert mock_report.call_count == 4
    mock_register.assert_called_once()

    # O campeão registrado deve ser exatamente o de melhor R2 (mesmo critério
    # de desempate do pick_champion: R2 desc, RMSE asc, MAE asc).
    calls = mock_report.call_args_list

    def champion_key(call):
        metrics = call.args[2]
        return (metrics["R2"], -metrics["RMSE"], -metrics["MAE"])

    expected = max(calls, key=champion_key)
    champion = mock_register.call_args.args[1]
    assert champion["name"] == expected.args[1]
    assert set(champion["metrics"]) == {"R2", "RMSE", "MAE"}


def test_run_training_fails_in_ci_without_secrets(synthetic_final_csv, monkeypatch) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    with pytest.raises(RuntimeError):
        pipeline_train.run_training(synthetic_final_csv)


def test_run_training_falls_back_locally_without_secrets(
    synthetic_final_csv, monkeypatch
) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CI", raising=False)

    with patch.object(pipeline_train, "init_clearml_task") as mock_init:
        pipeline_train.run_training(synthetic_final_csv)

    # Sem credenciais, nenhuma Task remota é criada (fallback local).
    mock_init.assert_not_called()
