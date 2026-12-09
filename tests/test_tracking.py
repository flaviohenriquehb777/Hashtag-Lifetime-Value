"""
Testes unitários do módulo de tracking ClearML.

Não exigem credenciais reais: uso de mocks e variáveis de ambiente controladas.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src import tracking

# --- Configuração / validação de destino --------------------------------------


def test_is_clearml_configured_false_without_keys(monkeypatch) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    assert tracking.is_clearml_configured() is False


def test_is_clearml_configured_true_with_keys(monkeypatch) -> None:
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "fake-access")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "fake-secret")
    assert tracking.is_clearml_configured() is True


def test_validate_destination_raises_in_ci_without_keys(monkeypatch) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    with pytest.raises(RuntimeError, match="CLEARML_API_ACCESS_KEY"):
        tracking.validate_tracking_destination()


def test_validate_destination_warns_locally_without_keys(monkeypatch, capsys) -> None:
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("CLEARML_API_SECRET_KEY", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CI", raising=False)

    tracking.validate_tracking_destination()

    assert "sem" in capsys.readouterr().out


def test_validate_destination_ok_with_keys(monkeypatch) -> None:
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "fake-access")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "fake-secret")

    # Não deve levantar exceção.
    tracking.validate_tracking_destination()


# --- Nome da Task -------------------------------------------------------------


def test_build_task_name_is_deterministic() -> None:
    now = datetime(2026, 8, 21, 15, 39, 7, tzinfo=timezone.utc)
    assert tracking.build_task_name(now) == "train-20260821-153907"


# --- Validação do projeto da Task ---------------------------------------------


def _fake_clearml_module(project_id: str):
    fake = MagicMock()
    fake.Task.get_project_id.return_value = project_id
    return fake


def test_validate_task_project_accepts_project_name(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "clearml", _fake_clearml_module("some-id"))

    task = MagicMock()
    task.project = tracking.PROJECT_NAME

    # Não deve levantar exceção.
    tracking._validate_task_project(task)


def test_validate_task_project_accepts_matching_project_id(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "clearml", _fake_clearml_module("abc123"))

    task = MagicMock()
    task.project = "abc123"

    # task.project pode devolver o ID do projeto; deve ser aceito.
    tracking._validate_task_project(task)


def test_validate_task_project_rejects_foreign_project(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "clearml", _fake_clearml_module("expected-id"))

    task = MagicMock()
    task.project = "other-id"

    with pytest.raises(RuntimeError, match="esperado"):
        tracking._validate_task_project(task)


# --- Seleção do campeão -------------------------------------------------------


def test_pick_champion_prefers_highest_r2() -> None:
    candidates = [
        {"name": "A", "metrics": {"R2": 0.80, "RMSE": 100.0, "MAE": 50.0}},
        {"name": "B", "metrics": {"R2": 0.90, "RMSE": 200.0, "MAE": 90.0}},
    ]
    assert tracking.pick_champion(candidates)["name"] == "B"


def test_pick_champion_tiebreaks_by_rmse_then_mae() -> None:
    candidates = [
        {"name": "A", "metrics": {"R2": 0.90, "RMSE": 100.0, "MAE": 40.0}},
        {"name": "B", "metrics": {"R2": 0.90, "RMSE": 90.0, "MAE": 80.0}},
    ]
    assert tracking.pick_champion(candidates)["name"] == "B"


def test_pick_champion_empty_raises() -> None:
    with pytest.raises(ValueError):
        tracking.pick_champion([])


# --- Reporte de métricas ------------------------------------------------------


def test_report_model_metrics_reports_all_scalars() -> None:
    task = MagicMock()
    logger = MagicMock()
    task.get_logger.return_value = logger

    tracking.report_model_metrics(task, "Modelo X", {"R2": 0.9, "RMSE": 1.0, "MAE": 0.5})

    assert logger.report_scalar.call_count == 3


# --- Flush do reporter do modelo ----------------------------------------------


def test_flush_model_reporter_forca_envio_dos_eventos() -> None:
    model = MagicMock()

    tracking._flush_model_reporter(model)

    model._reporter.flush.assert_called_once()
    model._reporter.wait_for_events.assert_called_once()


def test_flush_model_reporter_ignora_modelo_sem_reporter() -> None:
    class _SemReporter:
        """Objeto sem atributo privado ``_reporter``."""

    # Não deve levantar exceção.
    tracking._flush_model_reporter(_SemReporter())


def test_flush_model_reporter_e_best_effort() -> None:
    model = MagicMock()
    model._reporter.flush.side_effect = RuntimeError("falha simulada")

    # Uma falha no flush interno não pode quebrar a execução do treino.
    tracking._flush_model_reporter(model)


# --- Registro do campeão (política de registry) -------------------------------


def _fake_model(model_id: str, name: str = tracking.CHAMPION_MODEL_NAME):
    model = MagicMock()
    model.id = model_id
    model.name = name
    return model


def test_archive_previous_champions_arquiva_os_anteriores(monkeypatch) -> None:
    getall = MagicMock()
    getall.response.models = [
        _fake_model("keep"),
        _fake_model("old-1"),
        _fake_model("old-2"),
        _fake_model("outro", name="Outro-Modelo"),
    ]

    fake_session = MagicMock()
    fake_session.send.side_effect = [getall, MagicMock()]

    fake_session_module = MagicMock()
    fake_session_module.Session.return_value = fake_session
    fake_services = MagicMock()

    monkeypatch.setitem(sys.modules, "clearml.backend_api.services", fake_services)
    monkeypatch.setitem(sys.modules, "clearml.backend_api.session", fake_session_module)

    archived = tracking._archive_previous_champions(keep_model_id="keep")

    # Arque apenas os campeoes anteriores; preserva o atual e ignora nomes
    # diferentes.
    assert archived == 2
    fake_services.models.ArchiveManyRequest.assert_called_once_with(
        ids=["old-1", "old-2"]
    )


def test_archive_previous_champions_e_best_effort(monkeypatch) -> None:
    fake_session_module = MagicMock()
    fake_session_module.Session.side_effect = RuntimeError("sem conexão")
    monkeypatch.setitem(sys.modules, "clearml.backend_api.services", MagicMock())
    monkeypatch.setitem(sys.modules, "clearml.backend_api.session", fake_session_module)

    # Falha de rede não pode quebrar o treino; retorna 0.
    assert tracking._archive_previous_champions(keep_model_id="x") == 0


@patch("src.tracking.joblib")
def test_register_champion_uses_single_model_name(mock_joblib, tmp_path, monkeypatch) -> None:
    fake_clearml = MagicMock()
    model_instance = MagicMock()
    fake_clearml.OutputModel.return_value = model_instance
    monkeypatch.setitem(sys.modules, "clearml", fake_clearml)

    task = MagicMock()
    task.get_logger.return_value = MagicMock()

    # Evita qualquer chamada real ao backend ao arquivar campeões anteriores.
    archive_mock = MagicMock()
    monkeypatch.setattr(tracking, "_archive_previous_champions", archive_mock)

    champion = {
        "name": "2. Regressão Linear",
        "run_name": "2_Regressão_Linear",
        "pipeline": object(),
        "metrics": {"R2": 0.85, "RMSE": 500.0, "MAE": 400.0},
    }

    model = tracking.register_champion_model(task, champion, models_dir=tmp_path)

    assert model is model_instance
    fake_clearml.OutputModel.assert_called_once()
    assert fake_clearml.OutputModel.call_args.kwargs["name"] == tracking.CHAMPION_MODEL_NAME
    model.update_weights.assert_called_once()
    # O upload precisa ser síncrono para que o model id já exista ao reportar scalars.
    assert model.update_weights.call_args.kwargs["async_enable"] is False
    # set_metadata recebe (key, value) por chave no ClearML 1.x.
    assert model.set_metadata.call_count == 7
    assert all(len(call.args) == 2 for call in model.set_metadata.call_args_list)
    assert "champion" in model.tags
    # O resumo do campeão precisa ir para o próprio modelo (MODELS -> SCALARS),
    # não para o logger da Task (TASKS -> SCALARS).
    assert model.report_scalar.call_count == 3
    task.get_logger.assert_not_called()

    # Ordem crítica: o ClearML rejeita eventos enviados a um modelo já PUBLICADO
    # (locked). Reportar os scalars e forçar o flush do reporter deve acontecer
    # ANTES de model.publish().
    call_names = [call[0] for call in model.mock_calls]
    publish_idx = call_names.index("publish")
    report_idxs = [i for i, name in enumerate(call_names) if name == "report_scalar"]
    assert len(report_idxs) == 3
    assert max(report_idxs) < publish_idx
    flush_idxs = [i for i, name in enumerate(call_names) if name == "_reporter.flush"]
    assert flush_idxs
    assert max(flush_idxs) < publish_idx

    model.publish.assert_called_once()
    # A política de campeão único arquiva os registros anteriores, preservando
    # o modelo recém-publicado.
    archive_mock.assert_called_once_with(keep_model_id=model_instance.id)
