"""
tracking.py
===========
Integração do projeto **Hashtag-Lifetime-Value** com o ClearML.

Responsabilidades:
- Validar o destino de tracking (ClearML) antes de qualquer treino.
- Criar Tasks imutáveis que funcionam como histórico de execuções.
- Reportar as métricas detalhadas de cada modelo em ``TASKS -> SCALARS``.
- Selecionar o modelo campeão por critério de negócio (LTV) e publicá-lo em
  ``MODEL REGISTRY -> SCALARS``.

As credenciais nunca são lidas do repositório: vêm exclusivamente das variáveis
de ambiente ``CLEARML_API_ACCESS_KEY`` e ``CLEARML_API_SECRET_KEY`` (injetadas
pelo GitHub Actions a partir dos Secrets).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import joblib

PROJECT_NAME = "Hashtag-Lifetime-Value"
CHAMPION_MODEL_NAME = "LTV-Champion-Model"
MODEL_SCALAR_TITLE = "TASKS_MODEL_METRICS"
CHAMPION_SCALAR_TITLE = "MODELS_CHAMPION_SUMMARY"
MODELS_DIR = Path("models")

# Ordem de prioridade das métricas de negócio para escolha do campeão.
# R2: quanto maior, melhor. RMSE/MAE: quanto menor, melhor.
CHAMPION_METRIC_ORDER = ("R2", "RMSE", "MAE")
CHAMPION_ASCENDING = {"R2": False, "RMSE": True, "MAE": True}


def is_clearml_configured() -> bool:
    """Indica se as credenciais do ClearML estão presentes no ambiente."""
    return bool(os.getenv("CLEARML_API_ACCESS_KEY")) and bool(
        os.getenv("CLEARML_API_SECRET_KEY")
    )


def is_running_in_ci() -> bool:
    """Detecta execução em integração contínua (GitHub Actions ou genérico)."""
    return os.getenv("GITHUB_ACTIONS", "").lower() == "true" or os.getenv(
        "CI", ""
    ).lower() == "true"


def validate_tracking_destination() -> None:
    """
    Garante que o destino de tracking é realmente o ClearML.

    Em CI, a ausência de credenciais é um erro fatal: evita execuções silenciosas
    sem rastreabilidade. Fora da CI apenas emite aviso, para não bloquear o
    desenvolvimento local.
    """
    if is_clearml_configured():
        return

    if is_running_in_ci():
        msg = (
            "Destino de tracking inválido: CLEARML_API_ACCESS_KEY e "
            "CLEARML_API_SECRET_KEY não estão definidos no CI. Configure-os em "
            "GitHub > Settings > Secrets and variables > Actions."
        )
        raise RuntimeError(msg)

    print(
        "Aviso: credenciais do ClearML ausentes; a execução local seguirá sem "
        "log remoto."
    )


def build_task_name(now: datetime | None = None) -> str:
    """Gera um nome de Task determinístico baseado no horário UTC da execução."""
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    return f"train-{timestamp}"


def init_clearml_task(task_name: str):
    """Cria uma Task imutável dentro do projeto ClearML do projeto."""
    from clearml import Task

    task = Task.init(
        project_name=PROJECT_NAME,
        task_name=task_name,
        task_type=Task.TaskTypes.training,
        reuse_last_task_id=False,
        auto_connect_frameworks=True,
    )
    _validate_task_project(task)
    return task


def _validate_task_project(task: object) -> None:
    """
    Confere se a Task foi de fato criada no projeto correto.

    Dependendo da versão da API do ClearML, ``Task.project`` devolve o **ID**
    do projeto em vez do nome. Aceitamos tanto o nome exato quanto o ID que
    corresponde a ``PROJECT_NAME`` para não descartar uma Task válida. Se não
    for possível resolver o ID esperado, considera-se a Task válida (a criação
    já recebeu ``project_name`` explícito).
    """
    project = getattr(task, "project", None)
    if project is None or project == PROJECT_NAME:
        return

    try:
        from clearml import Task

        expected_id = Task.get_project_id(project_name=PROJECT_NAME)
    except Exception:  # noqa: BLE001 - API indisponível: não bloqueia o log
        expected_id = None

    if expected_id is None or str(project) == str(expected_id):
        return

    msg = f"Task criada no projeto '{project}', esperado '{PROJECT_NAME}'."
    raise RuntimeError(msg)


def pick_champion(candidates: list[dict]) -> dict:
    """
    Seleciona o modelo campeão pelo critério de negócio de LTV:
    maior R2, depois menor RMSE e, por fim, menor MAE.

    Args:
        candidates: lista de dicts com a chave ``metrics`` (sub-dicionário com
            ``R2``, ``RMSE`` e ``MAE``).

    Returns:
        O dicionário candidato vencedor.
    """
    if not candidates:
        raise ValueError("Nenhum candidato disponível para seleção do campeão.")

    def sort_key(item: dict) -> tuple:
        metrics = item["metrics"]
        return tuple(
            metrics[name] if CHAMPION_ASCENDING[name] else -metrics[name]
            for name in CHAMPION_METRIC_ORDER
        )

    return min(candidates, key=sort_key)


def report_model_metrics(task, model_name: str, metrics: dict[str, float]) -> None:
    """Registra as métricas detalhadas de cada modelo em ``TASKS -> SCALARS``."""
    logger = task.get_logger()
    for metric_name, value in metrics.items():
        logger.report_scalar(
            title=f"{MODEL_SCALAR_TITLE}/{metric_name}",
            series=model_name,
            value=float(value),
            iteration=0,
        )


def _flush_model_reporter(model: object) -> None:
    """
    Força o envio imediato dos eventos de scalar pendentes do modelo.

    O reporter do modelo envia eventos de forma assíncrona (buffer + thread). Se
    publicarmos o modelo antes desse envio, o ClearML rejeita os eventos com
    ``Invalid model id`` — modelos publicados ficam bloqueados (locked) para
    escrita. Este flush garante que os scalars sejam entregues enquanto o modelo
    ainda é um rascunho. É uma operação best-effort: nunca deve quebrar a
    execução caso a API interna mude.
    """
    reporter = getattr(model, "_reporter", None)
    if reporter is None:
        return
    try:
        flush = getattr(reporter, "flush", None)
        if callable(flush):
            flush()
        wait = getattr(reporter, "wait_for_events", None)
        if callable(wait):
            wait(timeout=60)
    except Exception:  # noqa: BLE001 - flush best-effort; não deve quebrar a execução
        pass


def _archive_previous_champions(keep_model_id: str | None = None) -> int:
    """
    Arquiva os campeões anteriores (mesmo nome) mantendo um único ativo.

    O ClearML não versiona modelos nativamente: cada publicação cria uma nova
    entrada no Model Registry. Para preservar a política de campeão único,
    arquivamos as entradas anteriores (não arquivadas) do mesmo nome e mantemos
    apenas ``keep_model_id``.

    Operação best-effort: qualquer falha é ignorada para não quebrar o treino.

    Returns:
        Quantidade de modelos arquivados.
    """
    try:
        from clearml.backend_api.services import models as models_api
        from clearml.backend_api.session import Session

        session = Session()
        res = session.send(
            models_api.GetAllRequest(
                name=CHAMPION_MODEL_NAME,
                system_tags=["-archived"],
                only_fields=["id", "name"],
                size=1000,
            )
        )
        found = getattr(res.response, "models", None) or []
        ids = [
            model.id
            for model in found
            if getattr(model, "name", None) == CHAMPION_MODEL_NAME
            and model.id != keep_model_id
        ]
        if not ids:
            return 0
        session.send(models_api.ArchiveManyRequest(ids=ids))
        return len(ids)
    except Exception:  # noqa: BLE001 - best-effort; não deve quebrar a execução
        return 0


def register_champion_model(task, champion: dict, models_dir: Path = MODELS_DIR):
    """
    Publica o modelo campeão no Model Registry do ClearML.

    Política de registry (evita poluição):
    - Existe **um único** campeão ativo com o nome ``LTV-Champion-Model``.
    - Cada execução bem-sucedida publica um novo registro e **arquiva** os
      campeões anteriores (o ClearML não versiona modelos nativamente), de
      forma que permaneça apenas o mais recente ativo.
    - A versão recém-publicada é marcada com a tag ``champion``.

    Returns:
        O ``OutputModel`` publicado.
    """
    from clearml import OutputModel

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    weights_path = models_dir / f"{champion['run_name']}_champion.pkl"
    joblib.dump(champion["pipeline"], weights_path)

    metrics = champion["metrics"]
    model = OutputModel(task=task, name=CHAMPION_MODEL_NAME)
    # ``async_enable=False`` garante que os pesos sejam registrados de forma
    # síncrona antes de seguirmos para o reporte de scalars e a publicação.
    model.update_weights(weights_filename=str(weights_path), async_enable=False)
    metadata = {
        "algorithm": champion["name"],
        "selection_criterion": "max R2, then min RMSE, then min MAE",
        "evaluation_set": "holdout 20% (train_test_split, random_state=42)",
        "target": "LTV",
        "R2": metrics["R2"],
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
    }
    for key, value in metadata.items():
        model.set_metadata(key, str(value))
    # ``OutputModel`` não expõe ``set_tags``; as tags são atribuídas pela
    # propriedade ``tags`` (compatível com as versões 1.x do ClearML).
    model.tags = ["champion", "ltv", "regression", champion["run_name"]]

    # Resumo enxuto do campeão como scalars **do próprio modelo**: é este o
    # caminho que alimenta ``MODELS -> SCALARS`` no ClearML. O logger da Task
    # (usado em ``report_model_metrics``) alimenta apenas ``TASKS -> SCALARS``.
    #
    # O reporte precisa ocorrer ENQUANTO o modelo ainda é rascunho: o ClearML
    # rejeita eventos enviados a um modelo já PUBLICADO (locked) com o erro
    # ``Invalid model id``. Como o envio do reporter é assíncrono, forçamos o
    # flush ANTES de publicar para garantir a entrega dos scalars.
    for metric_name, value in metrics.items():
        model.report_scalar(
            title=f"{CHAMPION_SCALAR_TITLE}/{metric_name}",
            series=champion["name"],
            value=float(value),
            iteration=0,
        )
    _flush_model_reporter(model)

    model.publish()
    # Mantém um único campeão ativo: arquiva os registros anteriores do mesmo
    # nome somente após a nova publicação ter sido concluída com sucesso.
    _archive_previous_champions(keep_model_id=model.id)
    return model
