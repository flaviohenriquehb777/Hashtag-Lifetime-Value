# Migração DagsHub/MLflow → ClearML

> Documento de referência da migração do **Hashtag-Lifetime-Value** para o **ClearML**,
> com padrão de produção: rastreabilidade, segurança (GitHub Secrets), reprodutibilidade
> e automação via GitHub Actions.

---

## 1. Diagnóstico (auditoria)

| Componente | Estado anterior | Estado após migração |
|---|---|---|
| **Tracking de experimentos** | MLflow (DagsHub) — `mlflow.start_run`, `mlflow.log_metric` | **ClearML Tasks** (`TASKS → SCALARS`) |
| **Model Registry** | MLflow `registered_model_name` por run (4 modelos) | **ClearML** — 1 modelo `LTV-Champion-Model` versionado |
| **Versionamento de dados** | DVC com remote S3 (DagsHub) | **DVC mantido** (remote S3 do DagsHub, só dados) |
| **Automação** | GitHub Actions (Secrets DagsHub) | GitHub Actions (Secrets ClearML) |
| **Dependências de tracking** | `mlflow`, `dagshub` | `clearml` (removidos `mlflow` e `dagshub`) |
| **Qualidade de código** | `black`, `isort`, `flake8` | `ruff` |

### Riscos/e decisões identificados

- **Variável global `MLFLOW_TRACKING_URI` herdada de outro projeto**: podia redirecionar
  experimentos para o projeto errado. O código antigo tinha uma proteção
  (`_tracking_uri_do_projeto`). Com a migração, **o MLflow deixou de ser usado**, então
  variáveis globais de MLflow não afetam mais o projeto. Nenhuma variável de ambiente do
  Windows foi alterada.
- **Falha silenciosa**: o CI antigo usava `continue-on-error` no treino. Mantivemos a
  resiliência a falhas de rede, mas adicionamos um **gate dedicado** que falha claramente
  quando os Secrets do ClearML não estão configurados.
- **Poluição do Model Registry**: cada execução registrava 4 modelos novos. Agora há um
  único modelo com versionamento.

---

## 2. Arquitetura ClearML

- **Projeto:** `Hashtag-Lifetime-Value` (nome exato).
- **Tasks (histórico imutável):** uma Task por execução (`train-YYYYMMDD-HHMMSS`),
  com `reuse_last_task_id=False`. Cada Task associa:
  - Parâmetros: `target`, `test_size`, `random_state`, `n_train`, `n_test`, `n_features`.
  - Métricas detalhadas de todos os modelos (``TASKS → SCALARS``).
  - Commit/seed/config da execução (via conectividade automática do ClearML).
- **Model Registry:**
  - Nome único: `LTV-Champion-Model`.
  - Critério de seleção (negócio — LTV): **maior R²**, desempate por **menor RMSE** e
    depois **menor MAE**, avaliados no **holdout de 20%** (`train_test_split`,
    `random_state=42`).
  - Resumo enxuto do campeão exposto em ``MODELS → SCALARS`` (título
    `MODELS_CHAMPION_SUMMARY`) + metadados do modelo.

### Política do Model Registry (evitar duplicatas)

1. Existe **um único** modelo registrado: `LTV-Champion-Model`.
2. Cada execução bem-sucedida cria uma **nova versão imutável** desse mesmo modelo
   (não cria entradas duplicadas no registry).
3. A versão recém-publicada recebe a tag `champion`, permanecendo identificável como o
   campeão ativo.
4. **Nenhum modelo remoto é apagado ou arquivado sem conferência de linhagem e
   autorização explícita.**

---

## 3. Segurança e credenciais

- Credenciais usadas apenas via variáveis de ambiente:
  - `CLEARML_API_ACCESS_KEY`
  - `CLEARML_API_SECRET_KEY`
- Definidas **exclusivamente** em GitHub → Settings → Secrets and variables → Actions.
- Nunca gravadas/imprimidas no repositório e sem dependência de variáveis globais
  persistentes do sistema.
- Workflows de **pull request não recebem Secrets** (o gate roda apenas em push para
  `main`/`master`).

---

## 4. Histórico existente (não é migrado automaticamente)

O histórico do DagsHub **não é transferido** para o ClearML. Ele permanece como
**arquivo/referência**. **Não reexecutamos o histórico** apenas para duplicá-lo.

| Artefato de histórico | Onde permanece | Ação |
|---|---|---|
| Runs de MLflow (4 modelos) | DagsHub (UI) | Referência estática |
| Modelos registrados no MLflow | DagsHub (UI) | Referência estática |
| `data/raw/ltv_base.csv` e finais | DVC (remote S3 DagsHub) | **Mantido** |
| `dvc.lock`, `*.dvc` | Git | **Mantido** |
| Notebooks de execuções passadas | `notebooks/history_runs/` | **Mantido** |

---

## 5. Limitações conhecidas

- O ClearML expõe métricas de modelo via **metadados do modelo** e via **scalars da Task
  de linhagem** (não há um store de scalar isolado do modelo como no MLflow). Por isso o
  resumo do campeão é registrado em ambos.
- A validação remota (publicação real no ClearML) só ocorre no **GitHub Actions**, com
  os Secrets configurados.

---

## 6. Passos para validar o ClearML

1. Confirmar os Secrets `CLEARML_API_ACCESS_KEY` e `CLEARML_API_SECRET_KEY` no GitHub.
2. Fazer push para `main` → o workflow executa:
   - `ruff check src tests`
   - gate **"Validar destino de tracking (ClearML)"** (falha se faltar Secret);
   - `dvc repro` (treino + log no ClearML);
   - `pytest tests/`.
3. No ClearML, verificar:
   - Projeto **`Hashtag-Lifetime-Value`** com as Tasks de treino;
   - `TASKS → SCALARS` com as métricas dos 4 modelos;
   - `MODELS → SCALARS`/Model Registry com **`LTV-Champion-Model`** e suas versões.
