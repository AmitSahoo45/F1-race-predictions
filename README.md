# Apex Forecast

A cinematic Formula 1 forecasting application: a local Python data and ML pipeline publishes validated, immutable JSON to a static Next.js site. There is no runtime API or database server.

**Current evidence:** the application uses real provider calendars, archived session observations, and chronological historical backtests (2022–2024 development, locked 2025 held-out test, separate 2026 evaluation). Synthetic predictions have been removed from its public data bundle; evaluated CatBoost and baseline models are registered in `models/registry.json`. All reported metrics remain historical reconstructions, and a prospective race weekend and public deployment remain separate release gates; see [verification](docs/verification.md).

## Run locally

Prerequisites: Python 3.13, Node.js 22, uv, and pnpm 9.15.9. Run commands from the project root unless noted.

```powershell
uv sync --locked --all-groups
uv run f1forecast validate
pnpm --dir web install --frozen-lockfile
pnpm --dir web dev
```

Open `http://localhost:3000`. The local public artifact bundle is sufficient to run the application offline after dependency installation. If using the environment installed by Codex on Windows, uv is also available at `.venv/Scripts/uv.exe` and Python at `.venv/Scripts/python.exe`.

```powershell
uv run pytest -q
uv run pytest pipeline/tests/test_models.py::test_pl_samples_are_reproducible_normalized_and_nested -q
uv run ruff check pipeline
uv run pyright
pnpm --dir web lint
pnpm --dir web test:unit
pnpm --dir web build
pnpm --dir web typecheck
pnpm --dir web exec playwright install chromium
pnpm --dir web test:e2e --workers=1
```

Windows restricted environments can require an elevated tool execution for Python temporary directories. Use a dedicated workspace test directory: `uv run pytest --basetemp=.cache/pytest-local -q`. Never point `--basetemp` at a directory containing work you want to keep: pytest manages that directory.

## Data → training → release

The pipeline exposes commands for cached, resumable ingestion. Direct FastF1 downloads honor its provider limits; the historical archive and its coverage are documented separately in [data feasibility](docs/data-feasibility.md). Raw archives stay local.

> Since October 2026 F1's timing archive serves only signed-in, paying F1 TV subscribers. Direct FastF1 downloads (`ingest`, `backfill`, scheduled ticks) therefore fail closed with "FastF1 could not load timing data" for any session that is not already cached.
>
> During a weekend, the tick then reads the refused session from the TracingInsights mirror's current revision. The commit is recorded in every source URL, and the same checks apply as for the pinned import. Forecasts can therefore still be issued once the mirror has published the practice or qualifying data, which took 1–4 hours after each Qatar 2026 session. The 2026 Qatar qualifying forecast was issued this way.
>
> A completed weekend can still be imported from the TracingInsights mirror from 24 hours after its race. The mirror revision pinned in `COMMITS` (`pipeline/src/f1forecast/bulk_provider.py`) must contain that weekend; a new pin needs an overlap check of the files already archived. Then run:
>
> ```powershell
> uv run python -m f1forecast.bulk_backfill --years 2026 --rounds 22 --sessions FP1 FP2 FP3 Q R
> uv run f1forecast publish-history --offline --snapshot-files --reports models/approved/_shared/evaluation-qualifying-60d004bcce1b.json models/approved/_shared/evaluation-race-8d85ff33aa38.json
> ```
>
> Pass the evaluation reports of the approved release. Sprint sessions (SQ, S) cannot be imported this way. Without FastF1's driver list, practice entry lists come from the mirror and leave out drivers who ran no laps; such sessions are labelled "lap drivers only".

```powershell
# Inspect one real session first: Bahrain 2025 FP1.
uv run f1forecast ingest 2025 4 FP1

# Full eligible history; progress is preserved across failures/restarts.
uv run f1forecast backfill --start-year 2022 --end-year 2026
uv run f1forecast prepare
uv run f1forecast export-history

# Use the same prepared dataset and recipe for evaluation and final fitting.
uv run f1forecast evaluate qualifying
uv run f1forecast evaluate race
uv run f1forecast train qualifying --training-cutoff 2026-09-26T00:00:00Z
uv run f1forecast train race --training-cutoff 2026-09-26T00:00:00Z

# Publish real evaluation evidence only after the historical test has run.
uv run f1forecast publish-evaluation --reports models/runs/qualifying.evaluation.json models/runs/race.evaluation.json

# Baseline is eligible if evaluated; CatBoost additionally needs the promotion gate.
uv run f1forecast approve --kind baseline --metadata models/runs/race.metadata.json --report models/runs/race.evaluation.json --history data/history.parquet
```

Choose a training cutoff after the completed races you intend to include and before the forecast being served. Run the corresponding approval command for qualifying too. `--kind catboost` is rejected if the learned model has not beaten the strongest development-selected baseline on paired held-out events without worsening position error. Reports and model metadata must match their data and training recipe. Published probability claims remain model estimates.

Approved releases contain small **derived** history summaries, model weights, evaluation evidence and integrity hashes under `models/approved/`; keep these together when committing a release. Raw Parquet archives, DuckDB and FastF1 caches stay under ignored `data/`. Each driver probability comes from the same 20,000 seeded full-order samples. Top ten is a points-position proxy, not awarded-points probability.

## Weekend operation

```powershell
uv run f1forecast sync-calendar 2026
uv run f1forecast tick --refresh-calendar
uv run f1forecast validate
```

Calendar synchronization refreshes actual provider events. Completed sessions (including sprint qualifying and sprint) are refreshed independently of forecasts for seven days after their scheduled end. Finalized observations publish practice analysis, driver identities and available telemetry even without an approved model or issued forecast. SQ/S are archived; the current UI's result views remain qualifying and race. Incomplete feeds are retried and complete cached sessions are reused.

Forecasts are issued once, in the final polling window before the 30-minute cutoff. Delayed jobs never backfill an issued forecast. A missing approved model, required input, or unvalidated optional-data case prevents forecast publication. Missing forecasts become explicit unavailable states in the UI even if a static build has become old.

Entrants can be inferred from the latest completed pre-target session, with this provenance visible in the forecast. To incorporate a confirmed substitution before a specific target, use a JSON array of driver objects (`id`, `code`, `name`, `team`, `color`) and record its source:

```powershell
uv run f1forecast set-entrants 2026-18 --target race --file data/race-entry-list.json --source "URL or reference for the pre-race entry list"
```

Target rosters are independent; a replacement before the race must not rewrite the qualifying forecast. A late withdrawal or a change not yet available to the pipeline remains a forecasting limitation. Actual results are exported separately once the provider confirms session finalization.

```powershell
uv run f1forecast export-analysis 2025-04
```

Only use `demo` for the demonstration site or a separate output directory; it restores synthetic examples. The archive rejects changes to an existing forecast ID. Recovery from an interrupted publication is documented in [operations](docs/operations.md).

## Static hosting and automation

The workflows are ready for a public GitHub repository, but no repository has been created, pushed or deployed by this implementation.

1. Push reviewed code and derived release artifacts to your repository.
2. Select **GitHub Actions** as the repository's Pages build source.
3. Run **Deploy static site**. Its build receives the correct project `basePath`.
4. The workflow polls at minutes 3, 13, 23, 33, 43 and 53 from Thursday through Monday UTC and runs a once-daily calendar check on Tuesday and Wednesday UTC, saving the archive cache only when session files change. GitHub may delay these runs; three nominal attempts per forecast window are not guaranteed. Completed-session refreshes run outside forecast windows and without an approved model. Observation-only changes also trigger deployment; unchanged data creates no commit. Check `available_sessions`, `pending_sessions`, `updated_analyses` and `errors` in the execution summary. Each recorded error appears as a workflow warning. A crashed tick fails the run. A run in which a target passes its cutoff without a forecast publishes its changes and then fails its final `alert` job, so GitHub sends a failure notification. If scheduling is delayed, manually dispatch `forecast.yml`; forecast issuance still requires the run to finish before the cutoff.

### Reliable forecast timing

GitHub starts scheduled runs late (a median gap of about five hours here), and a forecast can be issued only in the 30 minutes before its cutoff. Two triggers cover this:

- **Window waiter (built in).** `forecast-window.yml` is scheduled every 30 minutes, Thursday to Monday. Each run that GitHub starts waits for any forecast window opening in the next 5.5 hours, then dispatches `forecast.yml` 24, 14 and 6 minutes before the cutoff.
- **External timer (recommended).** A free scheduler such as cron-job.org calls GitHub's dispatch API every 10 minutes, so runs start on time:
  1. In GitHub, go to *Settings → Developer settings → Personal access tokens → Fine-grained tokens*. Create a token with access to this repository only, and the repository permission *Actions: Read and write*.
  2. In the scheduler, create a `POST` request to `https://api.github.com/repos/<owner>/<repo>/actions/workflows/forecast.yml/dispatches` with the body `{"ref":"main"}`. Add the headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json` and `X-GitHub-Api-Version: 2022-11-28`. A successful call returns HTTP 204.

  Outside forecast windows a run exits as idle within about a minute.

The forecast workflow preserves its cache, serializes publication, verifies existing forecast hashes and explicitly deploys the new publication commit. GitHub scheduling is best effort; runs may be delayed or disabled after repository inactivity. Check the workflow summary and the forecast's recorded cutoff. No paid service or secret is needed for cached sessions or the pinned mirror. Direct FastF1 downloads of new sessions now need a paid F1 TV subscription, with its credentials stored as repository secrets for CI; this project does not use that yet.

## Structure and contracts

`pipeline/` owns ingestion, features, models, evaluation and publication. `web/` owns the static application. `site-data/` is the public artifact bundle. Selected telemetry traces live outside `site.json`, one file per event under `site-data/telemetry/`, and the static build splits them into per-driver files that load on demand. `schemas/` is generated from Pydantic; TypeScript types are generated from those schemas. Do not hand-edit generated schemas or types.

```powershell
uv run f1forecast schema
pnpm --dir web generate:types
uv run f1forecast validate
```

See [PLAN.md](PLAN.md), [model method](docs/model-method.md), [data feasibility](docs/data-feasibility.md), [community dataset review](docs/dataset-research.md), and [operations](docs/operations.md). Code is MIT-licensed; provider data and bundled font assets retain their own terms. This is an unofficial project, not associated with Formula 1.
