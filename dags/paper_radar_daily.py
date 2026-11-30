"""Daily arXiv OAI-PMH harvest: harvest -> quality checks -> PostgreSQL -> Qdrant -> checks.

Each run handles one UTC datestamp, the start of its data interval, and writes only
arxiv/daily/date=YYYY-MM-DD/. Catchup is on, so days missed while the machine was off
are harvested one after the other when it comes back. index_qdrant applies every papers
change since the collection's synced_until, so it also catches up after a failed run.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from airflow.sdk import CronDataIntervalTimetable, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

from paper_radar.config import MissingSettingError, Settings, load_settings
from paper_radar.ingest.oai_errors import OaiForbiddenError
from paper_radar.pipeline import daily
from paper_radar.pipeline.daily import IndexCheckError, IndexStateError
from paper_radar.quality.checks import QualityError

# Last update_date of the snapshot (Kaggle version 2026-11-21): one day of overlap, merged
# idempotently.
START = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)


def interval_day() -> date:
    return get_current_context()["data_interval_start"].date()


def settings_or_fail(need_contact: bool = False, need_encoder: bool = False) -> Settings:
    """Missing configuration fails the task at once: a retry would not change it."""
    try:
        settings = load_settings()
        if need_contact:
            _ = settings.arxiv_user_agent
        if need_encoder:
            _ = settings.encoder_url
    except MissingSettingError as exc:
        raise AirflowFailException(f"configuration error: {exc}") from exc
    return settings


@dag(
    dag_id="paper_radar_daily",
    # Interval [D 08:00, D+1 08:00) UTC, run at D+1 08:00: day D is complete by then.
    # A plain cron string would be a trigger timetable without a real interval.
    schedule=CronDataIntervalTimetable("0 8 * * *", timezone="UTC"),
    start_date=START,
    catchup=True,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={"retries": 0},
    tags=["paper-radar"],
)
def paper_radar_daily():
    @task(retries=2, retry_delay=timedelta(minutes=30), execution_timeout=timedelta(hours=3))
    def harvest() -> dict:
        settings = settings_or_fail(need_contact=True)
        try:
            return daily.harvest_day(settings, interval_day())
        except OaiForbiddenError as exc:
            # 403: no Airflow retry either.
            raise AirflowFailException(str(exc)) from exc

    @task(execution_timeout=timedelta(minutes=30))
    def quality_checks(harvested: dict) -> dict:
        try:
            results = daily.check_day(settings_or_fail(), date.fromisoformat(harvested["day"]))
        except QualityError as exc:
            raise AirflowFailException(str(exc)) from exc
        summary = {}
        for result in results:
            summary[result.name] = result.detail
        return summary

    @task(retries=1, retry_delay=timedelta(minutes=5), execution_timeout=timedelta(minutes=30))
    def load_postgres(harvested: dict, checks: dict) -> dict:
        return daily.load_day(settings_or_fail(), date.fromisoformat(harvested["day"]))

    @task(retries=1, retry_delay=timedelta(minutes=10), execution_timeout=timedelta(hours=3))
    def index_qdrant(loaded: dict) -> dict:
        try:
            return daily.index_day(settings_or_fail(need_encoder=True))
        except IndexStateError as exc:
            # Model, text code or BM25 settings differ: a retry would not change it.
            raise AirflowFailException(f"index state: {exc}") from exc

    @task(execution_timeout=timedelta(minutes=30))
    def check_index(indexed: dict) -> dict:
        settings = settings_or_fail(need_encoder=True)
        try:
            return daily.check_index_day(settings, interval_day())
        except (IndexStateError, IndexCheckError) as exc:
            raise AirflowFailException(f"index check: {exc}") from exc

    harvested = harvest()
    loaded = load_postgres(harvested, quality_checks(harvested))
    check_index(index_qdrant(loaded))


paper_radar_daily()
