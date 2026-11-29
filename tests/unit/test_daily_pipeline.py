from datetime import date

from paper_radar.config import REQUIRED_VARS, load_settings
from paper_radar.ingest.oai_parser import OaiPage
from paper_radar.pipeline import daily
from paper_radar.storage import postgres
from tests.unit.rows import sample_row
from tests.unit.test_daily_storage import FakeS3

DAY = date(2026, 11, 25)


def settings():
    env = {"ARXIV_CONTACT": "someone@example.org"}
    for name in REQUIRED_VARS:
        env[name] = "x"
    env["POSTGRES_PORT"] = "5432"
    return load_settings(env)


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.requests_sent = 0
        self.days = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def list_records(self, day):
        self.days.append(day)
        for page in self.pages:
            self.requests_sent += 1
            yield page


def test_harvest_collects_all_pages_into_one_day_object():
    first = OaiPage(records=[sample_row("2611.00001")], resumption_token="t")
    second = OaiPage(records=[sample_row("2611.00002")], resumption_token=None)
    client = FakeClient([first, second])
    s3 = FakeS3()
    result = daily.harvest_day(settings(), DAY, client_factory=lambda _: client, s3=s3)
    assert client.days == [DAY]
    assert result["records"] == 2
    assert result["pages"] == 2
    assert s3.puts == ["arxiv/daily/date=2026-11-25/records.parquet"]


def test_staging_rows_skip_deleted_and_expand_versions():
    live = sample_row("2611.00001")
    gone = sample_row("2611.00002")
    gone["deleted"] = True
    papers, versions, deletions = daily.staging_rows([live, gone])
    assert deletions == [("2611.00002", date(2026, 11, 25))]
    assert len(papers) == 1
    assert len(papers[0]) == len(postgres.PAPER_COLUMNS)
    assert versions == [("2611.00001", 1, live["versions"][0]["submitted_at"], "oai")]
