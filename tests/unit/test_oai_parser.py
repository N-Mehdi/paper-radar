from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from paper_radar.ingest.oai_errors import OaiProtocolError
from paper_radar.ingest.oai_parser import parse_page

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "oai" / "list_records_page.xml"


@pytest.fixture(scope="module")
def page():
    return parse_page(FIXTURE.read_text(encoding="utf-8"))


def by_id(page):
    found = {}
    for record in page.records:
        found[record["arxiv_id"]] = record
    return found


def test_records_and_token(page):
    assert len(page.records) == 3
    assert page.resumption_token == "verb%3DListRecords%26skip%3D3"


def test_versions_are_sorted_and_dated(page):
    record = by_id(page)["2611.00001"]
    assert record["version"] == 2
    assert record["first_submitted_at"] == datetime(2026, 11, 9, 18, 6, 6, tzinfo=UTC)
    assert record["version_submitted_at"] == datetime(2026, 11, 24, 7, 18, 14, tzinfo=UTC)
    versions = []
    for item in record["versions"]:
        versions.append(item["version"])
    assert versions == [1, 2]


def test_text_fields_are_cleaned(page):
    record = by_id(page)["2611.00001"]
    assert record["title"] == 'A synthetic title over two lines with $\\alpha$ and \\"quotes\\"'
    assert record["abstract"] == "A synthetic abstract. It spans lines."
    assert record["doi"] is None
    assert record["categories"] == ["cs.CL", "cs.LG"]
    assert record["primary_category"] == "cs.CL"
    assert record["source"] == "oai"


def test_datestamp_is_update_date(page):
    record = by_id(page)["hep-th/9901001"]
    assert record["datestamp"] == date(2026, 11, 25)
    assert record["update_date"] == date(2026, 11, 25)
    assert record["journal_ref"] == "J. Synth. 1 (1999) 1"
    assert record["comments"] is None


def test_deleted_record(page):
    record = by_id(page)["2611.00002"]
    assert record["deleted"] is True
    assert record["title"] is None
    assert record["versions"] == []


def test_no_records_match_is_an_empty_page():
    xml = (
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
        '<error code="noRecordsMatch">empty</error></OAI-PMH>'
    )
    page = parse_page(xml)
    assert page.records == []
    assert page.resumption_token is None


def test_other_oai_errors_raise():
    xml = (
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
        '<error code="badResumptionToken">expired</error></OAI-PMH>'
    )
    with pytest.raises(OaiProtocolError):
        parse_page(xml)


def test_entities_are_refused():
    xml = (
        '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "boom">]>'
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">&a;</OAI-PMH>'
    )
    with pytest.raises(OaiProtocolError):
        parse_page(xml)
