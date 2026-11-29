"""Row builders shared by unit tests."""

from datetime import UTC, date, datetime


def sample_row(arxiv_id="2611.00001"):
    when = datetime(2026, 11, 9, 18, 6, 6, tzinfo=UTC)
    return {
        "arxiv_id": arxiv_id,
        "version": 1,
        "versions": [{"version": 1, "submitted_at": when}],
        "title": "T",
        "abstract": "A",
        "authors": "X",
        "submitter": "X",
        "categories": ["cs.CL"],
        "primary_category": "cs.CL",
        "comments": None,
        "journal_ref": None,
        "doi": None,
        "report_no": None,
        "license": None,
        "first_submitted_at": when,
        "version_submitted_at": when,
        "update_date": date(2026, 11, 25),
        "datestamp": date(2026, 11, 25),
        "deleted": False,
        "source": "oai",
    }
