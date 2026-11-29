"""Parse arXivRaw ListRecords pages into rows shaped like the snapshot table."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from xml.etree.ElementTree import Element

from defusedxml import ElementTree

from paper_radar.ingest.oai_errors import OaiProtocolError

OAI_NS = "{http://www.openarchives.org/OAI/2.0/}"
RAW_NS = "{http://arxiv.org/OAI/arXivRaw/}"
ID_PREFIX = "oai:arXiv.org:"
NO_RECORDS = "noRecordsMatch"

# Same whitespace set as Java regex \s used by the Spark snapshot load.
_SPACES = re.compile(r"[ \t\n\x0b\f\r]+")
_VERSION = re.compile(r"^v(\d+)$")


@dataclass
class OaiPage:
    records: list[dict[str, Any]] = field(default_factory=list)
    resumption_token: str | None = None


def clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return _SPACES.sub(" ", value).strip(" ")


def empty_to_none(value: str | None) -> str | None:
    cleaned = clean_text(value)
    if cleaned == "":
        return None
    return cleaned


def parse_created(value: str | None) -> datetime | None:
    if value is None or value.strip() == "":
        return None
    try:
        return parsedate_to_datetime(value.strip())
    except (TypeError, ValueError):
        return None


def _text(parent: Element, tag: str) -> str | None:
    child = parent.find(RAW_NS + tag)
    if child is None:
        return None
    return child.text


def _versions(raw: Element) -> list[dict[str, Any]]:
    found = []
    for element in raw.findall(RAW_NS + "version"):
        match = _VERSION.match(element.get("version", ""))
        if match is None:
            continue
        found.append(
            {
                "version": int(match.group(1)),
                "submitted_at": parse_created(_text(element, "date")),
            }
        )
    found.sort(key=lambda item: item["version"])
    return found


def _empty_row(arxiv_id: str, datestamp: date) -> dict[str, Any]:
    return {
        "arxiv_id": arxiv_id,
        "version": None,
        "versions": [],
        "title": None,
        "abstract": None,
        "authors": None,
        "submitter": None,
        "categories": [],
        "primary_category": None,
        "comments": None,
        "journal_ref": None,
        "doi": None,
        "report_no": None,
        "license": None,
        "first_submitted_at": None,
        "version_submitted_at": None,
        "update_date": datestamp,
        "datestamp": datestamp,
        "deleted": False,
        "source": "oai",
    }


def parse_record(record: Element) -> dict[str, Any]:
    header = record.find(OAI_NS + "header")
    if header is None:
        raise OaiProtocolError("record without header")
    identifier = clean_text(header.findtext(OAI_NS + "identifier"))
    arxiv_id = identifier.removeprefix(ID_PREFIX)
    stamp_text = clean_text(header.findtext(OAI_NS + "datestamp"))
    try:
        datestamp = date.fromisoformat(stamp_text)
    except ValueError as exc:
        raise OaiProtocolError(f"bad datestamp {stamp_text!r} for {arxiv_id}") from exc

    row = _empty_row(arxiv_id, datestamp)
    if header.get("status") == "deleted":
        row["deleted"] = True
        return row

    raw = record.find(OAI_NS + "metadata/" + RAW_NS + "arXivRaw")
    if raw is None:
        raise OaiProtocolError(f"record {arxiv_id} has no arXivRaw metadata")

    versions = _versions(raw)
    categories_text = clean_text(_text(raw, "categories"))
    categories = []
    if categories_text != "":
        categories = _SPACES.split(categories_text)

    row["versions"] = versions
    if versions:
        row["version"] = versions[-1]["version"]
        row["version_submitted_at"] = versions[-1]["submitted_at"]
        row["first_submitted_at"] = versions[0]["submitted_at"]
    row["title"] = clean_text(_text(raw, "title"))
    row["abstract"] = clean_text(_text(raw, "abstract"))
    row["authors"] = empty_to_none(_text(raw, "authors"))
    row["submitter"] = empty_to_none(_text(raw, "submitter"))
    row["categories"] = categories
    if categories:
        row["primary_category"] = categories[0]
    row["comments"] = empty_to_none(_text(raw, "comments"))
    row["journal_ref"] = empty_to_none(_text(raw, "journal-ref"))
    row["doi"] = empty_to_none(_text(raw, "doi"))
    row["report_no"] = empty_to_none(_text(raw, "report-no"))
    row["license"] = empty_to_none(_text(raw, "license"))
    return row


def parse_page(xml_text: str) -> OaiPage:
    try:
        root = ElementTree.fromstring(xml_text.encode("utf-8"))
    except (ElementTree.ParseError, ValueError) as exc:
        raise OaiProtocolError(f"unreadable OAI-PMH response: {exc}") from exc

    error = root.find(OAI_NS + "error")
    if error is not None:
        code = error.get("code", "")
        if code == NO_RECORDS:
            return OaiPage()
        raise OaiProtocolError(f"OAI-PMH error {code}: {clean_text(error.text)}")

    page = OaiPage()
    list_records = root.find(OAI_NS + "ListRecords")
    if list_records is None:
        raise OaiProtocolError("response has neither ListRecords nor error")
    for record in list_records.findall(OAI_NS + "record"):
        page.records.append(parse_record(record))

    token = list_records.find(OAI_NS + "resumptionToken")
    if token is not None and clean_text(token.text) != "":
        page.resumption_token = clean_text(token.text)
    return page
