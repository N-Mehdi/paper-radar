-- Metadata tables. Safe to run several times.

CREATE TABLE IF NOT EXISTS papers (
    arxiv_id             text        NOT NULL,
    version              integer     NOT NULL,
    title                text        NOT NULL,
    abstract             text        NOT NULL,
    authors              text,
    submitter            text,
    categories           text[]      NOT NULL,
    primary_category     text        NOT NULL,
    comments             text,
    journal_ref          text,
    doi                  text,
    report_no            text,
    license              text,
    first_submitted_at   timestamptz,
    version_submitted_at timestamptz,
    update_date          date,
    source               text        NOT NULL,
    ingested_at          timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (arxiv_id, version)
);

CREATE TABLE IF NOT EXISTS paper_versions (
    arxiv_id     text        NOT NULL,
    version      integer     NOT NULL,
    submitted_at timestamptz,
    source       text        NOT NULL,
    PRIMARY KEY (arxiv_id, version)
);

-- Staging tables are refilled by each load, then merged.
CREATE UNLOGGED TABLE IF NOT EXISTS staging_papers (LIKE papers INCLUDING DEFAULTS);
CREATE UNLOGGED TABLE IF NOT EXISTS staging_paper_versions (LIKE paper_versions);

CREATE INDEX IF NOT EXISTS papers_first_submitted_idx ON papers (first_submitted_at);
CREATE INDEX IF NOT EXISTS papers_primary_category_idx ON papers (primary_category);

CREATE OR REPLACE VIEW papers_latest AS
SELECT DISTINCT ON (arxiv_id) *
FROM papers
ORDER BY arxiv_id, version DESC;
