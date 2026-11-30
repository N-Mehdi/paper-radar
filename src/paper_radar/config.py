"""Settings read from the environment. Values are never logged."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from paper_radar import __version__

REQUIRED_VARS = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "S3_ENDPOINT_URL",
    "S3_ACCESS_KEY",
    "S3_SECRET_KEY",
    "S3_BUCKET",
    "QDRANT_URL",
)

# ARXIV_CONTACT: only the OAI-PMH client. ENCODER_URL: only the daily index sync.
OPTIONAL_VARS = ("ARXIV_CONTACT", "ENCODER_URL")

PROJECT_URL = "https://github.com/N-Mehdi/paper-radar"


class MissingSettingError(RuntimeError):
    """Raised when required variables are absent or empty."""


@dataclass(frozen=True)
class Settings:
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    s3_endpoint_url: str
    s3_access_key: str
    s3_secret_key: str
    s3_bucket: str
    qdrant_url: str
    arxiv_contact: str
    encoder_url_value: str = ""

    def __repr__(self) -> str:
        # Secrets stay out of logs and tracebacks.
        return (
            "Settings("
            f"postgres={self.postgres_host}:{self.postgres_port}/{self.postgres_db}, "
            f"s3={self.s3_endpoint_url}/{self.s3_bucket}, "
            f"qdrant={self.qdrant_url}, encoder={self.encoder_url_value or None})"
        )

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def encoder_url(self) -> str:
        if self.encoder_url_value == "":
            raise MissingSettingError("missing environment variables: ENCODER_URL")
        return self.encoder_url_value

    @property
    def arxiv_user_agent(self) -> str:
        if self.arxiv_contact == "":
            raise MissingSettingError("missing environment variables: ARXIV_CONTACT")
        return f"paper-radar/{__version__} (+{PROJECT_URL}; mailto:{self.arxiv_contact})"


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build settings from a mapping, os.environ by default."""
    if environ is None:
        environ = os.environ

    missing = []
    values = {}
    for name in REQUIRED_VARS:
        value = environ.get(name, "").strip()
        if value == "":
            missing.append(name)
        else:
            values[name] = value
    if missing:
        raise MissingSettingError("missing environment variables: " + ", ".join(missing))

    for name in OPTIONAL_VARS:
        values[name] = environ.get(name, "").strip()

    port_text = values["POSTGRES_PORT"]
    if not port_text.isdigit():
        raise MissingSettingError("POSTGRES_PORT must be an integer")

    return Settings(
        postgres_host=values["POSTGRES_HOST"],
        postgres_port=int(port_text),
        postgres_db=values["POSTGRES_DB"],
        postgres_user=values["POSTGRES_USER"],
        postgres_password=values["POSTGRES_PASSWORD"],
        s3_endpoint_url=values["S3_ENDPOINT_URL"],
        s3_access_key=values["S3_ACCESS_KEY"],
        s3_secret_key=values["S3_SECRET_KEY"],
        s3_bucket=values["S3_BUCKET"],
        qdrant_url=values["QDRANT_URL"],
        arxiv_contact=values["ARXIV_CONTACT"],
        encoder_url_value=values["ENCODER_URL"],
    )
