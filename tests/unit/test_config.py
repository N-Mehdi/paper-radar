import pytest

from paper_radar.config import (
    OPTIONAL_VARS,
    REQUIRED_VARS,
    MissingSettingError,
    load_settings,
)


def full_env():
    env = {}
    for name in REQUIRED_VARS + OPTIONAL_VARS:
        env[name] = "value-" + name.lower()
    env["POSTGRES_PORT"] = "5432"
    env["POSTGRES_PASSWORD"] = "pg-secret-value"
    env["S3_SECRET_KEY"] = "s3-secret-value"
    env["ARXIV_CONTACT"] = "someone@example.org"
    return env


def test_load_settings_reads_all_values():
    settings = load_settings(full_env())
    assert settings.postgres_port == 5432
    assert settings.s3_bucket == "value-s3_bucket"
    assert settings.qdrant_url == "value-qdrant_url"


def test_missing_and_empty_vars_are_listed():
    env = full_env()
    del env["QDRANT_URL"]
    env["S3_BUCKET"] = "   "
    with pytest.raises(MissingSettingError) as excinfo:
        load_settings(env)
    message = str(excinfo.value)
    assert "QDRANT_URL" in message
    assert "S3_BUCKET" in message
    assert "POSTGRES_DB" not in message


def test_invalid_port_is_rejected():
    env = full_env()
    env["POSTGRES_PORT"] = "not-a-port"
    with pytest.raises(MissingSettingError):
        load_settings(env)


def test_repr_hides_secrets():
    text = repr(load_settings(full_env()))
    assert "pg-secret-value" not in text
    assert "s3-secret-value" not in text


def test_user_agent_has_contact_and_project():
    agent = load_settings(full_env()).arxiv_user_agent
    assert agent.startswith("paper-radar/")
    assert "mailto:someone@example.org" in agent
    assert "github.com/N-Mehdi/paper-radar" in agent


def test_contact_is_optional_until_user_agent_is_needed():
    env = full_env()
    del env["ARXIV_CONTACT"]
    settings = load_settings(env)
    with pytest.raises(MissingSettingError):
        _ = settings.arxiv_user_agent
