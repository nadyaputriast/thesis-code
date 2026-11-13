"""Configuration validation (app/config.py)."""

import pytest

from app import config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "APP_NAME",
        "APP_VERSION",
        "ENVIRONMENT",
        "CORS_ORIGINS",
        "SESSION_TIMEOUT_MINUTES",
        "JWT_SECRET_KEY",
        "JWT_EXPIRE_HOURS",
        "MAX_UPLOAD_MB",
        "MAX_UPLOAD_ROWS",
        "UPLOAD_STAGING_TTL_MINUTES",
        "UPLOAD_STAGING_MAX_ENTRIES",
        "CLUSTERING_K_MIN",
        "CLUSTERING_K_MAX",
        "CLUSTERING_N_INIT",
        "CLUSTERING_PARALLEL_MODELS",
        "SILHOUETTE_SAMPLE_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 40)


def test_defaults_are_usable_in_development():
    settings = config.Settings()
    assert settings.APP_NAME == "thesis-dss-backend"
    assert settings.ENVIRONMENT == "development"
    assert settings.CORS_ORIGINS == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    assert settings.CLUSTERING_K_MIN == 3
    assert settings.CLUSTERING_K_MAX == 10
    assert settings.CLUSTERING_PARALLEL_MODELS is True
    assert settings.SILHOUETTE_SAMPLE_SIZE == 10000


def test_dev_looking_markers_are_not_allowed_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 40)
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com,http://localhost:5173")
    with pytest.raises(RuntimeError, match="development-looking origin"):
        config.Settings()


def test_production_requires_https_origins(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 40)
    monkeypatch.setenv("CORS_ORIGINS", "http://app.example.com")
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        config.Settings()


def test_valid_production_configuration_is_accepted(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 40)
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com")
    settings = config.Settings()
    assert settings.ENVIRONMENT == "production"
    assert settings.CORS_ORIGINS == ["https://app.example.com"]


def test_missing_jwt_secret_is_fatal(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY")
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY is not set"):
        config.Settings()


def test_short_or_placeholder_secret_is_rejected_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("JWT_SECRET_KEY", "short")
    with pytest.raises(RuntimeError, match="32 chars"):
        config.Settings()

    monkeypatch.setenv("JWT_SECRET_KEY", "change-me-" + "z" * 40)
    with pytest.raises(RuntimeError, match="change-me"):
        config.Settings()


def test_invalid_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "qa")
    with pytest.raises(RuntimeError, match="is not valid"):
        config.Settings()


def test_empty_cors_is_rejected(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", " , ")
    with pytest.raises(RuntimeError, match="CORS_ORIGINS is empty"):
        config.Settings()


def test_numeric_and_boolean_overrides(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "12")
    monkeypatch.setenv("CLUSTERING_PARALLEL_MODELS", "no")
    monkeypatch.setenv("SILHOUETTE_SAMPLE_SIZE", "0")
    monkeypatch.setenv("SESSION_TIMEOUT_MINUTES", "5")
    settings = config.Settings()
    assert settings.MAX_UPLOAD_MB == 12
    assert settings.CLUSTERING_PARALLEL_MODELS is False
    assert settings.SILHOUETTE_SAMPLE_SIZE == 0
    assert settings.SESSION_TIMEOUT_MINUTES == 5


def test_get_cors_origins_strips_and_drops_empties(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", " https://a.example.com ,, https://b.example.com ")
    assert config._get_cors_origins() == [
        "https://a.example.com",
        "https://b.example.com",
    ]
