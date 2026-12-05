import pytest

from nvda.config import ConfigError, load_settings

BASE = {"ROLL_NO": "23I-0652", "DATA_MODE": "offline"}


@pytest.fixture
def env(monkeypatch):
    for k in ("ROLL_NO", "DATA_MODE", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID",
              "POLL_SECONDS", "BARS_LIMIT", "DRIFT_ALPHA"):
        monkeypatch.delenv(k, raising=False)

    def apply(**kw):
        for k, v in {**BASE, **kw}.items():
            monkeypatch.setenv(k, v)
        return load_settings()
    return apply


def test_offline_starts_without_central_credentials(env):
    s = env()
    assert s.data_mode == "offline" and not s.is_replay
    assert s.missing_replay_settings() == ["MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"]


def test_roll_number_kept_as_string_with_leading_zeros(env):
    assert env(ROLL_NO="0012").roll_no == "0012"


def test_roll_number_required(env, monkeypatch):
    with pytest.raises(ConfigError):
        env(ROLL_NO="")


def test_replay_reports_missing_credentials(env):
    s = env(DATA_MODE="replay", MARKET_API_URL="https://x.example")
    assert s.missing_replay_settings() == ["MARKET_API_TOKEN", "SESSION_ID"]


@pytest.mark.parametrize("limit", ["0", "1501", "abc"])
def test_bars_limit_bounds(env, limit):
    with pytest.raises(ConfigError):
        env(BARS_LIMIT=limit)


def test_base_url_must_not_include_v1(env):
    with pytest.raises(ConfigError):
        env(MARKET_API_URL="https://x.example/v1")


def test_token_not_in_repr(env):
    s = env(DATA_MODE="replay", MARKET_API_TOKEN="super-secret")
    assert "super-secret" not in repr(s)


def test_invalid_mode_rejected(env):
    with pytest.raises(ConfigError):
        env(DATA_MODE="live")
