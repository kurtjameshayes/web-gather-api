"""Config gates for compliance auth and adaptive feedback.

These tests load ComplianceConfig from an isolated file and environment.
They pin the secure-by-default auth switch and the adaptive-feedback
environment parsers, then check that the loaded config is what
authorize_request actually enforces.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from compliance_config import load_config
from security import AuthorizationError, authorize_request


_CLEARED_ENV = (
    "COMPLIANCE_API_KEY",
    "API_KEY",
    "COMPLIANCE_AUTH_REQUIRED",
    "ADAPTIVE_FEEDBACK_ENABLED",
    "ADAPTIVE_FEEDBACK_MAX_ITEMS",
    "COMPLIANCE_ALLOWED_ROLES",
)


def _load(monkeypatch, tmp_path, env=None, file_body=None):
    for key in _CLEARED_ENV:
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    if file_body is None:
        path = tmp_path / "missing-compliance-config.json"
    else:
        path = tmp_path / "compliance-config.json"
        path.write_text(file_body, encoding="utf-8")
    monkeypatch.setenv("COMPLIANCE_CONFIG_PATH", str(path))
    return load_config()


def _request(**headers):
    return SimpleNamespace(headers=headers)


def _rejects(config, status, message, **headers):
    with pytest.raises(AuthorizationError) as exc:
        authorize_request(config, _request(**headers))
    assert exc.value.status_code == status
    assert exc.value.message == message


def test_no_key_leaves_compliance_auth_off(monkeypatch, tmp_path) -> None:
    config = _load(monkeypatch, tmp_path)
    assert config.auth_required is False
    assert config.api_key == ""
    assert config.allowed_roles == ["admin", "compliance"]
    assert config.default_role_header == "x-role"
    authorize_request(config, _request())


def test_compliance_api_key_enables_auth_over_a_file_flag(monkeypatch, tmp_path) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": "env-key"},
        file_body=json.dumps({"auth_required": False, "api_key": "file-key"}),
    )
    assert config.api_key == "env-key"
    assert config.auth_required is True
    assert config.default_role_header == "x-role"

    _rejects(config, 401, "Missing API key.")
    _rejects(config, 401, "Missing API key.", **{"x-api-key": "   "})
    _rejects(config, 403, "Invalid API key.", **{"x-api-key": "file-key"})
    _rejects(config, 403, "Insufficient role.", **{"x-api-key": "env-key"})
    _rejects(
        config,
        403,
        "Insufficient role.",
        **{"x-api-key": "env-key", "x-user-role": "admin"},
    )
    _rejects(
        config,
        403,
        "Insufficient role.",
        **{"x-api-key": "env-key", "x-role": "viewer"},
    )
    authorize_request(config, _request(**{"x-api-key": "env-key", "x-role": "admin"}))
    authorize_request(
        config, _request(**{"x-api-key": "  env-key  ", "x-role": "  Compliance  "})
    )


def test_zero_key_is_a_real_key(monkeypatch, tmp_path) -> None:
    config = _load(monkeypatch, tmp_path, env={"COMPLIANCE_API_KEY": "0"})
    assert config.api_key == "0"
    assert config.auth_required is True
    _rejects(config, 403, "Invalid API key.", **{"x-api-key": "00"})
    authorize_request(config, _request(**{"x-api-key": "0", "x-role": "compliance"}))


def test_padded_compliance_api_key_is_not_stripped_and_locks_callers_out(
    monkeypatch, tmp_path
) -> None:
    config = _load(monkeypatch, tmp_path, env={"COMPLIANCE_API_KEY": "  secret  "})
    assert config.api_key == "  secret  "
    assert config.auth_required is True
    _rejects(config, 403, "Invalid API key.", **{"x-api-key": "secret"})
    _rejects(config, 403, "Invalid API key.", **{"x-api-key": "  secret  "})


def test_generic_api_key_is_the_fallback(monkeypatch, tmp_path) -> None:
    from_generic = _load(
        monkeypatch,
        tmp_path,
        env={"API_KEY": "generic-key"},
        file_body=json.dumps({"api_key": "file-key", "auth_required": False}),
    )
    assert from_generic.api_key == "generic-key"
    assert from_generic.auth_required is True
    authorize_request(
        from_generic, _request(**{"x-api-key": "generic-key", "x-role": "admin"})
    )
    _rejects(
        from_generic, 403, "Invalid API key.", **{"x-api-key": "file-key", "x-role": "admin"}
    )

    both = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": "env-key", "API_KEY": "generic-key"},
    )
    assert both.api_key == "env-key"
    assert both.auth_required is True


def test_empty_compliance_api_key_falls_through_but_empty_api_key_clears(
    monkeypatch, tmp_path
) -> None:
    file_body = json.dumps({"api_key": "file-key", "auth_required": False})
    fell_through = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": ""},
        file_body=file_body,
    )
    assert fell_through.api_key == "file-key"
    assert fell_through.auth_required is True
    authorize_request(
        fell_through, _request(**{"x-api-key": "file-key", "x-role": "admin"})
    )

    cleared = _load(
        monkeypatch,
        tmp_path,
        env={"API_KEY": ""},
        file_body=json.dumps({"api_key": "file-key", "auth_required": True}),
    )
    assert cleared.api_key == ""
    assert cleared.auth_required is True
    _rejects(cleared, 401, "Missing API key.")
    authorize_request(cleared, _request(**{"x-api-key": "anything", "x-role": "admin"}))

    cleared_and_off = _load(
        monkeypatch,
        tmp_path,
        env={"API_KEY": ""},
        file_body=file_body,
    )
    assert cleared_and_off.api_key == ""
    assert cleared_and_off.auth_required is False
    authorize_request(cleared_and_off, _request())


def test_file_key_enables_auth_when_the_file_flag_is_false(monkeypatch, tmp_path) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        file_body=json.dumps({"api_key": "file-key", "auth_required": False}),
    )
    assert config.api_key == "file-key"
    assert config.auth_required is True
    _rejects(config, 401, "Missing API key.")
    authorize_request(config, _request(**{"x-api-key": "file-key", "x-role": "admin"}))


@pytest.mark.parametrize(
    "raw",
    ["false", "False", "0", "off", "no", "n", "enabled", "", "   "],
)
def test_explicit_auth_required_false_keeps_a_key_from_turning_auth_on(
    monkeypatch, tmp_path, raw
) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": "env-key", "COMPLIANCE_AUTH_REQUIRED": raw},
        file_body=json.dumps({"auth_required": True}),
    )
    assert config.api_key == "env-key"
    assert config.auth_required is False
    authorize_request(config, _request())


@pytest.mark.parametrize("raw", ["true", "YES", "1", "y", "on", "  On  "])
def test_explicit_auth_required_true_without_a_key(monkeypatch, tmp_path, raw) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_AUTH_REQUIRED": raw},
        file_body=json.dumps({"auth_required": False, "api_key": ""}),
    )
    assert config.api_key == ""
    assert config.auth_required is True
    _rejects(config, 401, "Missing API key.")
    authorize_request(config, _request(**{"x-api-key": "any-value", "x-role": "admin"}))


@pytest.mark.parametrize("file_body", ["", "   ", "{", "not-json"])
def test_unreadable_config_file_is_ignored(monkeypatch, tmp_path, file_body) -> None:
    config = _load(monkeypatch, tmp_path, file_body=file_body)
    assert config.auth_required is False
    assert config.api_key == ""
    assert config.adaptive_feedback_enabled is True
    assert config.adaptive_feedback_max_items == 5

    with_key = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": "env-key"},
        file_body=file_body,
    )
    assert with_key.api_key == "env-key"
    assert with_key.auth_required is True


def test_allowed_roles_env_replaces_the_default_gate(monkeypatch, tmp_path) -> None:
    blank = _load(monkeypatch, tmp_path, env={"COMPLIANCE_ALLOWED_ROLES": ""})
    assert blank.allowed_roles == ["admin", "compliance"]

    parsed = _load(
        monkeypatch,
        tmp_path,
        env={
            "COMPLIANCE_API_KEY": "env-key",
            "COMPLIANCE_ALLOWED_ROLES": " Admin, ,compliance ",
        },
    )
    assert parsed.allowed_roles == ["Admin", "compliance"]
    assert parsed.auth_required is True
    authorize_request(parsed, _request(**{"x-api-key": "env-key", "x-role": "admin"}))
    _rejects(
        parsed,
        403,
        "Insufficient role.",
        **{"x-api-key": "env-key", "x-role": "viewer"},
    )

    disabled = _load(
        monkeypatch,
        tmp_path,
        env={"COMPLIANCE_API_KEY": "env-key", "COMPLIANCE_ALLOWED_ROLES": ",,"},
    )
    assert disabled.allowed_roles == []
    assert disabled.auth_required is True
    _rejects(disabled, 401, "Missing API key.")
    _rejects(disabled, 403, "Invalid API key.", **{"x-api-key": "nope"})
    authorize_request(disabled, _request(**{"x-api-key": "env-key", "x-role": "viewer"}))
    authorize_request(disabled, _request(**{"x-api-key": "env-key"}))


def test_adaptive_feedback_defaults_and_file_values(monkeypatch, tmp_path) -> None:
    defaults = _load(monkeypatch, tmp_path)
    assert defaults.adaptive_feedback_enabled is True
    assert defaults.adaptive_feedback_max_items == 5
    assert defaults.adaptive_feedback_collection == "adaptive_feedback"
    assert defaults.adaptive_feedback_log_collection == "adaptive_feedback_log"
    assert defaults.adaptive_critic_prompt_path == "prompts/adaptive_critic.yaml"

    from_file = _load(
        monkeypatch,
        tmp_path,
        file_body=json.dumps(
            {"adaptive_feedback_enabled": False, "adaptive_feedback_max_items": 2}
        ),
    )
    assert from_file.adaptive_feedback_enabled is False
    assert from_file.adaptive_feedback_max_items == 2

    uncoerced = _load(
        monkeypatch,
        tmp_path,
        file_body=json.dumps(
            {
                "adaptive_feedback_enabled": "false",
                "adaptive_feedback_max_items": "5",
            }
        ),
    )
    assert uncoerced.adaptive_feedback_enabled == "false"
    assert uncoerced.adaptive_feedback_enabled
    assert uncoerced.adaptive_feedback_max_items == "5"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("false", False),
        ("0", False),
        ("off", False),
        ("no", False),
        ("", False),
        ("   ", False),
        ("enabled", False),
        ("true", True),
        ("YES", True),
        ("1", True),
        ("y", True),
        ("on", True),
        ("  On  ", True),
    ],
)
def test_adaptive_feedback_enabled_env_overrides_the_file(
    monkeypatch, tmp_path, raw, expected
) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        env={"ADAPTIVE_FEEDBACK_ENABLED": raw},
        file_body=json.dumps({"adaptive_feedback_enabled": True}),
    )
    assert config.adaptive_feedback_enabled is expected

    from_false = _load(
        monkeypatch,
        tmp_path,
        env={"ADAPTIVE_FEEDBACK_ENABLED": raw},
        file_body=json.dumps({"adaptive_feedback_enabled": False}),
    )
    assert from_false.adaptive_feedback_enabled is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("9", 9),
        (" 8 ", 8),
        ("0", 0),
        ("-3", -3),
        ("+4", 4),
        ("5.9", 2),
        ("", 2),
        ("nope", 2),
    ],
)
def test_adaptive_feedback_max_items_invalid_values_keep_the_file(
    monkeypatch, tmp_path, raw, expected
) -> None:
    config = _load(
        monkeypatch,
        tmp_path,
        env={"ADAPTIVE_FEEDBACK_MAX_ITEMS": raw},
        file_body=json.dumps({"adaptive_feedback_max_items": 2}),
    )
    assert config.adaptive_feedback_max_items == expected


def test_adaptive_feedback_max_items_invalid_env_uses_default_without_a_file(
    monkeypatch, tmp_path
) -> None:
    config = _load(monkeypatch, tmp_path, env={"ADAPTIVE_FEEDBACK_MAX_ITEMS": "5.9"})
    assert config.adaptive_feedback_max_items == 5
    unset = _load(
        monkeypatch,
        tmp_path,
        env={"ADAPTIVE_FEEDBACK_ENABLED": "false"},
        file_body=json.dumps({"adaptive_feedback_enabled": True, "adaptive_feedback_max_items": 7}),
    )
    assert unset.adaptive_feedback_enabled is False
    assert unset.adaptive_feedback_max_items == 7
