import re
from pathlib import Path

import pytest

from app import utilities
from app.utilities import (
    EnvLoadError,
    UtilityError,
    generate_unique_id,
    get_env_vars,
    load_dotenv_file,
)


@pytest.fixture(autouse=True)
def reset_dotenv_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    utilities._DOTENV_LOADED_PATHS.clear()
    for key in ("SCOUT_KEY_A", "SCOUT_KEY_B", "SCOUT_EMPTY", "SCOUT_EXPORTED"):
        monkeypatch.delenv(key, raising=False)


def test_single_var_from_os_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SCOUT_KEY_A", "secret-a")
    missing_env = tmp_path / "nonexistent.env"

    value = get_env_vars("SCOUT_KEY_A", env_file=missing_env)
    assert value == "secret-a"


def test_multiple_vars_from_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "SCOUT_KEY_A=val_a\n"
        'SCOUT_KEY_B="val_b"\n'
        "export SCOUT_EXPORTED='val_exp'\n",
        encoding="utf-8",
    )

    values = get_env_vars(["SCOUT_KEY_A", "SCOUT_KEY_B", "SCOUT_EXPORTED"], env_file=env_file)
    assert values == {
        "SCOUT_KEY_A": "val_a",
        "SCOUT_KEY_B": "val_b",
        "SCOUT_EXPORTED": "val_exp",
    }


def test_os_env_takes_precedence_over_dotenv_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SCOUT_KEY_A=from_file\n", encoding="utf-8")
    monkeypatch.setenv("SCOUT_KEY_A", "from_os")

    assert get_env_vars("SCOUT_KEY_A", env_file=env_file) == "from_os"


def test_override_file_replaces_os_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SCOUT_KEY_A=from_file\n", encoding="utf-8")
    monkeypatch.setenv("SCOUT_KEY_A", "from_os")

    value = get_env_vars("SCOUT_KEY_A", env_file=env_file, override_file=True)
    assert value == "from_file"


def test_missing_required_var_raises_env_load_error(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SCOUT_KEY_A=ok\n", encoding="utf-8")

    with pytest.raises(EnvLoadError) as exc_info:
        get_env_vars(["SCOUT_KEY_A", "SCOUT_KEY_B"], env_file=env_file)

    assert "SCOUT_KEY_B" in str(exc_info.value)


def test_empty_value_rejected_by_default_and_allowed_when_configured(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SCOUT_EMPTY=\n", encoding="utf-8")

    with pytest.raises(EnvLoadError):
        get_env_vars("SCOUT_EMPTY", env_file=env_file)

    assert get_env_vars("SCOUT_EMPTY", allow_empty=True, env_file=env_file) == ""


def test_optional_missing_var_uses_default_or_none(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    result = get_env_vars(
        ["SCOUT_KEY_A", "SCOUT_KEY_B"],
        required=False,
        defaults={"SCOUT_KEY_A": "fallback"},
        env_file=env_file,
    )
    assert result == {"SCOUT_KEY_A": "fallback", "SCOUT_KEY_B": None}


def test_malformed_dotenv_line_raises_env_load_error(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("INVALID_LINE_WITHOUT_EQUALS\n", encoding="utf-8")

    with pytest.raises(EnvLoadError) as exc_info:
        load_dotenv_file(env_file)

    assert "line 1" in str(exc_info.value)


def test_empty_names_list_raises_env_load_error() -> None:
    with pytest.raises(EnvLoadError):
        get_env_vars([])



def test_generate_unique_id_format_and_uniqueness() -> None:
    first = generate_unique_id("Reddit")
    second = generate_unique_id("Reddit")

    assert first.startswith("Reddit-")
    assert re.fullmatch(r"Reddit-\d{12}", first)
    assert first != second


def test_generate_unique_id_custom_digits_and_validation() -> None:
    prefixed = generate_unique_id("Geoapify", digits=6)
    assert re.fullmatch(r"Geoapify-\d{6}", prefixed)

    with pytest.raises(UtilityError):
        generate_unique_id("")

    with pytest.raises(UtilityError):
        generate_unique_id("Reddit", digits=2)