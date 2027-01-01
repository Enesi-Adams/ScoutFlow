from __future__ import annotations

import os
import re
import secrets
from collections.abc import Iterable
from pathlib import Path
from typing import overload


class UtilityError(Exception):
    """Base exception for ScoutFlow utility failures."""


class EnvLoadError(UtilityError):
    """Raised when required environment variables cannot be loaded or validated."""


_DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
_DOTENV_LOADED_PATHS: set[Path] = set()


def _parse_dotenv_line(line: str, line_number: int, env_path: Path) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None

    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()

    if "=" not in stripped:
        raise EnvLoadError(f"Malformed entry in {env_path} at line {line_number}: missing '='")

    key, raw_value = stripped.split("=", 1)
    key = key.strip()
    if not key:
        raise EnvLoadError(f"Malformed entry in {env_path} at line {line_number}: empty key")

    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]

    return key, value


def load_dotenv_file(env_path: Path | str | None = None, *, override: bool = False) -> Path | None:
    """Load key-value pairs from a .env file into os.environ without external dependencies."""
    target = Path(env_path).resolve() if env_path is not None else _DEFAULT_ENV_PATH.resolve()

    if not target.exists():
        return None
    if not target.is_file():
        raise EnvLoadError(f"Expected a file at {target}, but found a non-file entry.")

    if target in _DOTENV_LOADED_PATHS and not override:
        return target

    try:
        content = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise EnvLoadError(f"Failed to read .env file at {target}: {exc}") from exc

    for idx, line in enumerate(content.splitlines(), start=1):
        parsed = _parse_dotenv_line(line, idx, target)
        if parsed is None:
            continue
        key, value = parsed
        if override or key not in os.environ:
            os.environ[key] = value

    _DOTENV_LOADED_PATHS.add(target)
    return target


@overload
def get_env_vars(
    names: str,
    *,
    required: bool = True,
    allow_empty: bool = False,
    defaults: dict[str, str] | None = None,
    env_file: Path | str | None = None,
    override_file: bool = False,
) -> str | None: ...


@overload
def get_env_vars(
    names: Iterable[str],
    *,
    required: bool = True,
    allow_empty: bool = False,
    defaults: dict[str, str] | None = None,
    env_file: Path | str | None = None,
    override_file: bool = False,
) -> dict[str, str | None]: ...


def get_env_vars(
    names: str | Iterable[str],
    *,
    required: bool = True,
    allow_empty: bool = False,
    defaults: dict[str, str] | None = None,
    env_file: Path | str | None = None,
    override_file: bool = False,
) -> str | None | dict[str, str | None]:
    """Dynamically fetch one environment variable name (returns str | None)
    or multiple names (returns dict[name, value | None]).
    """
    single_mode = isinstance(names, str)
    var_names = [names] if single_mode else list(names)

    if not var_names:
        raise EnvLoadError("At least one environment variable name must be provided.")

    cleaned_names: list[str] = []
    for name in var_names:
        if not isinstance(name, str) or not name.strip():
            raise EnvLoadError(f"Invalid environment variable name: {name!r}")
        cleaned_names.append(name.strip())

    load_dotenv_file(env_file, override=override_file)

    default_map = defaults or {}
    results: dict[str, str | None] = {}
    missing: list[str] = []

    for name in cleaned_names:
        if name in os.environ:
            value: str | None = os.environ[name]
        elif name in default_map:
            value = default_map[name]
        else:
            value = None

        if value is None or (not allow_empty and value.strip() == ""):
            if required:
                missing.append(name)
                continue
            value = None if value is None else ""

        results[name] = value

    if missing:
        raise EnvLoadError(f"Missing or empty environment variable(s): {', '.join(missing)}")

    if single_mode:
        return results[cleaned_names[0]]
    return results





def generate_unique_id(prefix: str, *, digits: int = 12) -> str:
    """Return '<prefix>-<unique_digits>' for labeling records before saving."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise UtilityError("Prefix must be a non-empty string.")
    if isinstance(digits, bool) or not isinstance(digits, int) or digits < 4 or digits > 32:
        raise UtilityError("digits must be an integer between 4 and 32.")

    cleaned_prefix = re.sub(r"\s+", "-", prefix.strip())
    upper_bound = 10**digits
    number = secrets.randbelow(upper_bound)
    return f"{cleaned_prefix}-{number:0{digits}d}"