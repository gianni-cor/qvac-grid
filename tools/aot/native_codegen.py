"""Common input and output checks for native kernel generators."""
import json
from pathlib import Path


def write(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def positive(value):
    if type(value) is not int or not 0 < value <= 2147483647:
        raise ValueError(f"expected a positive signed 32-bit integer, got {value!r}")
    return value


def read_spec(directory, name):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json"):
        raise ValueError(f"expected a JSON filename, got {name!r}")
    path = directory / name
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"spec outside {directory}: {name!r}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value
