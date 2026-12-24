"""
Settings (dataclasses) from plain data, for example from a JSON file or a web page.
"""

from dataclasses import fields


def build(kind, data, place):
    """An object of the dataclass `kind` with the given settings. Mistakes are explained as ValueError."""
    if not isinstance(data, dict):
        raise ValueError(f"{place} must be an object with settings")
    unknown = set(data) - {item.name for item in fields(kind)}
    if unknown:
        raise ValueError(f"Unknown settings in {place}: {', '.join(sorted(unknown))}")
    data = {name: tuple(value) if isinstance(value, list) else value for name, value in data.items()}
    try:
        return kind(**data)
    except TypeError as error:
        raise ValueError(f"Wrong settings in {place}: {error}") from None
