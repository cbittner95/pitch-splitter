"""Splits recordings into one sample per note: see README.md."""

from .cli import main
from .pipeline import process
from .settings import Settings
from .version import SCHEMA_VERSION, __version__

__all__ = ["SCHEMA_VERSION", "Settings", "__version__", "main", "process"]
