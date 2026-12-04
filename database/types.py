"""Cross-dialect SQLAlchemy types supporting pgvector on PostgreSQL and JSON on SQLite."""
from __future__ import annotations

import json
from typing import Any, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import Text
from sqlalchemy.types import TypeDecorator


class FlexibleVector(TypeDecorator):
    """Stores dense embeddings as pgvector Vector on PostgreSQL and JSON float arrays on SQLite."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: Optional[int] = None) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value: Optional[list[float]], dialect) -> Any:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value
        return json.dumps(value)

    def process_result_value(self, value: Any, dialect) -> Optional[list[float]]:
        if value is None:
            return None
        if isinstance(value, str):
            return [float(x) for x in json.loads(value)]
        return [float(x) for x in value]

