"""Shared database schema contracts."""

from schema.message_table import (
    INSERT_SQL,
    MESSAGE_TABLE_COLUMNS,
    ensure_message_table,
    row_from_record,
    rows_from_dataframe,
    validate_insert_schema,
)

__all__ = [
    "INSERT_SQL",
    "MESSAGE_TABLE_COLUMNS",
    "ensure_message_table",
    "row_from_record",
    "rows_from_dataframe",
    "validate_insert_schema",
]
