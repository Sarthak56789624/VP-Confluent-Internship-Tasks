"""Centralized logging configuration with secret redaction and cross-platform paths."""
import json
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

SECRET_PATTERNS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_-]+"), "sk-ant-***"),
    (re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{12,}"), "sk-***"),
    (re.compile(r"AIza[A-Za-z0-9_-]{20,}"), "AIza***"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:\s/]+:)[^@\s]+(@)"), r"\1***\2"),
    (re.compile(r"((?:AUTH_SECRET_KEY|API_KEY|PASSWORD)=)[^\s,;]+", re.IGNORECASE), r"\1***"),
]


class SecretRedactingFilter(logging.Filter):
    """Redact common API keys and bearer tokens from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            redacted = record.msg
            for pattern, replacement in SECRET_PATTERNS:
                redacted = pattern.sub(replacement, redacted)
            record.msg = redacted
        if record.args:
            new_args = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    val = arg
                    for pattern, replacement in SECRET_PATTERNS:
                        val = pattern.sub(replacement, val)
                    new_args.append(val)
                else:
                    new_args.append(arg)
            record.args = tuple(new_args)
        return True


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter for production log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    level: str = "INFO",
    log_format: str = "text",
    log_dir: Optional[Path] = None,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Configure root logging once with console and optional rotating file output."""
    root = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)

    # Clear existing handlers to avoid duplicate logs on reload/tests
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter: logging.Formatter
    if log_format == "json":
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    redact_filter = SecretRedactingFilter()

    console = logging.StreamHandler()
    console.setLevel(numeric_level)
    console.setFormatter(formatter)
    console.addFilter(redact_filter)
    root.addHandler(console)

    if log_dir and log_file:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redact_filter)
        root.addHandler(file_handler)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)

