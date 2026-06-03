from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from data_extraction.data_normalization import normalize_emails
from data_extraction.folder_extraction import (
    DEFAULT_ALLOWED_TOP_FOLDERS,
    is_flat_numbered_mailbox,
    process_maildir,
)

logger = logging.getLogger(__name__)

@dataclass
class PipelinePaths:
    output_dir: Path
    maildir: Path
    master_jsonl: Path
    dedup_report: Path
    deduped_jsonl: Path
    normalized_csv: Path
    normalized_json: Path
    run_summary: Path
    zip_extract_dir: Optional[Path] = None

    def managed_outputs(self) -> list[Path]:
        """Files removed or overwritten at the start of each run."""
        return [
            self.master_jsonl,
            self.dedup_report,
            self.deduped_jsonl,
            self.normalized_csv,
            self.normalized_json,
            self.run_summary,
        ]


@dataclass
class PipelineConfig:
    """Configuration for a full extraction + normalization run."""

    input_folder: Optional[str] = None
    zip_file: Optional[str] = None
    output_dir: Optional[str] = None
    run_dedup: bool = True
    detect_near_duplicates: bool = False
    target_mailboxes: Optional[list[str]] = None
    allowed_top_folders: Optional[dict[str, str]] = None
    keep_zip_extract: bool = False
    zip_extract_dir: Optional[str] = None

    def validate(self) -> None:
        has_folder = bool(self.input_folder and str(self.input_folder).strip())
        has_zip = bool(self.zip_file and str(self.zip_file).strip())
        if has_folder == has_zip:
            raise ValueError("Provide exactly one of input_folder or zip_file.")


@dataclass
class PipelineResult:
    """Outcome of run_pipeline; serializable for APIs."""

    success: bool
    maildir: str
    output_dir: str
    extraction_stats: dict[str, Any] = field(default_factory=dict)
    normalized_row_count: int = 0
    paths: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    duration_seconds: float = 0.0
    normalized_df: Any = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary (excludes in-memory DataFrame)."""
        d = asdict(self)
        df = d.pop("normalized_df", None)
        if df is not None:
            try:
                d["normalized_row_count"] = int(len(df))
            except TypeError:
                pass
        return d


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_output_dir(base: Optional[Path] = None) -> Path:
    base = base or Path(__file__).resolve().parents[1] / "data_extraction" / "pipeline_output"
    return base


def resolve_output_dir(config: PipelineConfig) -> Path:
    if config.output_dir:
        return Path(config.output_dir).expanduser().resolve()
    return default_output_dir()


def find_maildir_root(search_root: Path, allowed: dict[str, str]) -> Path:
    search_root = search_root.resolve()
    allowed_lower = {k.lower() for k in allowed}

    def folder_names(path: Path) -> set[str]:
        try:
            return {d.name.lower() for d in path.iterdir() if d.is_dir()}
        except OSError:
            return set()

    def is_mailbox_dir(path: Path) -> bool:
        if not path.exists():
            return False
        if is_flat_numbered_mailbox(path):
            return True
        return bool(folder_names(path) & allowed_lower)

    if is_flat_numbered_mailbox(search_root):
        logger.info("Detected flat numbered mailbox: %s", search_root)
        return search_root

    if folder_names(search_root) & allowed_lower:
        logger.info("Detected single-mailbox input: %s", search_root)
        return search_root

    mailbox_children = [
        p for p in sorted(search_root.iterdir())
        if is_mailbox_dir(p)
    ]
    if mailbox_children:
        logger.info(
            "Detected multi-mailbox input: %s (%d mailboxes, e.g. %s)",
            search_root,
            len(mailbox_children),
            mailbox_children[0].name,
        )
        return search_root

    for child in sorted(search_root.iterdir()):
        if not child.is_dir():
            continue
        nested = [p for p in child.iterdir() if is_mailbox_dir(p)]
        if nested:
            logger.info("Detected multi-mailbox input under: %s", child)
            return child

    raise FileNotFoundError(
        f"No mailbox data found under {search_root}. "
        f"Expected inbox/sent/... subfolders, or Enron-style message files (1., 2., ...)."
    )


def extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting ZIP %s to %s", zip_path, dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    return dest_dir


def prepare_maildir(config: PipelineConfig) -> tuple[Path, Optional[Path]]:
    """Resolve maildir from folder or ZIP. Returns (maildir, zip_extract_dir)."""
    config.validate()
    allowed = config.allowed_top_folders or DEFAULT_ALLOWED_TOP_FOLDERS

    if config.input_folder:
        root = Path(config.input_folder).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Input folder not found: {root}")
        maildir = find_maildir_root(root, allowed)
        logger.info("Using maildir from folder input: %s", maildir)
        return maildir, None

    zip_path = Path(config.zip_file).expanduser().resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    cleanup_extract = False
    if config.zip_extract_dir:
        extract_dir = Path(config.zip_extract_dir).expanduser().resolve()
        extract_dir.mkdir(parents=True, exist_ok=True)
    elif config.keep_zip_extract:
        extract_dir = default_output_dir() / "_zip_cache" / zip_path.stem
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
    else:
        extract_dir = Path(tempfile.mkdtemp(prefix="enron_pipeline_"))
        cleanup_extract = True

    try:
        extract_zip(zip_path, extract_dir)
        maildir = find_maildir_root(extract_dir, allowed)
        logger.info("Using maildir from ZIP input: %s", maildir)
        return maildir, extract_dir
    except Exception:
        if cleanup_extract and extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)
        raise


def clear_stale_outputs(paths: PipelinePaths) -> None:
    for path in paths.managed_outputs():
        if path.exists():
            logger.info("Removing stale output: %s", path)
            path.unlink()


def run_extraction(paths: PipelinePaths, config: PipelineConfig) -> dict[str, Any]:
    logger.info("Starting extraction on %s", paths.maildir)
    allowed = config.allowed_top_folders or DEFAULT_ALLOWED_TOP_FOLDERS
    stats = process_maildir(
        maildir=str(paths.maildir),
        master_jsonl=str(paths.master_jsonl),
        dedup_report=str(paths.dedup_report),
        deduped_jsonl=str(paths.deduped_jsonl) if config.run_dedup else None,
        allowed_top_folders=allowed,
        target_mailboxes=config.target_mailboxes,
        run_dedup=config.run_dedup,
    )
    logger.info(
        "Extraction complete: %s raw files, %s logical records",
        stats.get("total_raw_emails", 0),
        stats.get("total_extracted_emails", 0),
    )
    return stats


def run_normalization(paths: PipelinePaths, config: PipelineConfig) -> tuple[int, pd.DataFrame]:
    if not paths.master_jsonl.is_file():
        raise FileNotFoundError(f"Extraction output missing: {paths.master_jsonl}")

    logger.info("Normalization started: %s", paths.master_jsonl)
    df = normalize_emails(
        str(paths.master_jsonl),
        detect_near_duplicates=config.detect_near_duplicates,
    )
    row_count = len(df)
    if os.getenv("PIPELINE_WRITE_ARTIFACTS", "0").strip().lower() in ("1", "true", "yes"):
        df.to_csv(paths.normalized_csv, index=False)
        df.to_json(paths.normalized_json, orient="records", indent=2, date_format="iso")
        logger.info("Wrote debug artifacts to %s", paths.normalized_csv)
    logger.info("Normalization completed: %s rows", row_count)
    return row_count, df


def _cleanup_zip_extract(paths: PipelinePaths, config: PipelineConfig) -> None:
    if not paths.zip_extract_dir or not paths.zip_extract_dir.exists():
        return
    if config.keep_zip_extract or config.zip_extract_dir:
        return
    logger.info("Removing temporary ZIP extract dir: %s", paths.zip_extract_dir)
    shutil.rmtree(paths.zip_extract_dir, ignore_errors=True)


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Execute full ETL: extract then normalize. Primary API entry point."""
    result = PipelineResult(
        success=False,
        maildir="",
        output_dir="",
        started_at=_utc_now_iso(),
    )
    paths: Optional[PipelinePaths] = None
    t0 = time.perf_counter()

    try:
        config.validate()
        maildir, zip_extract_dir = prepare_maildir(config)
        paths = build_paths(config, maildir, zip_extract_dir)
        result.maildir = str(paths.maildir)
        result.output_dir = str(paths.output_dir)

        clear_stale_outputs(paths)
        result.extraction_stats = run_extraction(paths, config)
        result.normalized_row_count, result.normalized_df = run_normalization(paths, config)

        result.paths = {
            "master_jsonl": str(paths.master_jsonl),
            "dedup_report": str(paths.dedup_report),
            "deduped_jsonl": str(paths.deduped_jsonl),
            "normalized_csv": str(paths.normalized_csv),
            "normalized_json": str(paths.normalized_json),
            "run_summary": str(paths.run_summary),
        }
        result.success = True

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        result.errors.append(str(exc))

    finally:
        result.finished_at = _utc_now_iso()
        result.duration_seconds = round(time.perf_counter() - t0, 2)
        if paths is not None:
            try:
                with open(paths.run_summary, "w", encoding="utf-8") as fh:
                    json.dump(result.to_dict(), fh, indent=2, ensure_ascii=False, default=str)
            except (OSError, TypeError, ValueError) as write_err:
                logger.warning("Could not write run summary: %s", write_err)
            _cleanup_zip_extract(paths, config)

    return result
