import json
import logging
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data_extraction.data_normalization import normalize_emails
from data_extraction.folder_extraction import (
    DEFAULT_ALLOWED_TOP_FOLDERS,
    is_flat_numbered_mailbox,
    process_maildir,
)

logger = logging.getLogger(__name__)


class PipelinePaths:
    def __init__(
        self,
        output_dir,
        maildir,
        master_jsonl,
        dedup_report,
        deduped_jsonl,
        normalized_csv,
        normalized_json,
        run_summary,
        zip_extract_dir=None,
    ):
        self.output_dir = output_dir
        self.maildir = maildir
        self.master_jsonl = master_jsonl
        self.dedup_report = dedup_report
        self.deduped_jsonl = deduped_jsonl
        self.normalized_csv = normalized_csv
        self.normalized_json = normalized_json
        self.run_summary = run_summary
        self.zip_extract_dir = zip_extract_dir

    def managed_outputs(self):
        """Files removed or overwritten at the start of each run."""
        return [
            self.master_jsonl,
            self.dedup_report,
            self.deduped_jsonl,
            self.normalized_csv,
            self.normalized_json,
            self.run_summary,
        ]


class PipelineConfig:
    """Configuration for a full extraction + normalization run."""

    def __init__(
        self,
        input_folder=None,
        zip_file=None,
        output_dir=None,
        run_dedup=True,
        detect_near_duplicates=False,
        target_mailboxes=None,
        allowed_top_folders=None,
        keep_zip_extract=False,
        zip_extract_dir=None,
    ):
        self.input_folder = input_folder
        self.zip_file = zip_file
        self.output_dir = output_dir
        self.run_dedup = run_dedup
        self.detect_near_duplicates = detect_near_duplicates
        self.target_mailboxes = target_mailboxes
        self.allowed_top_folders = allowed_top_folders
        self.keep_zip_extract = keep_zip_extract
        self.zip_extract_dir = zip_extract_dir

    def validate(self):
        has_folder = bool(self.input_folder and str(self.input_folder).strip())
        has_zip = bool(self.zip_file and str(self.zip_file).strip())
        if has_folder == has_zip:
            raise ValueError("Provide exactly one of input_folder or zip_file.")


class PipelineResult:
    """Outcome of run_pipeline; serializable for APIs."""

    def __init__(self, success, maildir, output_dir):
        self.success = success
        self.maildir = maildir
        self.output_dir = output_dir
        self.extraction_stats = {}
        self.normalized_row_count = 0
        self.paths = {}
        self.errors = []
        self.started_at = ""
        self.finished_at = ""
        self.duration_seconds = 0.0
        self.normalized_df = None

    def to_dict(self):
        """JSON-safe summary (excludes in-memory DataFrame)."""
        d = {
            "success": self.success,
            "maildir": self.maildir,
            "output_dir": self.output_dir,
            "extraction_stats": self.extraction_stats,
            "normalized_row_count": self.normalized_row_count,
            "paths": self.paths,
            "errors": self.errors,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
        }
        df = self.normalized_df
        if df is not None:
            try:
                d["normalized_row_count"] = int(len(df))
            except TypeError:
                pass
        return d


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def default_output_dir(base=None):
    if base is None:
        base = Path(__file__).resolve().parents[1] / "data_extraction" / "pipeline_output"
    return base


def resolve_output_dir(config):
    if config.output_dir:
        return Path(config.output_dir).expanduser().resolve()
    return default_output_dir()


def build_paths(config, maildir, zip_extract_dir=None):
    output_dir = resolve_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)

    return PipelinePaths(
        output_dir=output_dir,
        maildir=maildir,
        master_jsonl=output_dir / "master_emails.jsonl",
        dedup_report=output_dir / "dedup_report.json",
        deduped_jsonl=output_dir / "deduped_emails.jsonl",
        normalized_csv=output_dir / "normalized_emails.csv",
        normalized_json=output_dir / "normalized_emails.json",
        run_summary=output_dir / "run_summary.json",
        zip_extract_dir=zip_extract_dir,
    )


def find_maildir_root(search_root, allowed):
    search_root = search_root.resolve()
    allowed_lower = set()
    for k in allowed:
        allowed_lower.add(k.lower())

    def folder_names(path):
        try:
            names = set()
            for d in path.iterdir():
                if d.is_dir():
                    names.add(d.name.lower())
            return names
        except OSError:
            return set()

    def is_mailbox_dir(path):
        if not path.exists():
            return False
        if is_flat_numbered_mailbox(path):
            return True
        names = folder_names(path)
        overlap = names & allowed_lower
        if overlap:
            return True
        return False

    if is_flat_numbered_mailbox(search_root):
        logger.info("Detected flat numbered mailbox: %s", search_root)
        return search_root

    if folder_names(search_root) & allowed_lower:
        logger.info("Detected single-mailbox input: %s", search_root)
        return search_root

    mailbox_children = []
    for p in sorted(search_root.iterdir()):
        if is_mailbox_dir(p):
            mailbox_children.append(p)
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
        nested = []
        for p in child.iterdir():
            if is_mailbox_dir(p):
                nested.append(p)
        if nested:
            logger.info("Detected multi-mailbox input under: %s", child)
            return child

    raise FileNotFoundError(
        "No mailbox data found under " + str(search_root) + ". "
        "Expected inbox/sent/... subfolders, or Enron-style message files (1., 2., ...)."
    )


def extract_zip(zip_path, dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting ZIP %s to %s", zip_path, dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    return dest_dir


def prepare_maildir(config):
    """Resolve maildir from folder or ZIP. Returns (maildir, zip_extract_dir)."""
    config.validate()
    if config.allowed_top_folders:
        allowed = config.allowed_top_folders
    else:
        allowed = DEFAULT_ALLOWED_TOP_FOLDERS

    if config.input_folder:
        root = Path(config.input_folder).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError("Input folder not found: " + str(root))
        maildir = find_maildir_root(root, allowed)
        logger.info("Using maildir from folder input: %s", maildir)
        return maildir, None

    zip_path = Path(config.zip_file).expanduser().resolve()
    if not zip_path.is_file():
        raise FileNotFoundError("ZIP file not found: " + str(zip_path))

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


def clear_stale_outputs(paths):
    for path in paths.managed_outputs():
        if path.exists():
            logger.info("Removing stale output: %s", path)
            path.unlink()


def run_extraction(paths, config):
    logger.info("Starting extraction on %s", paths.maildir)
    if config.allowed_top_folders:
        allowed = config.allowed_top_folders
    else:
        allowed = DEFAULT_ALLOWED_TOP_FOLDERS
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


def run_normalization(paths, config):
    if not paths.master_jsonl.is_file():
        raise FileNotFoundError("Extraction output missing: " + str(paths.master_jsonl))

    logger.info("Normalization started: %s", paths.master_jsonl)
    df = normalize_emails(
        str(paths.master_jsonl),
        detect_near_duplicates=config.detect_near_duplicates,
    )
    row_count = len(df)
    env_val = os.getenv("PIPELINE_WRITE_ARTIFACTS", "0").strip().lower()
    if env_val in ("1", "true", "yes"):
        df.to_csv(paths.normalized_csv, index=False)
        df.to_json(paths.normalized_json, orient="records", indent=2, date_format="iso")
        logger.info("Wrote debug artifacts to %s", paths.normalized_csv)
    logger.info("Normalization completed: %s rows", row_count)
    return row_count, df


def _cleanup_zip_extract(paths, config):
    if not paths.zip_extract_dir or not paths.zip_extract_dir.exists():
        return
    if config.keep_zip_extract or config.zip_extract_dir:
        return
    logger.info("Removing temporary ZIP extract dir: %s", paths.zip_extract_dir)
    shutil.rmtree(paths.zip_extract_dir, ignore_errors=True)


def run_pipeline(config):
    """Execute full ETL: extract then normalize. Primary API entry point."""
    result = PipelineResult(
        success=False,
        maildir="",
        output_dir="",
    )
    result.started_at = _utc_now_iso()
    paths = None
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
