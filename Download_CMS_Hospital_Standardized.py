from __future__ import annotations

# Required Packages
import polars as pl
import requests
import re
import unicodedata
import tempfile
import json
import os

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# Config

CMS_METASTORE_URL = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "Data"
METADATA_DIR = ROOT / "Meta"
METADATA_PATH = METADATA_DIR / "cms_hospital_metadata.json"

REQUEST_TIMEOUT_SECONDS = 30

# Operations IO bounded, threads avoid memory overhead.
MAX_WORKERS = min(8, (os.cpu_count() or 4) * 2)


# Classes

@dataclass(frozen=True)
class DatasetJob:
    dataset_id: str
    title: str
    modified: str
    download_url: str
    output_path: Path

@dataclass(frozen=True)
class ProcessResult:
    dataset_id: str
    title: str
    modified: str
    download_url: str
    output_path: str
    row_count: int
    column_count: int
    processed_at: str


def fetch_metastore() -> list[dict[str, Any]]:
    response = requests.get(CMS_METASTORE_URL, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list):
        raise TypeError("Expected CMS metastore response to be a list of dataset records.")

    return data

# Allow for changing later
def is_hospital_dataset(record: dict[str, Any]) -> bool:
    themes = record.get("theme", [])
    return "Hospitals" in themes

def normalize_name(value: str, fallback: str, max_length: int | None = None) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = value.replace("’", "").replace("'", "") # Explicitly strip apostrophes (like the prompt's "Patients’" example) before
    value = re.sub(r"[^0-9a-zA-Z]+", "_", value) # replacing remaining special characters and spaces with snake_case underscores.
    value = re.sub(r"_+", "_", value)  # Deduplicate consecutive underscores (e.g., "facility__linear" becomes "facility_linear")
    value = value.strip("_").lower()

    if max_length is not None:
        value = value[:max_length].rstrip("_")

    return value or fallback

def get_csv_download_url(record: dict[str, Any]) -> str | None:
    distributions = record.get("distribution", [])

    if not isinstance(distributions, list):
        return None

    for distribution in distributions:
        if not isinstance(distribution, dict):
            continue

        download_url = distribution.get("downloadURL")
        if not isinstance(download_url, str):
            continue

        file_format = str(distribution.get("format", "")).lower()
        media_type = str(distribution.get("mediaType", "")).lower()

        if (
            "csv" in file_format
            or "csv" in media_type
            or download_url.lower().endswith(".csv")
        ):
            return download_url

    return None


def build_dataset_job(record: dict[str, Any]) -> DatasetJob | None:
    dataset_id = record.get("identifier")
    title = record.get("title")
    modified = record.get("modified")
    download_url = get_csv_download_url(record)

    if not isinstance(dataset_id, str):
        return None

    if not isinstance(title, str):
        return None

    if not isinstance(modified, str):
        return None

    if download_url is None:
        return None

    filename = f"{dataset_id}_{normalize_name(title, fallback="dataset", max_length=80)}.csv"
    output_path = OUTPUT_DIR / filename

    return DatasetJob(
        dataset_id=dataset_id,
        title=title,
        modified=modified,
        download_url=download_url,
        output_path=output_path,
    )


def build_hospital_jobs(records: list[dict[str, Any]]) -> list[DatasetJob]:
    return [
        job for record in records
        if is_hospital_dataset(record)
        if (job := build_dataset_job(record)) is not None
    ]

def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {
            "schema_version": 1,
            "last_successful_run_at": None,
            "datasets": {},
        }

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if "datasets" not in metadata:
        metadata["datasets"] = {}

    return metadata


def save_metadata(metadata: dict[str, Any]) -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=METADATA_DIR,
        delete=False,
        suffix=".tmp",
    ) as temp_file:
        json.dump(metadata, temp_file, indent=2)
        temp_path = Path(temp_file.name)

    temp_path.replace(METADATA_PATH)

def filter_changed_jobs(jobs: list[DatasetJob], metadata: dict[str, Any]) -> list[DatasetJob]:
    return [
        job for job in jobs
        if (stored := metadata["datasets"].get(job.dataset_id)) is None
        or stored.get("modified") != job.modified
        or stored.get("download_url") != job.download_url
    ]

def make_unique_column_names(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    cleaned_columns = []

    for column in columns:
        base_name = normalize_name(column, fallback="column")
        count = seen.get(base_name, 0)

        if count == 0:
            cleaned_columns.append(base_name)
        else:
            cleaned_columns.append(f"{base_name}_{count + 1}")

        seen[base_name] = count + 1

    return cleaned_columns


def download_file(url: str, output_path: Path) -> None:
    with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        response.raise_for_status()

        with output_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def process_dataset(job: DatasetJob) -> ProcessResult:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_temp_path: Path | None = None
    cleaned_temp_path = job.output_path.with_suffix(job.output_path.suffix + ".tmp")

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=OUTPUT_DIR,
            prefix=f"{job.dataset_id}_raw_",
            suffix=".csv",
            delete=False,
        ) as raw_temp_file:
            raw_temp_path = Path(raw_temp_file.name)

        download_file(job.download_url, raw_temp_path)


        # Read as strings; no stupid parsing errors from mixed types.
        df = pl.read_csv(raw_temp_path, infer_schema_length=0)
        df.columns = make_unique_column_names(df.columns)

        # Failure during write won't leave corrupt file behind, temp file will be cleaned up.
        df.write_csv(cleaned_temp_path)
        cleaned_temp_path.replace(job.output_path)

        return ProcessResult(
            dataset_id=job.dataset_id,
            title=job.title,
            modified=job.modified,
            download_url=job.download_url,
            output_path=job.output_path.relative_to(ROOT).as_posix(),
            row_count=df.height,
            column_count=df.width,
            processed_at=datetime.now(timezone.utc).isoformat(),
        )



    finally:
        if raw_temp_path is not None and raw_temp_path.exists():
            raw_temp_path.unlink()

        if cleaned_temp_path.exists():
            cleaned_temp_path.unlink()

def process_jobs_in_parallel(jobs: list[DatasetJob]) -> tuple[list[ProcessResult], list[tuple[DatasetJob, Exception]]]:
    successful_results: list[ProcessResult] = []
    failed_results: list[tuple[DatasetJob, Exception]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_job = {
            executor.submit(process_dataset, job): job
            for job in jobs
        }

        for future in as_completed(future_to_job):
            job = future_to_job[future]

            try:
                result = future.result()
                successful_results.append(result)
                print(f"Processed: {job.dataset_id} - {job.title}")

            except Exception as exc:
                failed_results.append((job, exc))
                print(f"Failed: {job.dataset_id} - {job.title} - {exc}")

    return successful_results, failed_results

def update_metadata_with_results(
    metadata: dict[str, Any],
    successful_results: list[ProcessResult],
    failed_results: list[tuple[DatasetJob, Exception]],
) -> dict[str, Any]:
    for result in successful_results:
        metadata["datasets"][result.dataset_id] = asdict(result)

    metadata["last_run_at"] = datetime.now(timezone.utc).isoformat()

    if not failed_results:
        metadata["last_successful_run_at"] = metadata["last_run_at"]

    return metadata

def main() -> None:
    records = fetch_metastore()
    hospital_jobs = build_hospital_jobs(records)
    metadata = load_metadata()
    changed_jobs = filter_changed_jobs(hospital_jobs, metadata)

    run_at = datetime.now(timezone.utc).isoformat()
    metadata["last_run_at"] = run_at

    print(
        f"Total CMS dataset records: {len(records)}\n"
        f"Hospital CSV jobs: {len(hospital_jobs)}\n"
        f"Hospital CSV jobs needing processing: {len(changed_jobs)}"
    )

    if not changed_jobs:
        metadata["last_successful_run_at"] = run_at
        save_metadata(metadata)
        print("No hospital datasets need processing.")
        return

    successful_results, failed_results = process_jobs_in_parallel(changed_jobs)

    metadata = update_metadata_with_results(metadata, successful_results, failed_results)
    save_metadata(metadata)

    print(
        f"\nRun summary:\n"
        f"Successful datasets: {len(successful_results)}\n"
        f"Failed datasets: {len(failed_results)}"
    )

    for job, exc in failed_results:
        print(f"- {job.dataset_id}: {job.title} | {exc}")



if __name__ == "__main__":
    main()