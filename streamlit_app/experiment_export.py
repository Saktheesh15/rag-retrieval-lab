from __future__ import annotations

import io
import json
import zipfile

import pandas as pd


def build_experiment_archive(results: dict[str, pd.DataFrame],
                             settings: dict) -> bytes:
    manifest = {"settings": settings, "results": []}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for retriever, frame in results.items():
            filename = f"{retriever}_results.csv"
            archive.writestr(filename, frame.to_csv(index=False))
            manifest["results"].append({
                "retriever": retriever,
                "file": filename,
                "row_count": len(frame),
            })
        archive.writestr(
            "experiment.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
    return buffer.getvalue()


def read_experiment_archive(archive_bytes: bytes) -> tuple[dict, dict[str, pd.DataFrame]]:
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            manifest = json.loads(archive.read("experiment.json"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("results"), list):
                raise ValueError("Experiment manifest has an invalid format.")

            results = {}
            for entry in manifest["results"]:
                if not isinstance(entry, dict):
                    raise ValueError("Experiment manifest contains an invalid result entry.")
                retriever = entry.get("retriever")
                filename = entry.get("file")
                if not isinstance(retriever, str) or not isinstance(filename, str):
                    raise ValueError("Experiment result is missing its retriever or file name.")
                if filename not in archive.namelist():
                    raise ValueError(f"Experiment archive is missing '{filename}'.")
                results[retriever] = pd.read_csv(io.BytesIO(archive.read(filename)))
    except (KeyError, json.JSONDecodeError, zipfile.BadZipFile) as error:
        raise ValueError(f"Could not read experiment archive: {error}") from error
    return manifest, results
