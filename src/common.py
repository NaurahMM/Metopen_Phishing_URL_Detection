import glob
import json
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ARTIFACT_DIR = Path("artifacts")
DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset_Metopen")
EXTRACT_DIR = Path("/content/extracted_datasets")


def _extract_zips() -> None:
    """Ekstrak 2 file .zip dataset Kaggle dari folder Drive ke folder ekstraksi Colab."""
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    zip_names = ["dataset_Kaggle1.zip", "dataset_kaggle2.zip"]
    for zname in zip_names:
        zpath = DRIVE_DATASET_DIR / zname
        if not zpath.exists():
            raise FileNotFoundError(f"File ZIP tidak ditemukan: {zpath}")
        target_sub = EXTRACT_DIR / zpath.stem
        target_sub.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(target_sub)


def _normalize_label(series: pd.Series) -> pd.Series:
    """Standarisasi berbagai format label ke integer biner (1 = phishing, 0 = legitimate)."""
    mapping = {
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
        "phishing": 1,
        "malicious": 1,
        "bad": 1,
        "legitimate": 0,
        "benign": 0,
        "good": 0,
    }
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(mapping)
    numeric = pd.to_numeric(series, errors="coerce")
    result = mapped.fillna(numeric)
    if result.isna().any():
        unknown = series[result.isna()].unique()[:5]
        raise ValueError(f"Ada label yang belum terpetakan: {unknown}")
    return result.astype(int)


def _extract_url_and_label(
    df: pd.DataFrame, url_candidates: list[str], label_candidates: list[str]
) -> tuple[pd.Series, pd.Series]:
    """Cari kolom URL dan label secara otomatis berdasarkan daftar kandidat nama kolom."""
    col_map = {c.lower().strip(): c for c in df.columns}
    url_col = next((col_map[c.lower()] for c in url_candidates if c.lower() in col_map), None)
    label_col = next((col_map[c.lower()] for c in label_candidates if c.lower() in col_map), None)
    if url_col is None or label_col is None:
        raise KeyError(f"Kolom URL/label tidak ditemukan. Kolom tersedia: {list(df.columns)}")
    return df[url_col], _normalize_label(df[label_col])


def _read_tabular_files(folder: Path, source_name: str) -> list[pd.DataFrame]:
    """Baca semua file .parquet dan .csv di dalam folder hasil ekstrak."""
    frames = []
    parquet_files = sorted(glob.glob(str(folder / "**" / "*.parquet"), recursive=True))
    csv_files = sorted(glob.glob(str(folder / "**" / "*.csv"), recursive=True))

    for pf in parquet_files:
        d = pd.read_parquet(pf)
        urls, labels = _extract_url_and_label(
            d,
            ["url", "text", "link", "domain"],
            ["label", "target", "status", "class", "type"],
        )
        frames.append(pd.DataFrame({"text": urls, "label": labels, "source": source_name}))

    for cf in csv_files:
        d = pd.read_csv(cf)
        urls, labels = _extract_url_and_label(
            d,
            ["url", "text", "link", "domain"],
            ["label", "target", "status", "class", "type"],
        )
        frames.append(pd.DataFrame({"text": urls, "label": labels, "source": source_name}))

    if not frames:
        raise FileNotFoundError(f"Tidak ada file .parquet atau .csv ditemukan di {folder}")
    return frames


def load_dataset() -> pd.DataFrame:
    """Mengekstrak, memuat, menyatukan, dan mendeduplikasi 2 dataset Kaggle dari Drive."""
    _extract_zips()

    frames = []
    frames.extend(_read_tabular_files(EXTRACT_DIR / "dataset_Kaggle1", "kaggle1"))
    frames.extend(_read_tabular_files(EXTRACT_DIR / "dataset_kaggle2", "kaggle2"))

    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["text"].str.lower() != "nan")].dropna(subset=["text", "label"])
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Total dataset siap pakai: {len(df)} baris | Distribusi label: {df['label'].value_counts().to_dict()}")
    return df[["text", "label", "source"]]


def get_splits(seed: int = 42):
    df = load_dataset()
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=seed
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def compute_metrics(model_name: str, y_true, probs, latency_ms: float) -> dict:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    preds = (probs >= 0.5).astype(int)
    return {
        "model": model_name,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "latency_ms_batch": round(float(latency_ms), 2),
        "latency_ms_item": round(float(latency_ms / max(len(y_true), 1)), 4),
    }


def save_result(filename: str, payload: dict) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def measure_fn(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, (time.perf_counter() - t0) * 1000.0