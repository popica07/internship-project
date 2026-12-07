import gzip
import io
import logging
from datetime import date
from pathlib import Path
import pandas as pd
import requests

logger = logging.getLogger(__name__)
EPSS_URL = "https://epss.cyentia.com/epss_scores-current.csv.gz"
EPSS_ASOF_URL = "https://epss.empiricalsecurity.com/epss_scores-{date}.csv.gz"

def fetch_epss_scores(cache_dir: Path = Path("data/raw/epss")) -> pd.DataFrame:

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"epss_scores-current-downloaded-{date.today():%Y-%m-%d}.csv.gz"
    if cache_path.exists():
        content = cache_path.read_bytes()
    else:
        response = requests.get(EPSS_URL, timeout=60)
        response.raise_for_status()
        content = response.content
        cache_path.write_bytes(content)
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as gz:
        df = pd.read_csv(gz, comment="#")
    df = df.rename(columns={"cve": "cve_id", "epss": "epss_score", "percentile": "epss_percentile"})
    logger.info("Fetched EPSS scores for %d CVEs", len(df))
    return df[["cve_id", "epss_score", "epss_percentile"]]

def fetch_epss_asof(date: str, cache_dir: Path = Path("data/raw/epss")) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"epss_scores-{date}.csv.gz"
    if not cache_path.exists():
        response = requests.get(EPSS_ASOF_URL.format(date=date), timeout=120)
        response.raise_for_status()
        cache_path.write_bytes(response.content)
    with gzip.GzipFile(cache_path) as gz:
        df = pd.read_csv(gz, comment="#")
    df = df.rename(columns={"cve": "cve_id", "epss": "epss_score", "percentile": "epss_percentile"})
    if "epss_percentile" not in df.columns:
        df["epss_percentile"] = float("nan")
    df["epss_asof_date"] = date
    logger.info("Fetched EPSS as of %s for %d CVEs", date, len(df))
    return df[["cve_id", "epss_score", "epss_percentile", "epss_asof_date"]]
