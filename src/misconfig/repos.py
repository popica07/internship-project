import logging
import subprocess
from pathlib import Path
logger = logging.getLogger(__name__)
REPOS_DIR = Path("data/raw/repos")
REPOS = {
    "prowler": "https://github.com/prowler-cloud/prowler.git",
    "checkov": "https://github.com/bridgecrewio/checkov.git",
    "scoutsuite": "https://github.com/nccgroup/ScoutSuite.git",
}
def ensure_repos() -> dict[str, Path]:
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in REPOS.items():
        target = REPOS_DIR / name
        if not target.exists():
            logger.info("Cloning %s -> %s", url, target)
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(target)],
                check=True,
                capture_output=True,
            )
        paths[name] = target
    return paths
def repo_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()
