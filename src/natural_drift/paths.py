"""Default locations for the repository's three command-line programs."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "config" / "paths.toml").open("rb") as stream:
    PATHS = {key: ROOT / value for key, value in tomllib.load(stream)["paths"].items()}
