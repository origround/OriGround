"""OriGround research code package."""

from pathlib import Path

__version__ = "0.1.0"

# A source checkout owns its data directory. Installed CLI modules use the caller's workspace.
_SOURCE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "scripts/run_nr3d.sh").is_file() else Path.cwd()
