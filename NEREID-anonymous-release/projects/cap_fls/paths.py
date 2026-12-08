from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
USER_UPERNET_ROOT = WORKSPACE_ROOT / "source" / "UPerNet" / "UPerNet"


def workspace_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path
