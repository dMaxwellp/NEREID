from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

from projects.cap_fls.config import load_config, resolve_path


def download(url: str, output: str | Path) -> Path:
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    if temporary.exists():
        raise FileExistsError(f"remove the interrupted download first: {temporary}")
    try:
        with urlopen(url) as response, temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hyperparameters.json")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    config = load_config(args.config)
    initialization = config["initialization"]
    output = resolve_path(args.output or initialization["encoder_checkpoint"])
    print(download(str(initialization["encoder_url"]), output))


if __name__ == "__main__":
    main()


__all__ = ["download"]
