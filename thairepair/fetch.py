"""Fetch what an optional tab needs: pip packages and pinned model files.

Shared by :mod:`thairepair.asr` and :mod:`thairepair.ocr`, which each own a
requirements file and a model folder but install them the same way.  Stdlib
only, like both of its callers: the GUI asks them what is missing on every
visit to a tab, in a venv that may have none of the answers yet.

Two promises hold for every caller:

- **A model file is only ever in place whole and verified.**  It is written
  beside its final name and renamed only once its sha256 matches the pinned
  one, so an interrupted download leaves nothing a size check would accept.
- **pip runs in the interpreter serving the page.**  ``start-gui`` installs
  ``requirements.txt`` only when it first builds ``.venv``, so this is the one
  way an existing install picks up a tab's packages.
"""

import hashlib
import importlib
import importlib.util
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

#: Generous: the downloads are large and a slow office line is the usual case.
TIMEOUT = 60

#: pip may build nothing here, but it does fetch ~100 MB.
PIP_TIMEOUT = 30 * 60

type Report = Callable[[str], None]


class ModelFile(NamedTuple):
    """One file of a pinned model revision, with what it must hash to."""

    name: str
    size: int
    sha256: str


def missing(packages: Mapping[str, str]) -> list[str]:
    """Distributions (the values) whose import name (the key) cannot be found."""
    # A package pip installed into this process since start-up is invisible to
    # the import system until its caches are dropped.
    importlib.invalidate_caches()
    return [
        dist for module, dist in packages.items() if importlib.util.find_spec(module) is None
    ]


def installed(folder: Path, files: tuple[ModelFile, ...]) -> bool:
    """Whether every file is in ``folder`` at its published size.

    The size is the check here and the hash is checked at download time:
    hashing a model on every visit to a tab would make the page sluggish to
    open, and a file that was written whole and then truncated changes size.
    """
    for item in files:
        path = folder / item.name
        if not path.is_file() or path.stat().st_size != item.size:
            return False
    return True


def pip_install(
    requirements: Path, packages: Mapping[str, str], what: str, report: Report
) -> None:
    """Install ``requirements`` into the interpreter running this code."""
    if importlib.util.find_spec("pip") is None:
        # A venv made by uv, or by ``python -m venv --without-pip``, has no pip.
        # ensurepip ships with CPython and needs no network.
        report("กำลังเตรียม pip (bootstrapping pip)…")
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            capture_output=True,
            timeout=PIP_TIMEOUT,
            check=False,
        )

    report(f"กำลังติดตั้งแพ็กเกจ (installing packages, {what})…")
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--quiet",
                "-r",
                str(requirements),
            ],
            capture_output=True,
            timeout=PIP_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ติดตั้งแพ็กเกจนานเกินไป (pip timed out)") from exc

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise ValueError(
            "ติดตั้งแพ็กเกจไม่สำเร็จ (pip install failed): " + " / ".join(detail)
        )
    still = missing(packages)
    if still:
        raise ValueError(
            f"ติดตั้งแล้วแต่ยังโหลดไม่ได้ (installed but not importable): {', '.join(still)}"
        )


def download(url: str, folder: Path, item: ModelFile, report: Report) -> None:
    """Fetch one model file into ``folder``, verify it, and move it into place."""
    target = folder / item.name
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    read = 0
    shown = -1

    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
            with partial.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    read += len(chunk)
                    if read > item.size:
                        raise ValueError(
                            f"ไฟล์ {item.name} ใหญ่ผิดปกติ (larger than published)"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
                    percent = read * 100 // item.size
                    if percent // 10 != shown:
                        shown = percent // 10
                        report(f"{item.name} {percent}%")
    except (urllib.error.URLError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise ValueError(
            "ดาวน์โหลดโมเดลไม่สำเร็จ ตรวจสอบการเชื่อมต่ออินเทอร์เน็ต "
            f"(could not download {item.name}): {exc}"
        ) from exc
    except ValueError:
        partial.unlink(missing_ok=True)
        raise

    if read != item.size or digest.hexdigest() != item.sha256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"ไฟล์ {item.name} ที่ดาวน์โหลดมาไม่ตรงกับต้นฉบับ (checksum mismatch)"
        )
    os.replace(partial, target)
