from pathlib import Path
import sys


def _read_version_file() -> str:
    candidates = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(Path(meipass) / "VERSION")
        candidates.append(Path(sys.executable).resolve().parent / "VERSION")
    here = Path(__file__).resolve()
    candidates.append(here.parent / "VERSION")
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "VERSION")
    for p in candidates:
        if p.exists():
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                return txt
    return "1.2.0"


try:
    from build_info import BUILD_NUMBER, GIT_SHA  # type: ignore
except Exception:
    BUILD_NUMBER = "dev"
    GIT_SHA = "local"

APP_VERSION = _read_version_file()
DISPLAY_VERSION = f"v{APP_VERSION} (Build #{BUILD_NUMBER})" if BUILD_NUMBER != "dev" else f"v{APP_VERSION}-dev"
