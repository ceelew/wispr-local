"""Launch-at-login via a per-user LaunchAgent.

macOS grants Input Monitoring / Accessibility / Microphone per binary. When
launchd starts the daemon (instead of your terminal), the responsible binary
is the venv's Python interpreter, which needs its own grants — install()
prints the exact path to add.
"""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

LABEL = "com.wispr-local.daemon"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG_PATH = Path.home() / "Library" / "Logs" / "wispr-local.log"


def _entry_point() -> Path:
    """Absolute path to the wispr-local console script that launched us."""
    return Path(sys.argv[0]).resolve()


def install() -> None:
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(_entry_point())],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ProcessType": "Interactive",
        "LimitLoadToSessionType": "Aqua",
        "StandardOutPath": str(LOG_PATH),
        "StandardErrorPath": str(LOG_PATH),
    }
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLIST_PATH.write_bytes(plistlib.dumps(plist))

    domain = f"gui/{os.getuid()}"
    # Re-bootstrap cleanly if a previous version is loaded.
    subprocess.run(
        ["launchctl", "bootout", f"{domain}/{LABEL}"],
        capture_output=True,
    )
    result = subprocess.run(
        ["launchctl", "bootstrap", domain, str(PLIST_PATH)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"launchctl bootstrap failed: {result.stderr.strip()}")

    python_binary = Path(sys.executable).resolve()
    print(
        f"""Installed and started: {PLIST_PATH}
Logs: {LOG_PATH}

IMPORTANT — one-time permission grants for the launchd-started daemon:
launchd runs the daemon under Python directly (not your terminal), so macOS
needs these granted to the Python binary itself:

  System Settings > Privacy & Security > Input Monitoring  -> add:
    {python_binary}
  System Settings > Privacy & Security > Accessibility     -> add:
    {python_binary}

(In the file picker press Cmd+Shift+G and paste the path.)
The microphone prompt appears on first recording — click Allow.

To stop it starting at login:  wispr-local --uninstall-login"""
    )


def uninstall() -> None:
    subprocess.run(
        ["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"],
        capture_output=True,
    )
    if PLIST_PATH.exists():
        PLIST_PATH.unlink()
        print(f"Removed {PLIST_PATH}")
    else:
        print("No launch agent was installed.")
