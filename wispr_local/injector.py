"""Inject text at the cursor of the frontmost app via clipboard + synthetic Cmd+V.

Requires the Accessibility permission (System Settings > Privacy & Security >
Accessibility) for the process posting the events (your terminal during dev).
"""

import ctypes
import sys
import threading
import time

import Quartz
from AppKit import NSPasteboard, NSPasteboardTypeString

_KEYCODE_V = 9
_KEYCODE_CMD = 55
_CLIPBOARD_RESTORE_DELAY = 0.3  # give the target app time to read the pasteboard

_carbon = ctypes.CDLL(
    "/System/Library/Frameworks/Carbon.framework/Carbon"
)
_carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool


def secure_input_active() -> bool:
    """True when a password field (or similar) has focus. Synthetic events are
    blocked by macOS in that state, and we shouldn't put dictation on the
    clipboard anyway."""
    return bool(_carbon.IsSecureEventInputEnabled())


def _post_cmd_v() -> None:
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateCombinedSessionState)
    events = [
        Quartz.CGEventCreateKeyboardEvent(source, _KEYCODE_CMD, True),
        Quartz.CGEventCreateKeyboardEvent(source, _KEYCODE_V, True),
        Quartz.CGEventCreateKeyboardEvent(source, _KEYCODE_V, False),
        Quartz.CGEventCreateKeyboardEvent(source, _KEYCODE_CMD, False),
    ]
    for event in events[1:3]:
        Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskCommand)
    for event in events:
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def inject_text(text: str) -> bool:
    """Paste text at the cursor, preserving the user's clipboard.

    Returns False if injection was refused (secure input field focused).
    """
    if not text:
        return True
    if secure_input_active():
        print("[inject] secure input field focused; refusing to inject", file=sys.stderr)
        return False

    pasteboard = NSPasteboard.generalPasteboard()
    saved = pasteboard.stringForType_(NSPasteboardTypeString)

    pasteboard.clearContents()
    pasteboard.setString_forType_(text, NSPasteboardTypeString)
    _post_cmd_v()

    def restore():
        time.sleep(_CLIPBOARD_RESTORE_DELAY)
        if saved is not None:
            pasteboard.clearContents()
            pasteboard.setString_forType_(saved, NSPasteboardTypeString)

    threading.Thread(target=restore, daemon=True).start()
    return True
