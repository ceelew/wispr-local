"""Menu bar app + floating recording indicator.

The daemon's worker threads report state changes; everything UI-touching is
marshaled onto the main thread with AppHelper.callAfter.
"""

import subprocess

import rumps
from AppKit import (
    NSBackingStoreBuffered,
    NSColor,
    NSFloatingWindowLevel,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSTextAlignmentCenter,
    NSTextField,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
from PyObjCTools import AppHelper

from .config import CONFIG_PATH

ICONS = {
    "idle": "🎙",
    "recording": "🔴",
    "writing": "✏️",
    "paused": "⏸",
}
STATE_LABELS = {
    "idle": "Idle — hold your hotkey to dictate",
    "recording": "Recording…",
    "writing": "Transcribing…",
    "paused": "Paused",
}

PILL_WIDTH, PILL_HEIGHT = 170, 36
PILL_BOTTOM_MARGIN = 24


class Pill:
    """Small floating pill at the bottom-center of the screen while the mic
    is hot. Click-through, visible on all Spaces and over full-screen apps."""

    def __init__(self):
        screen = NSScreen.mainScreen().frame()
        rect = NSMakeRect(
            (screen.size.width - PILL_WIDTH) / 2,
            PILL_BOTTOM_MARGIN,
            PILL_WIDTH,
            PILL_HEIGHT,
        )
        self.panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect,
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        self.panel.setLevel_(NSFloatingWindowLevel)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setHasShadow_(True)
        self.panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        content = self.panel.contentView()
        content.setWantsLayer_(True)
        layer = content.layer()
        layer.setCornerRadius_(PILL_HEIGHT / 2)
        layer.setBackgroundColor_(
            NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.85).CGColor()
        )

        self.label = NSTextField.labelWithString_("")
        self.label.setFrame_(NSMakeRect(0, (PILL_HEIGHT - 20) / 2, PILL_WIDTH, 20))
        self.label.setAlignment_(NSTextAlignmentCenter)
        self.label.setTextColor_(NSColor.whiteColor())
        self.label.setFont_(NSFont.systemFontOfSize_(13))
        content.addSubview_(self.label)

    def show(self, text: str) -> None:
        self.label.setStringValue_(text)
        self.panel.orderFrontRegardless()

    def hide(self) -> None:
        self.panel.orderOut_(None)


class StatusApp(rumps.App):
    def __init__(self, daemon, indicator: bool = True):
        super().__init__("wispr-local", title=ICONS["idle"], quit_button="Quit")
        self.daemon = daemon
        self.pill = Pill() if indicator else None

        self.state_item = rumps.MenuItem(STATE_LABELS["idle"])
        self.state_item.set_callback(None)
        self.pause_item = rumps.MenuItem("Pause dictation", callback=self._toggle_pause)
        config_item = rumps.MenuItem("Open config…", callback=self._open_config)
        self.menu = [self.state_item, None, self.pause_item, config_item]

        daemon.on_state = lambda state: AppHelper.callAfter(self._apply_state, state)

    def _apply_state(self, state: str) -> None:
        self.title = ICONS.get(state, ICONS["idle"])
        self.state_item.title = STATE_LABELS.get(state, state)
        if self.pill is not None:
            if state == "recording":
                self.pill.show("🔴 Recording")
            elif state == "writing":
                self.pill.show("✏️ Writing…")
            else:
                self.pill.hide()

    def _toggle_pause(self, item) -> None:
        paused = self.daemon.toggle_pause()
        item.title = "Resume dictation" if paused else "Pause dictation"

    def _open_config(self, _item) -> None:
        # .toml has no registered app on stock macOS; -t forces the text editor
        subprocess.Popen(["open", "-t", str(CONFIG_PATH)])


def run_app(daemon, indicator: bool = True) -> None:
    """Install the event tap on the main run loop, then hand it to AppKit."""
    daemon.install_tap()
    StatusApp(daemon, indicator=indicator).run()
