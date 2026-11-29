"""
AABAR CV Service - Two-level hierarchical AAC menu (2x3 categories -> 2x3 items).

Layout (normalized screen, chosen from MPIIFaceGaze simulations):
  * a 2x3 grid of equal cells, read right-to-left; it fills the screen except for
  * a fixed full-height UNDO strip on the RIGHT edge (width `undo_size`, default 0.18).
    A side strip costs fewer cell hits and causes fewer false undos than a top/bottom one,
    because horizontal gaze is more accurate (reports/audit_scripts/mpii_undo_layout.py).

Interaction:
  level 1: pick one of 6 categories  -> level 2
  level 2: pick one of 6 items       -> the action runs, back to level 1
  UNDO (always visible): at level 2 it goes back to level 1; at level 1 it removes the last
       committed text (letter or space).
  Optional blink confirmation (confirm_mode="blink"): a dwell selection only ARMS the
       target. An intentional blink within `confirm_timeout_ms` runs it; otherwise it expires.

The menu is UI- and transport-independent. It turns dwell SelectionEvents (and blink events)
into MenuEvents. TTS, rendering and logging are up to the caller.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .dwell_state import SelectionEvent
from .target_manager import DwellTarget, TargetManager

logger = logging.getLogger(__name__)

DEFAULT_LAYOUT_PATH = Path(__file__).resolve().parent / "layouts" / "aac_ar_2x3.json"
VALID_ACTIONS = ("char", "space", "speak", "say")
UNDO_TARGET_ID = "aac_undo"


# ------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class AACItem:
    label: str
    action: str
    value: str = ""


@dataclass(frozen=True)
class AACCategory:
    label: str
    items: Tuple[AACItem, ...]


@dataclass(frozen=True)
class AACLayout:
    name: str
    rows: int
    cols: int
    rtl: bool
    categories: Tuple[AACCategory, ...]

    @property
    def cells(self) -> int:
        return self.rows * self.cols

    def __post_init__(self) -> None:
        n = self.rows * self.cols
        if len(self.categories) != n:
            raise ValueError(f"Layout '{self.name}' needs {n} categories, got {len(self.categories)}")
        for i, c in enumerate(self.categories):
            if len(c.items) != n:
                raise ValueError(f"Category {i} ('{c.label}') needs {n} items, got {len(c.items)}")
            for it in c.items:
                if it.action not in VALID_ACTIONS:
                    raise ValueError(f"Item '{it.label}' has unknown action '{it.action}' (valid: {VALID_ACTIONS})")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AACLayout":
        cats = tuple(
            AACCategory(label=str(c["label"]),
                        items=tuple(AACItem(str(i["label"]), str(i["action"]), str(i.get("value", "")))
                                    for i in c["items"]))
            for c in d["categories"]
        )
        return cls(name=str(d.get("name", "layout")), rows=int(d.get("rows", 2)), cols=int(d.get("cols", 3)),
                   rtl=bool(d.get("rtl", True)), categories=cats)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AACLayout":
        p = Path(path) if path is not None else DEFAULT_LAYOUT_PATH
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ------------------------------------------------------------------------------- events
class MenuEventType(str, Enum):
    ENTER_CATEGORY = "ENTER_CATEGORY"    # level 1 -> 2
    COMMIT = "COMMIT"                    # char / space appended to the text
    SPEAK = "SPEAK"                      # speak the whole text (payload = text)
    SAY = "SAY"                          # speak a quick phrase now (payload = phrase)
    BACK = "BACK"                        # undo at level 2 -> level 1
    UNDO = "UNDO"                        # undo at level 1 removed the last commit (payload = removed)
    NOTHING_TO_UNDO = "NOTHING_TO_UNDO"
    PENDING = "PENDING"                  # blink mode: target armed, waiting for a blink
    EXPIRED = "EXPIRED"                  # blink mode: no blink in time; nothing happened
    BLINK_IGNORED = "BLINK_IGNORED"      # blink mode: blink was not an intentional candidate


@dataclass
class MenuEvent:
    type: MenuEventType
    level: int
    text: str
    payload: str = ""
    category_index: Optional[int] = None
    item_index: Optional[int] = None
    target_id: Optional[str] = None
    timestamp: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type.value, "level": self.level, "text": self.text, "payload": self.payload,
                "category_index": self.category_index, "item_index": self.item_index,
                "target_id": self.target_id, "timestamp": self.timestamp, "metadata": dict(self.metadata)}


@dataclass
class _Pending:
    target_id: str
    data: Dict[str, Any]
    deadline: float


# ------------------------------------------------------------------------------- menu
class HierarchicalAACMenu:
    def __init__(
        self,
        layout: Optional[AACLayout] = None,
        undo_side: str = "right",
        undo_size: float = 0.18,
        gap: float = 0.02,
        confirm_mode: str = "none",
        confirm_timeout_ms: float = 2500.0,
        require_intentional_blink: bool = True,
        confirm_undo: bool = True,
        on_event: Optional[Callable[[MenuEvent], None]] = None,
    ) -> None:
        if undo_side not in ("right", "left"):
            raise ValueError("undo_side must be 'right' or 'left' (side strips measured best)")
        if not (0.05 <= undo_size <= 0.4):
            raise ValueError(f"undo_size must be in [0.05, 0.4], got {undo_size}")
        if confirm_mode not in ("none", "blink"):
            raise ValueError("confirm_mode must be 'none' or 'blink'")
        self.layout = layout or AACLayout.load()
        self.undo_side = undo_side
        self.undo_size = float(undo_size)
        self.gap = float(gap)
        self.confirm_mode = confirm_mode
        self.confirm_timeout_ms = float(confirm_timeout_ms)
        self.require_intentional_blink = bool(require_intentional_blink)
        self.confirm_undo = bool(confirm_undo)
        self._on_event = on_event

        self.level: int = 1
        self.category_index: Optional[int] = None
        self._commits: List[str] = []          # committed text pieces, for undo
        self._pending: Optional[_Pending] = None
        self._engine: Any = None
        self.event_log: List[MenuEvent] = []

    # ---------------------------------------------------------------- state
    @property
    def text(self) -> str:
        return "".join(self._commits)

    @property
    def pending_target_id(self) -> Optional[str]:
        return self._pending.target_id if self._pending else None

    def reset(self, clear_text: bool = False) -> None:
        self.level, self.category_index, self._pending = 1, None, None
        if clear_text:
            self._commits.clear()
        self._refresh_engine()

    # ---------------------------------------------------------------- geometry
    def _grid_region(self) -> Tuple[float, float, float, float]:
        w = 1.0 - self.undo_size - self.gap
        x = 0.0 if self.undo_side == "right" else self.undo_size + self.gap
        return (x, 0.0, w, 1.0)

    def undo_target(self) -> DwellTarget:
        x = 1.0 - self.undo_size if self.undo_side == "right" else 0.0
        label = "↩ رجوع" if self.level == 2 else "↩ تراجع"
        return DwellTarget(UNDO_TARGET_ID, label, x, 0.0, self.undo_size, 1.0, data={"kind": "undo"})

    def targets(self) -> List[DwellTarget]:
        """Targets for the current level: 6 cells (reading order, RTL) + the undo strip."""
        L = self.layout
        if self.level == 1:
            labels = [c.label for c in L.categories]
            data = [{"kind": "category", "category": i} for i in range(L.cells)]
            prefix = "cat"
        else:
            assert self.category_index is not None
            cat = L.categories[self.category_index]
            labels = [it.label for it in cat.items]
            data = [{"kind": "item", "category": self.category_index, "item": j,
                     "action": it.action, "value": it.value} for j, it in enumerate(cat.items)]
            prefix = f"item{self.category_index}"
        cells = TargetManager.grid_targets(L.rows, L.cols, labels, region=self._grid_region(), gap=self.gap,
                                           rtl=L.rtl, id_prefix=prefix, data=data)
        return cells + [self.undo_target()]

    # ---------------------------------------------------------------- engine glue
    def attach(self, engine: Any) -> None:
        """Install this menu's targets into a DwellEngine and listen to its selections."""
        self._engine = engine
        engine.on_selection(self.handle_selection)
        self._refresh_engine(lock=False)

    def _refresh_engine(self, lock: bool = True) -> None:
        if self._engine is not None:
            self._engine.replace_targets(self.targets(), lock_target_under_gaze=lock)

    # ---------------------------------------------------------------- inputs
    def handle_selection(self, event: SelectionEvent) -> Optional[MenuEvent]:
        """Feed a dwell SelectionEvent. Returns the resulting MenuEvent."""
        data = dict(event.metadata or {})
        kind = data.get("kind")
        if kind is None:
            # Not one of ours (e.g. targets from another manager); ignore.
            return None
        if self.confirm_mode == "blink" and (kind != "undo" or self.confirm_undo):
            self._pending = _Pending(event.target_id, data, event.timestamp + self.confirm_timeout_ms / 1000.0)
            return self._emit(MenuEventType.PENDING, target_id=event.target_id, timestamp=event.timestamp,
                              category_index=data.get("category"), item_index=data.get("item"))
        return self._execute(event.target_id, data, event.timestamp)

    def handle_blink(self, blink_event: Any, now: Optional[float] = None) -> Optional[MenuEvent]:
        """Feed a BlinkEvent. In blink mode it confirms the armed target, if any."""
        if self.confirm_mode != "blink" or self._pending is None:
            return None
        t = float(now if now is not None else getattr(blink_event, "timestamp", 0.0))
        if t > self._pending.deadline:
            return self.tick(t)
        if self.require_intentional_blink and not getattr(blink_event, "is_intentional_candidate", False):
            return self._emit(MenuEventType.BLINK_IGNORED, target_id=self._pending.target_id, timestamp=t)
        p, self._pending = self._pending, None
        return self._execute(p.target_id, p.data, t)

    def tick(self, now: float) -> Optional[MenuEvent]:
        """Call every frame in blink mode: expires an armed target whose window has passed."""
        if self._pending is not None and now > self._pending.deadline:
            p, self._pending = self._pending, None
            return self._emit(MenuEventType.EXPIRED, target_id=p.target_id, timestamp=now)
        return None

    # ---------------------------------------------------------------- actions
    def _execute(self, target_id: str, data: Dict[str, Any], ts: Optional[float]) -> MenuEvent:
        kind = data.get("kind")
        if kind == "undo":
            if self.level == 2:
                self.level, self.category_index = 1, None
                ev = self._emit(MenuEventType.BACK, target_id=target_id, timestamp=ts)
            elif self._commits:
                removed = self._commits.pop()
                ev = self._emit(MenuEventType.UNDO, payload=removed, target_id=target_id, timestamp=ts)
            else:
                ev = self._emit(MenuEventType.NOTHING_TO_UNDO, target_id=target_id, timestamp=ts)
            self._refresh_engine()
            return ev

        if kind == "category":
            self.level, self.category_index = 2, int(data["category"])
            ev = self._emit(MenuEventType.ENTER_CATEGORY, category_index=self.category_index,
                            target_id=target_id, timestamp=ts)
            self._refresh_engine()
            return ev

        # kind == "item"
        action, value = data.get("action"), str(data.get("value", ""))
        ci, ii = data.get("category"), data.get("item")
        if action in ("char", "space"):
            self._commits.append(value if action == "char" else " ")
            ev_type, payload = MenuEventType.COMMIT, self._commits[-1]
        elif action == "speak":
            ev_type, payload = MenuEventType.SPEAK, self.text
        else:  # say
            ev_type, payload = MenuEventType.SAY, value
        self.level, self.category_index = 1, None
        ev = self._emit(ev_type, payload=payload, category_index=ci, item_index=ii, target_id=target_id, timestamp=ts)
        self._refresh_engine()
        return ev

    def _emit(self, type_: MenuEventType, **kw: Any) -> MenuEvent:
        ev = MenuEvent(type=type_, level=self.level, text=self.text, **kw)
        self.event_log.append(ev)
        # ascii() keeps Arabic text from breaking cp1252 Windows consoles (it is logged as \u escapes).
        logger.info(f"AAC menu: {ev.type.value} level={ev.level} payload={ascii(ev.payload)} text={ascii(ev.text)}")
        if self._on_event is not None:
            try:
                self._on_event(ev)
            except Exception as e:  # a UI callback must never break selection
                logger.error(f"Error in AAC menu event callback: {e}")
        return ev
