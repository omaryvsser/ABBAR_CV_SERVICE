"""Tests for the two-level 2x3 AAC menu, TargetManager grids and DwellEngine.replace_targets."""
import itertools
from types import SimpleNamespace

import pytest

from dwell.aac_menu import UNDO_TARGET_ID, AACLayout, HierarchicalAACMenu, MenuEventType
from dwell.dwell_config import DwellConfig
from dwell.dwell_engine import DwellEngine
from dwell.dwell_state import DwellState, SelectionEvent
from dwell.target_manager import DwellTarget, TargetManager

ARABIC_LETTERS = set("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")


# ------------------------------------------------------------------ layout file
def test_default_layout_has_6x6_and_all_arabic_letters():
    L = AACLayout.load()
    assert (L.rows, L.cols, L.rtl) == (2, 3, True)
    assert len(L.categories) == 6 and all(len(c.items) == 6 for c in L.categories)
    chars = {it.value for c in L.categories for it in c.items if it.action == "char"}
    assert ARABIC_LETTERS <= chars
    assert {"ة", "ء"} <= chars
    actions = [it.action for c in L.categories for it in c.items]
    assert actions.count("space") == 1 and actions.count("speak") == 1


def test_yes_and_no_are_in_opposite_corners():
    cat = AACLayout.load().categories[5]
    pos = {it.value: j for j, it in enumerate(cat.items)}
    assert pos["نعم"] == 0 and pos["لا"] == 5   # top-right vs bottom-left


def test_layout_validation_rejects_wrong_sizes():
    bad = {"rows": 2, "cols": 3, "categories": [{"label": "x", "items": [{"label": "a", "action": "char"}]}]}
    with pytest.raises(ValueError):
        AACLayout.from_dict(bad)


# ------------------------------------------------------------------ grid geometry
def test_grid_targets_rtl_order_and_region():
    ts = TargetManager.grid_targets(2, 3, list("abcdef"), region=(0.0, 0.0, 0.8, 1.0), gap=0.02, rtl=True)
    assert ts[0].data["col"] == 2 and ts[0].data["row"] == 0     # first item at top-RIGHT
    assert ts[2].data["col"] == 0 and ts[3].data["row"] == 1
    assert max(t.right for t in ts) == pytest.approx(0.8)
    for a, b in itertools.combinations(ts, 2):
        assert a.right <= b.x + 1e-9 or b.right <= a.x + 1e-9 or a.bottom <= b.y + 1e-9 or b.bottom <= a.y + 1e-9


def test_grid_targets_validates_inputs():
    with pytest.raises(ValueError):
        TargetManager.grid_targets(2, 3, list("abc"))
    with pytest.raises(ValueError):
        TargetManager.grid_targets(2, 3, list("abcdef"), gap=0.6)


def test_replace_targets_rejects_duplicates():
    tm = TargetManager()
    t = DwellTarget("a", "A", 0, 0, 0.1, 0.1)
    with pytest.raises(ValueError):
        tm.replace_targets([t, DwellTarget("a", "B", 0.5, 0.5, 0.1, 0.1)])


def test_menu_targets_fill_screen_with_undo_strip_on_right():
    m = HierarchicalAACMenu()
    ts = m.targets()
    undo = [t for t in ts if t.target_id == UNDO_TARGET_ID][0]
    cells = [t for t in ts if t.target_id != UNDO_TARGET_ID]
    assert len(cells) == 6
    assert undo.x == pytest.approx(0.82) and undo.right == pytest.approx(1.0) and undo.height == 1.0
    assert max(c.right for c in cells) <= undo.x
    assert all(c.data["kind"] == "category" for c in cells)


# ------------------------------------------------------------------ menu logic (direct events)
def _sel(target, ts=0.0):
    return SelectionEvent(target_id=target.target_id, target_label=target.label, timestamp=ts,
                          metadata={"priority": 0, **target.data})


def _cell(menu, k):
    return menu.targets()[k]


def _undo(menu):
    return menu.targets()[-1]


def test_category_then_item_commits_letter_and_returns_to_level_1():
    m = HierarchicalAACMenu()
    ev = m.handle_selection(_sel(_cell(m, 0)))
    assert ev.type == MenuEventType.ENTER_CATEGORY and m.level == 2 and m.category_index == 0
    ev = m.handle_selection(_sel(_cell(m, 1)))                    # category 0, item 1 = ب
    assert ev.type == MenuEventType.COMMIT and ev.payload == "ب"
    assert m.text == "ب" and m.level == 1


def test_undo_goes_back_at_level_2_and_deletes_at_level_1():
    m = HierarchicalAACMenu()
    for k in (0, 0, 5, 4):                                        # ا, then space
        m.handle_selection(_sel(_cell(m, k)))
    assert m.text == "ا "
    m.handle_selection(_sel(_cell(m, 3)))                         # into category 3
    ev = m.handle_selection(_sel(_undo(m)))
    assert ev.type == MenuEventType.BACK and m.level == 1 and m.text == "ا "
    ev = m.handle_selection(_sel(_undo(m)))
    assert ev.type == MenuEventType.UNDO and ev.payload == " " and m.text == "ا"
    m.handle_selection(_sel(_undo(m)))
    ev = m.handle_selection(_sel(_undo(m)))
    assert ev.type == MenuEventType.NOTHING_TO_UNDO and m.text == ""


def test_speak_and_say_do_not_change_text():
    m = HierarchicalAACMenu()
    m.handle_selection(_sel(_cell(m, 0)))
    m.handle_selection(_sel(_cell(m, 0)))                         # ا
    m.handle_selection(_sel(_cell(m, 5)))
    ev = m.handle_selection(_sel(_cell(m, 1)))                    # speak
    assert ev.type == MenuEventType.SPEAK and ev.payload == "ا"
    m.handle_selection(_sel(_cell(m, 5)))
    ev = m.handle_selection(_sel(_cell(m, 3)))                    # ساعدني
    assert ev.type == MenuEventType.SAY and ev.payload == "ساعدني" and m.text == "ا"


def test_foreign_selection_is_ignored():
    m = HierarchicalAACMenu()
    assert m.handle_selection(SelectionEvent(target_id="x", metadata={})) is None


def _blink(t, intentional=True):
    return SimpleNamespace(timestamp=t, is_intentional_candidate=intentional)


def test_blink_confirmation_arms_then_confirms():
    m = HierarchicalAACMenu(confirm_mode="blink", confirm_timeout_ms=2000)
    ev = m.handle_selection(_sel(_cell(m, 0), ts=10.0))
    assert ev.type == MenuEventType.PENDING and m.level == 1
    assert m.handle_blink(_blink(10.5, intentional=False)).type == MenuEventType.BLINK_IGNORED
    ev = m.handle_blink(_blink(11.0))
    assert ev.type == MenuEventType.ENTER_CATEGORY and m.level == 2 and m.pending_target_id is None


def test_blink_confirmation_expires():
    m = HierarchicalAACMenu(confirm_mode="blink", confirm_timeout_ms=2000)
    m.handle_selection(_sel(_cell(m, 0), ts=10.0))
    assert m.tick(11.0) is None
    assert m.tick(12.5).type == MenuEventType.EXPIRED and m.level == 1
    assert m.handle_blink(_blink(12.6)) is None


def test_undo_can_skip_confirmation():
    m = HierarchicalAACMenu(confirm_mode="blink", confirm_undo=False)
    m.handle_selection(_sel(_cell(m, 0), ts=1.0))
    m.handle_blink(_blink(1.5))
    assert m.handle_selection(_sel(_undo(m), ts=2.0)).type == MenuEventType.BACK


def test_bad_parameters_rejected():
    with pytest.raises(ValueError):
        HierarchicalAACMenu(undo_side="top")
    with pytest.raises(ValueError):
        HierarchicalAACMenu(confirm_mode="voice")


# ------------------------------------------------------------------ end-to-end with DwellEngine
class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(clock):
    cfg = DwellConfig(dwell_duration_ms=1000.0, cooldown_duration_ms=300.0, selection_display_duration_ms=100.0,
                      allow_repeat_without_leaving=False)
    return DwellEngine(config=cfg, clock=clock)


def _look(engine, clock, x, y, ms, step_ms=33.0):
    events = []
    t_end = clock.t + ms / 1000.0
    while clock.t < t_end:
        clock.t += step_ms / 1000.0
        snap = engine.update(x, y)
        if snap.selection_event is not None:
            events.append(snap.selection_event)
    return events


def _center(menu, k):
    return menu.targets()[k].center


def test_end_to_end_two_level_selection_with_dwell_engine():
    clock = Clock()
    eng = _engine(clock)
    m = HierarchicalAACMenu()
    m.attach(eng)
    assert {t.target_id for t in eng.target_manager.all_targets()} == {t.target_id for t in m.targets()}

    # Fixate category 0 (top-right cell) -> level 2.
    x, y = _center(m, 0)
    _look(eng, clock, x, y, 1200)
    assert m.level == 2 and m.category_index == 0

    # Keep staring at the SAME cell: item 0 must NOT be auto-selected (lock until gaze leaves).
    _look(eng, clock, x, y, 3000)
    assert m.level == 2 and m.text == ""

    # Look away, then at item 2 (ت).
    _look(eng, clock, -0.3, -0.3, 200)
    x2, y2 = _center(m, 2)
    _look(eng, clock, x2, y2, 1500)
    assert m.text == "ت" and m.level == 1


def test_end_to_end_undo_strip_backs_out():
    clock = Clock()
    eng = _engine(clock)
    m = HierarchicalAACMenu()
    m.attach(eng)
    _look(eng, clock, *_center(m, 4), 1200)
    assert m.level == 2
    ux, uy = m.undo_target().center
    _look(eng, clock, ux, uy, 1500)
    assert m.level == 1
    # Still on the undo strip: the second undo needs the gaze to leave first.
    _look(eng, clock, ux, uy, 3000)
    assert [e.type for e in m.event_log].count(MenuEventType.BACK) == 1
    assert MenuEventType.NOTHING_TO_UNDO not in [e.type for e in m.event_log]


def test_engine_replace_targets_drops_dwell_in_progress():
    clock = Clock()
    eng = _engine(clock)
    eng.replace_targets([DwellTarget("a", "A", 0.0, 0.0, 0.5, 0.5)])
    _look(eng, clock, 0.25, 0.25, 500)
    assert eng.state == DwellState.DWELLING
    eng.replace_targets([DwellTarget("b", "B", 0.5, 0.5, 0.5, 0.5)], lock_target_under_gaze=False)
    assert eng.state == DwellState.IDLE and eng.current_target is None and eng.accumulated_dwell_ms == 0.0
