"""The Zen marquee: the font, its buildability, and the planner."""

from sim.reference import engine as E
from train.marquee.font import GLYPHS, MESSAGE, RAIL, Tape, tape
from train.marquee.planner import TilingPlanner, apply
from train.marquee.tiling import tileable


def test_glyphs_are_five_tall_and_even():
    for ch, g in GLYPHS.items():
        assert len(g) == 5, ch
        assert len({len(r) for r in g}) == 1, ch


def test_no_row_can_ever_clear():
    for row in tape():
        assert not row[RAIL]


def test_the_whole_message_can_be_built_by_dropped_tetrominoes():
    rows = tape(MESSAGE)
    want = lambda x, y: rows[y][x] if y < len(rows) else x != RAIL
    assert tileable(set(), want, 0, len(rows), budget=3_000_000) is True


def test_the_planner_rarely_fills_a_letter():
    t = Tape(spacing=3)
    planner = TilingPlanner(t)
    s = E.new_game(E.Rules(mode=E.Mode.ZEN, speed_level=1, seed=3))
    wrong = 0
    for _ in range(60):
        before = s
        s = apply(s, planner.choose(s))
        if s.zen_clears != before.zen_clears:
            continue
        want = planner._want(before)
        wrong += sum(1 for y in range(E.VISIBLE) for x in range(E.WIDTH)
                     if s.board[y * E.WIDTH + x] and not before.board[y * E.WIDTH + x] and not want(x, y))
    assert wrong <= 4
