"""Hand-written checks of the reference sim against facts in docs/rules-spec.md."""

from dataclasses import replace

import pytest

from sim.reference import engine as E
from sim.reference import pieces as P
from sim.reference.engine import ActivePiece, Command, Mode, Rules
from sim.reference.pieces import PieceType
from sim.reference.placements import afterstate, find_placements, hard_drop_placements
from sim.reference.rng import SplitMix64, bag_permutation, piece_at, to_u64


def test_splitmix64_reference_outputs():
    # Same constants as Block Night's RandomnessTest.
    rng = SplitMix64(0)
    assert rng.next_long() == 0xE220A8397B1DCDAF
    assert rng.next_long() == 0x6E789E6AA1B965F4


@pytest.mark.parametrize("seed", [1, 99, -5, 2**63 - 1, -(2**63)])
def test_every_bag_is_a_permutation(seed):
    for bag in range(200):
        assert sorted(bag_permutation(seed, bag)) == sorted(PieceType)


def test_sequence_is_pure_function_of_seed_and_index():
    a = [piece_at(123, (), i) for i in range(70)]
    b = [piece_at(123, (), i) for i in range(70)]
    assert a == b
    assert a != [piece_at(124, (), i) for i in range(70)]


def test_srs_shapes():
    assert set(P.cells(PieceType.T, 0)) == {(1, 2), (0, 1), (1, 1), (2, 1)}
    assert set(P.cells(PieceType.T, 1)) == {(1, 2), (1, 1), (2, 1), (1, 0)}  # points right
    assert set(P.cells(PieceType.T, 2)) == {(0, 1), (1, 1), (2, 1), (1, 0)}  # points down
    assert set(P.cells(PieceType.T, 3)) == {(1, 2), (0, 1), (1, 1), (1, 0)}  # points left
    assert set(P.cells(PieceType.I, 1)) == {(2, 0), (2, 1), (2, 2), (2, 3)}
    for t in PieceType:
        for r in range(4):
            assert len(set(P.cells(t, r))) == 4


def zen(seed=7, **kw):
    return Rules(mode=Mode.ZEN, speed_level=1, seed=seed, **kw)


def test_spawn_drops_one_row_into_view():
    s = E.new_game(zen())
    a = s.active
    assert (a.rot, a.x) == (0, P.spawn_x(a.type))
    assert a.y == P.spawn_y(a.type) - 1
    # Flat row (or I row / O bottom) is now on the top visible row, y = 19.
    assert min(a.y + dy for _, dy in P.cells(a.type, 0)) == 19


def test_hard_drop_locks_and_are_delays_spawn():
    s = E.new_game(zen())
    s = E.step(s, [Command.HARD_DROP])
    assert s.active is None and s.pieces == 1 and s.are == E.ARE_TICKS
    for _ in range(E.ARE_TICKS - 1):
        s = E.step(s)
        assert s.active is None
    s = E.step(s)
    assert s.active is not None


def test_shift_during_are_is_dropped_but_rotation_is_buffered():
    s = E.step(E.new_game(zen()), [Command.HARD_DROP])
    s = E.step(s, [Command.SHIFT_LEFT, Command.ROTATE_CW])
    assert s.buffered_rotation == 1
    for _ in range(E.ARE_TICKS):
        s = E.step(s)
        if s.active:
            break
    if s.active.type is not PieceType.O:
        assert s.active.rot == 1
    assert s.active.x == P.spawn_x(s.active.type) or s.active.type is not PieceType.O


def test_gravity_speed1_first_row_after_61_ticks():
    # 1092 x 60 = 65520 < 65536, so the first row falls on tick 61 (~1 s/row).
    s = E.new_game(zen())
    y0 = s.active.y
    for _ in range(60):
        s = E.step(s)
    assert s.active.y == y0
    s = E.step(s)
    assert s.active.y == y0 - 1


def test_line_clear():
    board = [0] * 400
    for x in range(10):
        if x not in (3, 4, 5, 6):
            board[x] = 1
    s = E.new_game(zen(opening=(PieceType.I,), initial_board=tuple(board)))
    drop_rows = s.active.y - (-1)  # I cells sit at box row 1, so the box origin ends at y = -1
    s = E.step(s, [Command.HARD_DROP])
    assert s.lines == 1
    assert not any(s.board)  # perfect clear
    assert s.perfect_clears == 1
    assert s.score == 2 * drop_rows + 100 + 800  # hard drop + single + perfect-clear single
    assert s.are == E.ARE_TICKS + E.LINE_CLEAR_DELAY_TICKS


def test_zen_lock_out_clears_bottom_ten_rows():
    # Fill rows 0..19 except column 0 so nothing clears, then lock a piece entirely above y=20.
    board = [0] * 400
    for y in range(20):
        for x in range(1, 10):
            board[y * 10 + x] = 8 if False else 1
    s = E.new_game(zen(opening=(PieceType.O,), initial_board=tuple(board)))
    # O spawns at x=4..5, y=20..21 (can't drop: row 19 is full there) -> lock-out on hard drop.
    assert s.active.y == 20
    s2 = E.step(s, [Command.HARD_DROP])
    assert s2.zen_clears == 1 and s2.outcome is None
    # Rows 10..19 moved down to 0..9; the O moved from 20..21 to 10..11.
    assert s2.board[10 * 10 + 4] == PieceType.O


def test_marathon_lock_out_ends_game():
    board = [0] * 400
    for y in range(20):
        for x in range(1, 10):
            board[y * 10 + x] = 1
    s = E.new_game(Rules(mode=Mode.MARATHON, speed_level=1, opening=(PieceType.O,), initial_board=tuple(board)))
    s = E.step(s, [Command.HARD_DROP])
    assert s.outcome == E.outcome_lost(E.LossReason.LOCK_OUT)


def test_hard_drop_placements_empty_board_counts():
    # On an empty board each piece has the classic number of distinct hard-drop placements.
    expected = {PieceType.I: 17, PieceType.O: 9, PieceType.T: 34, PieceType.S: 17,
                PieceType.Z: 17, PieceType.J: 34, PieceType.L: 34}
    for t, n in expected.items():
        s = E.new_game(zen(opening=(t,), allow_hold=False))
        pls = hard_drop_placements(s)
        assert len(pls) == n, t
        boards = {afterstate(s, pl).board for pl in pls}
        assert len(boards) == n, t


def test_bfs_superset_of_hard_drop():
    s = E.new_game(zen(seed=3))
    bfs = {(p.hold, p.piece) for p in find_placements(s)}
    hd = {(p.hold, p.piece) for p in hard_drop_placements(s)}
    assert hd <= bfs


def test_tspin_detection():
    # T-spin double slot: row 0 full except x=2, row 1 full except x=1..3, overhang at (1, 2).
    board = [0] * 400
    for x in range(10):
        if x != 2:
            board[0 * 10 + x] = 1
        if x not in (1, 2, 3):
            board[1 * 10 + x] = 1
    board[2 * 10 + 1] = 1
    piece = ActivePiece(PieceType.T, 2, 1, 0)  # pointing down: cells (1,1) (2,1) (3,1) (2,0)
    assert E.detect_spin(tuple(board), piece, True, 0) is E.SpinKind.FULL
    assert E.detect_spin(tuple(board), piece, False, 0) is E.SpinKind.NONE
    board[2 * 10 + 1] = 0  # only 2 corners occupied now
    assert E.detect_spin(tuple(board), piece, True, 0) is E.SpinKind.NONE


def test_hash_is_stable():
    s = E.new_game(zen(seed=42))
    assert E.full_state_hash(s) == E.full_state_hash(replace(s))
    assert E.full_state_hash(s) != E.full_state_hash(E.step(s))
