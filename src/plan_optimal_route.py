from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROWS = 6
WINDOW_WIDTH = 8
ROW_NAMES = ["A", "B", "C", "D", "E", "F"]


@dataclass
class RouteStep:
    step: int
    depth: int
    row_name: str
    action: str
    reward: str
    shovels_used: int
    bombs_after: int
    rockets_after: int


@dataclass
class PlannerState:
    left_edge: int
    bombs: int
    rockets: int
    chest_opened: int


def normalize_label(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        if value in {"0", "1", "2"}:
            return int(value)
    return value


def tile_cost(label: Any) -> int:
    label = normalize_label(label)
    if label == 2:
        return 2
    if label in (1, "1B", "1R", "1S_blue", "1S_gold"):
        return 1
    if label in (0, "C"):
        return 0
    return 1


def load_map(path: Path) -> list[list[Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    matrix = payload["map"] if isinstance(payload, dict) and "map" in payload else payload
    if len(matrix) != ROWS:
        raise ValueError(f"Expected {ROWS} rows in map, found {len(matrix)}")
    cols = len(matrix[0])
    if any(len(r) != cols for r in matrix):
        raise ValueError("All rows must have equal length")
    return [[normalize_label(v) for v in row] for row in matrix]


def apply_verified_overrides(matrix: list[list[Any]], verified_dir: Path) -> None:
    if not verified_dir.exists():
        return
    cols = len(matrix[0])
    for p in sorted(verified_dir.glob("snippet_*.json")):
        m = re.match(r"snippet_(\d+)\.json$", p.name)
        if not m:
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            rows = payload.get("rows")
            col_data = payload.get("columns", {})
            start = int(col_data.get("start", -1))
            count = int(col_data.get("count", 0))
            if start < 0 or count <= 0:
                continue
            if not isinstance(rows, list) or len(rows) != ROWS:
                continue
            for r in range(ROWS):
                if not isinstance(rows[r], list) or len(rows[r]) < count:
                    continue
                for c in range(count):
                    gc = start + c
                    if 0 <= gc < cols:
                        matrix[r][gc] = normalize_label(rows[r][c])
        except Exception:
            continue


def make_initial_cleared(matrix: list[list[Any]]) -> list[list[bool]]:
    return [[tile_cost(matrix[r][c]) == 0 for c in range(len(matrix[0]))] for r in range(ROWS)]


def advance_left_edge(cleared: list[list[bool]], left_edge: int, max_col: int) -> int:
    cur = left_edge
    while cur < max_col:
        if all(cleared[r][cur] for r in range(ROWS)):
            cur += 1
        else:
            break
    return cur


def bomb_cells(center_r: int, center_c: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pattern = {0: 2, 1: 1, -1: 1, 2: 0, -2: 0}
    for dc, radius in pattern.items():
        c = center_c + dc
        for dr in range(-radius, radius + 1):
            r = center_r + dr
            out.append((r, c))
    return out


def chest_reward(mode: str, chest_opened: int) -> str:
    if mode == "rocket":
        return "rocket"
    if mode == "bomb":
        return "bomb"
    if mode == "alternate":
        return "rocket" if (chest_opened % 2 == 0) else "bomb"
    return "rocket"


def collect_from_tile(label: Any, state: PlannerState, chest_mode: str) -> list[str]:
    rewards: list[str] = []
    norm = normalize_label(label)
    if norm == "1B":
        state.bombs += 1
        rewards.append("Bomb")
    elif norm == "1R":
        state.rockets += 1
        rewards.append("Rocket")
    elif norm == "C":
        cr = chest_reward(chest_mode, state.chest_opened)
        state.chest_opened += 1
        if cr == "rocket":
            state.rockets += 1
            rewards.append("Chest->Rocket")
        else:
            state.bombs += 1
            rewards.append("Chest->Bomb")
    return rewards


def apply_shovel(
    matrix: list[list[Any]],
    cleared: list[list[bool]],
    state: PlannerState,
    r: int,
    c: int,
    chest_mode: str,
) -> tuple[int, list[str], str]:
    if cleared[r][c]:
        return 0, [], "Shovel"

    label = matrix[r][c]
    cost = tile_cost(label)
    cleared[r][c] = True
    rewards = collect_from_tile(label, state, chest_mode)
    action_name = "Free Chest" if normalize_label(label) == "C" else "Shovel"
    return cost, rewards, action_name


def apply_bomb(
    matrix: list[list[Any]],
    cleared: list[list[bool]],
    state: PlannerState,
    center_r: int,
    center_c: int,
    chest_mode: str,
) -> tuple[int, list[str], str]:
    if state.bombs <= 0:
        return 10**9, [], "Bomb"
    state.bombs -= 1
    rewards: list[str] = []
    for r, c in bomb_cells(center_r, center_c):
        if r < 0 or r >= ROWS or c < 0 or c >= len(matrix[0]):
            continue
        if cleared[r][c]:
            continue
        cleared[r][c] = True
        rewards.extend(collect_from_tile(matrix[r][c], state, chest_mode))
    return 0, rewards, "Bomb"


def apply_rocket(
    matrix: list[list[Any]],
    cleared: list[list[bool]],
    state: PlannerState,
    row: int,
    left_edge: int,
    chest_mode: str,
) -> tuple[int, list[str], str]:
    if state.rockets <= 0:
        return 10**9, [], "Rocket"
    state.rockets -= 1
    rewards: list[str] = []
    start = left_edge
    end = min(len(matrix[0]), left_edge + WINDOW_WIDTH)
    for c in range(start, end):
        if cleared[row][c]:
            continue
        cleared[row][c] = True
        rewards.extend(collect_from_tile(matrix[row][c], state, chest_mode))
    return 0, rewards, "Rocket"


def clone_cleared(cleared: list[list[bool]]) -> list[list[bool]]:
    return [row[:] for row in cleared]


def best_action(
    matrix: list[list[Any]],
    cleared: list[list[bool]],
    state: PlannerState,
    chest_mode: str,
) -> tuple[str, int, int]:
    cols = len(matrix[0])
    start = state.left_edge
    end = min(cols, start + WINDOW_WIDTH)

    best_score = -10**18
    best_key = ("shovel", 0, start)

    def eval_candidate(kind: str, r: int, c: int) -> float:
        sim_state = PlannerState(state.left_edge, state.bombs, state.rockets, state.chest_opened)
        sim_cleared = clone_cleared(cleared)

        if kind == "shovel":
            cost, rewards, _ = apply_shovel(matrix, sim_cleared, sim_state, r, c, chest_mode)
            consume_penalty = 0.0
        elif kind == "bomb":
            cost, rewards, _ = apply_bomb(matrix, sim_cleared, sim_state, r, c, chest_mode)
            consume_penalty = 3.5
        else:
            cost, rewards, _ = apply_rocket(matrix, sim_cleared, sim_state, r, state.left_edge, chest_mode)
            consume_penalty = 2.5

        if cost >= 10**8:
            return -10**18

        new_left = advance_left_edge(sim_cleared, sim_state.left_edge, cols)
        depth_gain = new_left - state.left_edge

        inv_gain = (sim_state.bombs - state.bombs) * 1.4 + (sim_state.rockets - state.rockets) * 1.8
        star_bonus = 0.15 * sum(1 for x in rewards if x in {"Chest->Rocket", "Chest->Bomb"})
        score = depth_gain * 120.0 + inv_gain * 14.0 + star_bonus - cost * 6.0 - consume_penalty
        return score

    for r in range(ROWS):
        for c in range(start, end):
            if not cleared[r][c]:
                s = eval_candidate("shovel", r, c)
                if s > best_score:
                    best_score = s
                    best_key = ("shovel", r, c)

    if state.bombs > 0:
        for r in range(ROWS):
            for c in range(start, end):
                s = eval_candidate("bomb", r, c)
                if s > best_score:
                    best_score = s
                    best_key = ("bomb", r, c)

    if state.rockets > 0:
        for r in range(ROWS):
            s = eval_candidate("rocket", r, start)
            if s > best_score:
                best_score = s
                best_key = ("rocket", r, start)

    return best_key


def plan_route(
    matrix: list[list[Any]],
    target_depth: int,
    max_steps: int,
    chest_mode: str,
) -> tuple[list[RouteStep], int, int, int]:
    cols = len(matrix[0])
    target_col = min(cols, max(1, target_depth))

    cleared = make_initial_cleared(matrix)
    state = PlannerState(left_edge=0, bombs=0, rockets=0, chest_opened=0)
    state.left_edge = advance_left_edge(cleared, state.left_edge, cols)

    steps: list[RouteStep] = []
    shovel_used = 0

    for i in range(1, max_steps + 1):
        if state.left_edge >= target_col:
            break

        kind, r, c = best_action(matrix, cleared, state, chest_mode)
        if kind == "shovel":
            cost, rewards, action_name = apply_shovel(matrix, cleared, state, r, c, chest_mode)
            depth_col = c + 1
        elif kind == "bomb":
            cost, rewards, action_name = apply_bomb(matrix, cleared, state, r, c, chest_mode)
            depth_col = c + 1
        else:
            cost, rewards, action_name = apply_rocket(matrix, cleared, state, r, state.left_edge, chest_mode)
            depth_col = min(cols, state.left_edge + WINDOW_WIDTH)

        if cost >= 10**8:
            break

        shovel_used += cost
        state.left_edge = advance_left_edge(cleared, state.left_edge, cols)

        reward_text = ", ".join(rewards)
        steps.append(
            RouteStep(
                step=i,
                depth=depth_col,
                row_name=ROW_NAMES[r],
                action=action_name,
                reward=reward_text,
                shovels_used=shovel_used,
                bombs_after=state.bombs,
                rockets_after=state.rockets,
            )
        )

    return steps, shovel_used, state.left_edge, target_col


def print_table(steps: list[RouteStep]) -> None:
    print("Step\tDepth\tRow\tAction\tReward\tShovelsUsed\tBombs\tRockets")
    for s in steps:
        print(
            f"{s.step}\t{s.depth}\t{s.row_name}\t{s.action}\t{s.reward}\t"
            f"{s.shovels_used}\t{s.bombs_after}\t{s.rockets_after}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plan a shovel-efficient route using shovels, bombs, and rockets"
    )
    parser.add_argument("--map-json", default="map_manual_verified.json")
    parser.add_argument("--verified-dir", default="verified_snippets_truth")
    parser.add_argument("--target-depth", type=int, default=50, help="Target absolute column depth (1-based)")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--chest-reward",
        default="rocket",
        choices=["rocket", "bomb", "alternate"],
        help="Deterministic chest reward model",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to save planned steps as JSON")
    args = parser.parse_args()

    matrix = load_map(Path(args.map_json))
    apply_verified_overrides(matrix, Path(args.verified_dir))

    steps, shovels, reached_col, target_col = plan_route(
        matrix,
        target_depth=args.target_depth,
        max_steps=args.max_steps,
        chest_mode=args.chest_reward,
    )

    print_table(steps)
    print()
    print(f"Reached depth: {reached_col}/{target_col}")
    print(f"Total steps: {len(steps)}")
    print(f"Total shovels used: {shovels}")
    eff = (reached_col / max(1, shovels)) if shovels > 0 else 0.0
    print(f"Depth per shovel: {eff:.3f}")

    if args.output_json:
        payload = {
            "target_depth": target_col,
            "reached_depth": reached_col,
            "total_steps": len(steps),
            "total_shovels": shovels,
            "depth_per_shovel": eff,
            "steps": [s.__dict__ for s in steps],
        }
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
