from __future__ import annotations

import argparse
import heapq
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROWS = 6
WINDOW_WIDTH = 8
SPAN = WINDOW_WIDTH + 2  # include bomb reach (+/-2)
ROW_NAMES = ["A", "B", "C", "D", "E", "F"]


@dataclass(frozen=True)
class State:
    left_edge: int
    bombs: int
    rockets: int
    chest_opened: int
    mask: int


@dataclass
class StepRecord:
    depth: int
    row_name: str
    action: str
    reward: str
    shovels_used: int
    bombs_after: int
    rockets_after: int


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
        raise ValueError(f"Expected {ROWS} rows, found {len(matrix)}")
    cols = len(matrix[0])
    if cols <= 0 or any(len(row) != cols for row in matrix):
        raise ValueError("Map rows must all have equal positive length")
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


class Planner:
    def __init__(self, matrix: list[list[Any]], chest_mode: str = "alternate") -> None:
        self.map = matrix
        self.period = len(matrix[0])
        self.chest_mode = chest_mode

    def label_at(self, row: int, abs_col: int) -> Any:
        return self.map[row][abs_col % self.period]

    def bit_index(self, row: int, offset: int) -> int:
        return offset * ROWS + row

    def mask_has(self, mask: int, row: int, offset: int) -> bool:
        return ((mask >> self.bit_index(row, offset)) & 1) == 1

    def mask_set(self, mask: int, row: int, offset: int) -> int:
        return mask | (1 << self.bit_index(row, offset))

    def build_initial_mask(self, left_edge: int = 0) -> int:
        mask = 0
        for off in range(SPAN):
            abs_col = left_edge + off
            for r in range(ROWS):
                if self.label_at(r, abs_col) == 0:
                    mask = self.mask_set(mask, r, off)
        return mask

    def is_cleared(self, state: State, row: int, abs_col: int) -> bool:
        if abs_col < state.left_edge:
            return True
        off = abs_col - state.left_edge
        if off < 0:
            return True
        if off >= SPAN:
            return False
        return self.mask_has(state.mask, row, off)

    def set_cleared(self, state: State, row: int, abs_col: int) -> State:
        off = abs_col - state.left_edge
        if off < 0 or off >= SPAN:
            return state
        return State(
            left_edge=state.left_edge,
            bombs=state.bombs,
            rockets=state.rockets,
            chest_opened=state.chest_opened,
            mask=self.mask_set(state.mask, row, off),
        )

    def is_column_fully_cleared(self, state: State, abs_col: int) -> bool:
        for r in range(ROWS):
            if not self.is_cleared(state, r, abs_col):
                return False
        return True

    def advance_left_edge(self, state: State) -> State:
        cur = state
        while self.is_column_fully_cleared(cur, cur.left_edge):
            new_mask = cur.mask >> ROWS
            new_left = cur.left_edge + 1
            far_off = SPAN - 1
            far_col = new_left + far_off
            for r in range(ROWS):
                if self.label_at(r, far_col) == 0:
                    new_mask |= 1 << self.bit_index(r, far_off)
            cur = State(
                left_edge=new_left,
                bombs=cur.bombs,
                rockets=cur.rockets,
                chest_opened=cur.chest_opened,
                mask=new_mask,
            )
        return cur

    def chest_drop(self, chest_opened: int) -> str:
        if self.chest_mode == "rocket":
            return "rocket"
        if self.chest_mode == "bomb":
            return "bomb"
        return "rocket" if (chest_opened % 2 == 0) else "bomb"

    def collect_rewards(self, state: State, cleared_cells: list[tuple[int, int]]) -> tuple[State, list[str]]:
        bombs = state.bombs
        rockets = state.rockets
        chest_opened = state.chest_opened
        rewards: list[str] = []

        for r, c in cleared_cells:
            label = self.label_at(r, c)
            if label == "1B":
                bombs += 1
                rewards.append("Bomb")
            elif label == "1R":
                rockets += 1
                rewards.append("Rocket")
            elif label == "C":
                drop = self.chest_drop(chest_opened)
                chest_opened += 1
                if drop == "rocket":
                    rockets += 1
                    rewards.append("Chest->Rocket")
                else:
                    bombs += 1
                    rewards.append("Chest->Bomb")

        next_state = State(
            left_edge=state.left_edge,
            bombs=bombs,
            rockets=rockets,
            chest_opened=chest_opened,
            mask=state.mask,
        )
        return next_state, rewards

    def apply_shovel(self, state: State, row: int, abs_col: int) -> tuple[State, int, str, list[str], int]:
        if self.is_cleared(state, row, abs_col):
            return state, 0, "Shovel", [], abs_col + 1

        label = self.label_at(row, abs_col)
        cost = tile_cost(label)
        s2 = self.set_cleared(state, row, abs_col)
        s3, rewards = self.collect_rewards(s2, [(row, abs_col)])
        s4 = self.advance_left_edge(s3)
        action = "Free Chest" if label == "C" else "Shovel"
        return s4, cost, action, rewards, abs_col + 1

    def apply_bomb(self, state: State, row: int, abs_col: int) -> tuple[State, int, str, list[str], int] | None:
        if state.bombs <= 0:
            return None

        pattern = {0: 2, -1: 1, 1: 1, -2: 0, 2: 0}
        cells: list[tuple[int, int]] = []
        for dc, radius in pattern.items():
            c = abs_col + dc
            for dr in range(-radius, radius + 1):
                r = row + dr
                if r < 0 or r >= ROWS:
                    continue
                if c < state.left_edge or c > state.left_edge + (SPAN - 1):
                    continue
                if self.is_cleared(state, r, c):
                    continue
                cells.append((r, c))

        if not cells:
            return None

        s2 = State(
            left_edge=state.left_edge,
            bombs=state.bombs - 1,
            rockets=state.rockets,
            chest_opened=state.chest_opened,
            mask=state.mask,
        )
        for r, c in cells:
            s2 = self.set_cleared(s2, r, c)
        s3, rewards = self.collect_rewards(s2, cells)
        s4 = self.advance_left_edge(s3)
        return s4, 0, "Bomb", rewards, abs_col + 1

    def apply_rocket(self, state: State, row: int) -> tuple[State, int, str, list[str], int] | None:
        if state.rockets <= 0:
            return None

        cells: list[tuple[int, int]] = []
        for off in range(WINDOW_WIDTH):
            c = state.left_edge + off
            if self.is_cleared(state, row, c):
                continue
            cells.append((row, c))

        if not cells:
            return None

        s2 = State(
            left_edge=state.left_edge,
            bombs=state.bombs,
            rockets=state.rockets - 1,
            chest_opened=state.chest_opened,
            mask=state.mask,
        )
        for r, c in cells:
            s2 = self.set_cleared(s2, r, c)
        s3, rewards = self.collect_rewards(s2, cells)
        s4 = self.advance_left_edge(s3)
        return s4, 0, "Rocket", rewards, state.left_edge + WINDOW_WIDTH

    def neighbors(self, state: State) -> list[tuple[State, int, int, StepRecord]]:
        out: list[tuple[State, int, int, StepRecord]] = []

        first_block = state.left_edge
        while first_block < state.left_edge + WINDOW_WIDTH and self.is_column_fully_cleared(state, first_block):
            first_block += 1
        if first_block >= state.left_edge + WINDOW_WIDTH:
            first_block = state.left_edge

        shovel_cols = set()
        for c in range(first_block, min(state.left_edge + WINDOW_WIDTH, first_block + 2)):
            shovel_cols.add(c)

        for r in range(ROWS):
            for c in sorted(shovel_cols):
                if self.is_cleared(state, r, c):
                    continue
                ns, cost, action, rewards, depth = self.apply_shovel(state, r, c)
                out.append((ns, cost, depth, StepRecord(depth, ROW_NAMES[r], action, ", ".join(rewards), 0, ns.bombs, ns.rockets)))

        if state.bombs > 0:
            bomb_cols = set()
            for c in range(max(state.left_edge, first_block - 1), min(state.left_edge + WINDOW_WIDTH, first_block + 3)):
                bomb_cols.add(c)
            for r in range(ROWS):
                for c in sorted(bomb_cols):
                    res = self.apply_bomb(state, r, c)
                    if res is None:
                        continue
                    ns, cost, action, rewards, depth = res
                    out.append((ns, cost, depth, StepRecord(depth, ROW_NAMES[r], action, ", ".join(rewards), 0, ns.bombs, ns.rockets)))

        if state.rockets > 0:
            for r in range(ROWS):
                res = self.apply_rocket(state, r)
                if res is None:
                    continue
                ns, cost, action, rewards, depth = res
                out.append((ns, cost, depth, StepRecord(depth, ROW_NAMES[r], action, ", ".join(rewards), 0, ns.bombs, ns.rockets)))

        return out

    def lookahead_score(self, state: State, depth_limit: int) -> float:
        if depth_limit <= 0:
            return 0.0
        best = 0.0
        for ns, cost, _, _rec in self.neighbors(state):
            gain = ns.left_edge - state.left_edge
            score = gain * 10.0 - cost * 2.0 + self.lookahead_score(ns, depth_limit - 1)
            if score > best:
                best = score
        return best


def reconstruct_steps(
    goal: State,
    start: State,
    parent: dict[State, tuple[State, StepRecord]],
    gscore: dict[State, int],
) -> list[StepRecord]:
    path: list[StepRecord] = []
    cur = goal
    while cur != start:
        prev, rec = parent[cur]
        rec.shovels_used = gscore[cur]
        path.append(rec)
        cur = prev
    path.reverse()
    return path


def run_astar(
    planner: Planner,
    target_depth: int,
    max_nodes: int,
    lookahead_depth: int,
    branch_width: int,
) -> tuple[list[StepRecord], int, int, int]:
    start = State(left_edge=0, bombs=0, rockets=0, chest_opened=0, mask=planner.build_initial_mask(0))
    start = planner.advance_left_edge(start)

    open_heap: list[tuple[float, float, int, State]] = []
    counter = 0
    heapq.heappush(open_heap, (0.0, 0.0, counter, start))

    gscore: dict[State, int] = {start: 0}
    parent: dict[State, tuple[State, StepRecord]] = {}

    best_state = start
    expanded = 0

    while open_heap and expanded < max_nodes:
        _f, _secondary, _id, cur = heapq.heappop(open_heap)
        expanded += 1

        if cur.left_edge > best_state.left_edge or (
            cur.left_edge == best_state.left_edge and gscore[cur] < gscore.get(best_state, 10**9)
        ):
            best_state = cur

        if cur.left_edge >= target_depth:
            steps = reconstruct_steps(cur, start, parent, gscore)
            return steps, gscore[cur], cur.left_edge, expanded

        cur_g = gscore[cur]
        neigh = planner.neighbors(cur)

        ranked: list[tuple[float, State, int, StepRecord]] = []
        for ns, cost, _depth, rec in neigh:
            la = planner.lookahead_score(ns, lookahead_depth)
            ranked.append((la, ns, cost, rec))
        ranked.sort(key=lambda x: x[0], reverse=True)

        for _la, ns, cost, rec in ranked[: max(1, branch_width)]:
            ng = cur_g + cost
            if ns not in gscore or ng < gscore[ns]:
                gscore[ns] = ng
                parent[ns] = (cur, rec)
                remaining = max(0, target_depth - ns.left_edge)
                h = 0.0  # admissible lower bound for shovel cost
                counter += 1
                secondary = -ns.left_edge
                heapq.heappush(open_heap, (ng + h, secondary, counter, ns))

    steps = reconstruct_steps(best_state, start, parent, gscore) if best_state != start else []
    return steps, gscore.get(best_state, 0), best_state.left_edge, expanded


def print_table(steps: list[StepRecord]) -> None:
    print("Step\tDepth\tRow\tAction\tReward\tShovelsUsed\tBombs\tRockets")
    for i, s in enumerate(steps, start=1):
        print(
            f"{i}\t{s.depth}\t{s.row_name}\t{s.action}\t{s.reward}\t"
            f"{s.shovels_used}\t{s.bombs_after}\t{s.rockets_after}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="A* route planner with depth-search lookahead")
    parser.add_argument("--map-json", default="map_manual_verified.json")
    parser.add_argument("--verified-dir", default="verified_snippets_truth")
    parser.add_argument("--target-depth", type=int, default=50)
    parser.add_argument("--max-nodes", type=int, default=12000)
    parser.add_argument("--lookahead-depth", type=int, default=1)
    parser.add_argument("--branch-width", type=int, default=24)
    parser.add_argument("--chest-reward", choices=["rocket", "bomb", "alternate"], default="alternate")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    matrix = load_map(Path(args.map_json))
    apply_verified_overrides(matrix, Path(args.verified_dir))

    planner = Planner(matrix, chest_mode=args.chest_reward)
    steps, shovels, reached, expanded = run_astar(
        planner=planner,
        target_depth=args.target_depth,
        max_nodes=args.max_nodes,
        lookahead_depth=max(0, args.lookahead_depth),
        branch_width=max(1, args.branch_width),
    )

    print_table(steps)
    print()
    print(f"Expanded nodes: {expanded}")
    print(f"Reached depth: {reached}/{args.target_depth}")
    print(f"Total steps: {len(steps)}")
    print(f"Total shovels used: {shovels}")
    efficiency = (reached / shovels) if shovels > 0 else 0.0
    print(f"Depth per shovel: {efficiency:.3f}")

    if args.output_json:
        payload = {
            "target_depth": args.target_depth,
            "reached_depth": reached,
            "total_steps": len(steps),
            "total_shovels": shovels,
            "depth_per_shovel": efficiency,
            "expanded_nodes": expanded,
            "steps": [
                {
                    "step": i,
                    "depth": s.depth,
                    "row": s.row_name,
                    "action": s.action,
                    "reward": s.reward,
                    "shovels_used": s.shovels_used,
                    "bombs_after": s.bombs_after,
                    "rockets_after": s.rockets_after,
                }
                for i, s in enumerate(steps, start=1)
            ],
        }
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
