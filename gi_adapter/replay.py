"""Read complete closed-loop episodes recorded at HandsOn policy decisions."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

HORIZON = 30
DIM = 52
VIEWS = ("front", "wrist_left", "wrist_right")


def observation(path):
    with np.load(path, allow_pickle=False) as packet:
        return {key: packet[key] for key in ("state", "prompt", *VIEWS)}


def pad(actions, horizon):
    return np.pad(actions, ((0, horizon - len(actions)), (0, 0)), mode="edge")


@dataclass(frozen=True)
class Decision:
    observation: Path
    proposed: np.ndarray | None
    executed: int
    offset: int


@dataclass(frozen=True)
class Episode:
    task: str
    seed: int
    decisions: list[Decision]
    commands: np.ndarray
    success: bool


def read_episodes(paths, replan_steps):
    seen = set()
    for path in paths:
        path = Path(path).resolve()
        report = json.loads((path / "result.json").read_text())
        episode_id = (report["task"], report["seed"])
        if report["result"] == "aborted":
            continue
        if episode_id in seen:
            raise ValueError(f"Duplicate task/seed {episode_id}: {path}")
        seen.add(episode_id)
        commands = np.load(path / "commands.npy", allow_pickle=False)
        if (
            report["result"] not in {"success", "failure", "timeout", "budget"}
            or commands.shape != (report["steps"], DIM)
            or not np.isfinite(commands).all()
            or not len(commands)
        ):
            raise ValueError(f"Invalid completed episode: {path}")
        decisions = []
        offset = 0
        for index, summary in enumerate(report["decisions"]):
            folder = path / "experience" / str(index)
            entry = json.loads((folder / "result.json").read_text())
            end = int(summary["executed"])
            steps = end - offset
            terminal = index == len(report["decisions"]) - 1
            if (
                entry["diagnostic"]
                or entry["decision"] != index
                or entry["prefix_steps"] != offset
                or not 0 < steps <= replan_steps
                or (not terminal and steps != replan_steps)
                or end > len(commands)
            ):
                raise ValueError(f"Invalid decision or replan length: {folder}")
            if entry["intervention"]:
                # The teacher's original proposal is unavailable in BoNFlywheel replay.
                # A complete executed prefix still defines the exact critic action.
                proposed = commands[offset:end] if steps == replan_steps else None
            else:
                candidates = np.load(folder / "candidates.npy", allow_pickle=False)
                proposed = candidates[summary["candidate"], :replan_steps]
                if proposed.shape != (replan_steps, DIM) or not np.isfinite(proposed).all():
                    raise ValueError(f"Missing proposed EEF52 chunk: {folder}")
                if not np.array_equal(proposed[:steps], commands[offset:end]):
                    raise ValueError(f"Chosen candidate differs from executed commands: {folder}")
            decisions.append(Decision(folder / "observation.npz", proposed, steps, offset))
            offset = end
        if not decisions or offset != len(commands):
            raise ValueError(f"Incomplete episode: {path}")
        yield Episode(*episode_id, decisions, commands, report["result"] == "success")


def return_targets(episode, discount):
    """GI's -1 per control step, zero on success, finite HandsOn episode budget."""
    rewards = np.full(len(episode.commands), -1.0, dtype=np.float32)
    if episode.success:
        rewards[-1] = 0.0
    returns = np.empty_like(rewards)
    value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        value = float(rewards[index]) + discount * value
        returns[index] = value
    for index, decision in enumerate(episode.decisions):
        terminal = index == len(episode.decisions) - 1
        step_discount = discount**decision.executed
        start = decision.offset
        chunk = rewards[start : start + decision.executed]
        reward = float(chunk @ (discount ** np.arange(len(chunk))))
        yield reward, 0.0 if terminal else step_discount, returns[start]


@dataclass(frozen=True)
class Branch:
    action: np.ndarray
    executed: int
    total_steps: int
    success: bool


def read_branches(paths, replan_steps):
    """Read evaluated BoNFlywheel branches, with the recorded continuation's return."""
    for path in paths:
        report = json.loads((path / "result.json").read_text())
        if report["diagnostic"]:
            continue
        candidates = np.load(path / "candidates.npy", allow_pickle=False)
        branches = []
        for row in report["branches"]:
            outcome = row.get("termination", row["result"])
            # The old collector also used "failure" for exhausted evaluation budgets.
            if outcome == "failure" and "termination" not in row and not row.get("end_info", {}).get("failed"):
                continue
            steps = row["steps"]
            if outcome not in {"success", "failure"} or not 0 < steps <= replan_steps:
                continue
            continuation = row["continuation_steps"]
            if continuation and steps != replan_steps:
                raise ValueError(f"Unexpected branch replan length: {path}")
            action = candidates[row["branch"], :replan_steps]
            if action.shape != (replan_steps, DIM) or not np.isfinite(action).all():
                raise ValueError(f"Invalid executed branch candidate: {path}")
            branches.append(Branch(action, steps, steps + continuation, outcome == "success"))
        if branches:
            yield path / "observation.npz", report["task"], report["seed"], branches


def time_return(steps, success, discount):
    penalized_steps = steps - int(success)
    return -(1.0 - discount**penalized_steps) / (1.0 - discount)
