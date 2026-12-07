"""Record GI replay from the native HandsOn executor at policy decision boundaries."""
import json

import numpy as np


class GIReplay:
    def __init__(self, folder, task, seed, prompt):
        self.folder = folder / "gi_replay"
        self.task, self.seed, self.prompt = task, seed, prompt
        self.rows = []
        self.commands = []

    def record(self, state, images, actions, executed):
        index = len(self.rows)
        offset = self.rows[-1]["executed"] if self.rows else 0
        decision = self.folder / "experience" / str(index)
        decision.mkdir(parents=True)
        np.savez_compressed(
            decision / "observation.npz",
            state=state, front=images["main"], wrist_left=images["wrist_left"],
            wrist_right=images["wrist_right"], prompt=self.prompt,
        )
        np.save(decision / "candidates.npy", actions[None])
        (decision / "result.json").write_text(json.dumps(dict(
            diagnostic=False, decision=index, prefix_steps=offset, intervention=False,
        )) + "\n")
        self.rows.append(dict(candidate=0, executed=executed))
        self.commands.append(actions[:executed - offset])

    def finish(self, result):
        info = result["native_return"]["info"]
        if info.get("manual_reset") or not result["complete_native_episode"]:
            outcome = "aborted"
        elif result["success"]:
            outcome = "success"
        elif result["native_return"]["truncated"] or info.get("time_limit_reached"):
            outcome = "timeout"
        elif result["native_return"]["terminated"] or info.get("failed"):
            outcome = "failure"
        else:
            outcome = "budget"
        np.save(self.folder / "commands.npy", np.concatenate(self.commands))
        (self.folder / "result.json").write_text(json.dumps(dict(
            task=self.task, seed=self.seed, steps=result["steps"], result=outcome, decisions=self.rows,
        )) + "\n")
