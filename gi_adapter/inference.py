"""Rank HandsOn candidate actions and expose the native policy HTTP protocol."""
from http.server import HTTPServer
import json

import numpy as np

from handson.policies.profiles import PROFILES
from handson.policies.server import handler_for

from .policy import Policy, model_identity
from .replay import observation


class RankedPolicy:
    def __init__(self, args, policy):
        from .critic import Critic

        self.policy = policy
        self.critic = Critic(args.rm)
        self.layout = self.critic.layout
        self.n = getattr(args, "candidates", 1)
        self.batch_size = getattr(args, "candidate_batch_size", 1)
        if model_identity(args) != self.layout.model:
            raise ValueError("RM requires the checkpoint, normalization and tokenizer used to encode its replay")
        replan = getattr(args, "replan_steps", self.layout.replan_steps)
        if replan != self.layout.replan_steps:
            raise ValueError(f"RM requires collector --replan-steps {self.layout.replan_steps}")

    def score(self, obs, candidates):
        feature = self.policy.features(obs)
        repeated = {key: np.repeat(value[None], len(candidates), axis=0) for key, value in feature.items()}
        actions = self.policy.critic_actions(obs, candidates, self.layout.replan_steps)
        return self.critic.score(repeated, actions)

    def predict(self, state, images, prompt, seed):
        if self.n == 1:
            return self.policy.predict(state, images, prompt, seed)
        obs = dict(state=state, prompt=prompt, **images)
        candidates = self.policy.sample_candidates(obs, seed, self.n, self.batch_size)
        scores = self.score(obs, candidates)
        return candidates[np.argmax(scores)]


def sample(args):
    policy = Policy(args)
    obs = observation(args.observation)
    actions = policy.sample_candidates(obs, args.seed, args.candidates, args.candidate_batch_size)
    with args.output.open("xb") as stream:
        np.save(stream, actions)
    print(json.dumps({"candidates": len(actions), "shape": actions.shape}))


def score(args):
    policy = Policy(args)
    ranked = RankedPolicy(args, policy)
    candidates = np.load(args.actions, allow_pickle=False)
    scores = ranked.score(observation(args.observation), candidates)
    best = int(np.argmax(scores))
    with args.output.open("xb") as stream:
        np.savez(stream, scores=scores, best_index=best, actions=candidates[best])
    print(json.dumps(dict(scores=scores.tolist(), best_index=best)))


def serve(args):
    if args.candidates > 1 and not args.rm:
        raise ValueError("--candidates > 1 requires --rm")
    policy = Policy(args)
    backend = RankedPolicy(args, policy) if args.rm else policy
    metadata = dict(
        PROFILES["pi05"].metadata(), model="pi05", **model_identity(args),
        head=str(args.head) if args.head else None, rm=str(args.rm) if args.rm else None,
        candidates=args.candidates, replan_steps=args.replan_steps,
        gi_record_replay=args.record_replay,
    )
    with HTTPServer((args.bind, args.port), handler_for(backend, "pi05", metadata, args.task)) as server:
        payload = json.dumps(metadata)
        if args.metadata_output:
            with args.metadata_output.open("x") as stream:
                stream.write(payload + "\n")
        print(payload, flush=True)
        server.serve_forever()
