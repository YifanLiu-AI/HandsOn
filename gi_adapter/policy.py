"""Reuse the official HandsOn π0.5 checkpoint, normalization and flow matcher."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from handson.policies.adapters.pi05 import Policy as HandsOnPolicy
from openpi.models.model import Observation, preprocess_observation
from openpi.models.pi0 import make_attn_mask
from openpi.shared.nnx_utils import module_jit

from .replay import DIM, HORIZON, observation, pad, read_branches, read_episodes


def model_identity(args):
    return {key: str(getattr(args, key).resolve()) for key in ("checkpoint", "normalization", "tokenizer")}


def prefix_representation(model, obs):
    """Match GI's PaliGemma hidden states and mean pooling."""
    obs = preprocess_observation(None, obs, train=False)
    tokens, mask, ar_mask = model.embed_prefix(obs)
    (hidden, _), _ = model.PaliGemma.llm(
        [tokens, None], mask=make_attn_mask(mask, ar_mask), positions=jnp.cumsum(mask, axis=1) - 1
    )
    return hidden.astype(jnp.float32).mean(axis=1)


class Policy:
    def __init__(self, args):
        args.model = "pi05"
        self.native = HandsOnPolicy(args)
        self.policy = self.native.policy
        self.model = self.policy._model
        if args.head:
            with np.load(args.head, allow_pickle=False) as head:
                for key, expected in model_identity(args).items():
                    if str(head[key]) != expected:
                        raise ValueError(f"Policy head requires the original {key}")
                for key in ("kernel", "bias"):
                    getattr(self.model.action_out_proj, key).value = jnp.asarray(head[key])
            self.policy._sample_actions = module_jit(self.model.sample_actions)
        graph, state = nnx.split(self.model)
        self.encode_prefix = jax.jit(
            lambda params, obs: prefix_representation(nnx.merge(graph, params), obs)
        )
        self.prefix_params = state

    def transform(self, obs, actions=None):
        packet = {
            "state": obs["state"],
            "prompt": str(obs["prompt"]),
            "base": obs["front"],
            "wrist_left": obs["wrist_left"],
            "wrist_right": obs["wrist_right"],
        }
        if actions is not None:
            packet["actions"] = actions
        return self.policy._input_transform(packet)

    def features(self, obs):
        packet = self.transform(obs)
        batched = jax.tree.map(lambda value: jnp.asarray(value)[None], packet)
        prefix = self.encode_prefix(self.prefix_params, Observation.from_dict(batched))[0]
        return {"state": np.asarray(batched["state"][0], dtype=np.float32),
                "prefix_embedding": np.asarray(prefix, dtype=np.float32)}

    def critic_actions(self, obs, candidates, horizon):
        candidates = np.asarray(candidates, dtype=np.float32)
        if (
            candidates.ndim != 3 or not len(candidates) or candidates.shape[1] < horizon
            or candidates.shape[2] != DIM or not np.isfinite(candidates).all()
        ):
            raise ValueError(f"Expected EEF52 candidate pool covering {horizon} control steps")
        # The checkpoint owns the quantile transform and clipping used in both paths.
        return self.transform(obs, candidates[:, :horizon])["actions"]

    def sample_candidates(self, obs, seed, count, batch_size):
        features = self.transform(obs)
        native = self.policy
        noise = np.random.default_rng(seed).standard_normal((count, HORIZON, DIM)).astype(np.float32)
        chunks = []
        for start in range(0, count, batch_size):
            sample = jnp.asarray(noise[start : start + batch_size])
            batch = jax.tree.map(lambda value: jnp.repeat(jnp.asarray(value)[None], len(sample), axis=0), features)
            actions = native._sample_actions(
                jax.random.key(0), Observation.from_dict(batch), noise=sample, **native._sample_kwargs
            )
            chunks.extend(
                native._output_transform({"state": features["state"], "actions": action})["actions"]
                for action in np.asarray(actions)
            )
        return np.stack(chunks)

    def predict(self, state, images, prompt, seed):
        return self.native.predict(state, images, prompt, seed)


def train(args):
    examples = []
    for episode in read_episodes(args.episodes, args.replan_steps):
        if episode.success:
            for decision in episode.decisions:
                action = episode.commands[decision.offset : decision.offset + HORIZON]
                examples.append((decision.observation, pad(action, HORIZON)))
    for path, _, _, branches in read_branches(args.branches, args.replan_steps):
        examples.extend((path, pad(branch.action[:branch.executed], HORIZON)) for branch in branches if branch.success)
    for path in args.expert:
        with np.load(path, allow_pickle=False) as packet:
            action = packet["actions"]
        if action.ndim != 2 or not 0 < len(action) <= HORIZON or action.shape[1] != DIM or not np.isfinite(action).all():
            raise ValueError(f"Invalid expert EEF52 chunk: {path}")
        examples.append((path, pad(action, HORIZON)))
    if not examples:
        raise ValueError("FSFT requires successful episodes, labeled successful branches or expert examples")
    policy = Policy(args)
    # The last projection is the only trainable layer, so its exact gradient
    # needs the frozen expert's activations but no backward pass through the VLA.
    projection = policy.model.action_out_proj
    head_graph, head = nnx.split(projection)
    head = jax.tree.map(lambda value: value.astype(jnp.float32), head)
    graph, frozen = nnx.split(policy.model)
    tx = optax.adam(args.lr)
    opt_state = tx.init(head)

    @jax.jit
    def encode(params, key, obs, actions):
        model = nnx.merge(graph, params)
        return model.flow_matching_features(key, obs, actions, train=True)

    @jax.jit
    def update(params, opt_state, features, target):
        def loss_fn(current):
            output = nnx.merge(head_graph, current)(features)
            return jnp.mean(jnp.square(output - target))

        loss, gradients = jax.value_and_grad(loss_fn)(params)
        delta, opt_state = tx.update(gradients, opt_state, params)
        return optax.apply_updates(params, delta), opt_state, loss

    rng = np.random.default_rng(args.seed)
    key = jax.random.key(args.seed)
    for step in range(args.steps):
        batch = []
        for index in rng.integers(len(examples), size=args.batch_size):
            path, actions = examples[index]
            batch.append(policy.transform(observation(path), actions))
        packet = jax.tree.map(lambda *items: jnp.asarray(np.stack(items)), *batch)
        features, target = encode(frozen, jax.random.fold_in(key, step), Observation.from_dict(packet), packet["actions"])
        head, opt_state, loss = update(head, opt_state, features, target)
        loss = float(loss)
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite FSFT loss at step {step + 1}")
        print(f"step={step + 1} loss={loss:.6f}", flush=True)
    head = head.to_pure_dict()
    with args.output.open("xb") as stream:
        np.savez(stream, **model_identity(args), examples=len(examples), steps=args.steps, **head)
