"""Cache frozen HandsOn representations and train/score with GI's native Q/V updates."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from openpi.training import sharding
from src.rl.best_of_n.update_critic import (
    create_critic,
    flatten_action_horizon,
    init_state_action_critic_train_state,
    init_state_value_train_state,
    summarize_critic_values,
    train_q_step,
    train_value_step,
)
from src.rl.networks.bronet_critic import BroNetStateActionCritic, BroNetStateValue
from src.training.config import BestofNLearnerConfig, CriticTrainingConfig, OnlineTrainConfig, StepSchedule

from .compat import LEGACY_NNX
from .replay import DIM, observation, read_branches, read_episodes, return_targets, time_return


@dataclass(frozen=True)
class Layout:
    model: dict
    replan_steps: int
    discount: float
    prefix_dim: int


def encode(args):
    from .policy import Policy, model_identity

    episodes = list(read_episodes(args.episodes, args.replan_steps))
    branch_groups = list(read_branches(args.branches, args.replan_steps))
    if not episodes and not branch_groups:
        raise ValueError("No usable episodes or labeled branches")
    policy = Policy(args)
    rows = []
    for episode in episodes:
        features = [policy.features(observation(decision.observation)) for decision in episode.decisions]
        targets = return_targets(episode, args.discount)
        for index, (decision, (reward, discount, mc_return)) in enumerate(zip(episode.decisions, targets, strict=True)):
            if decision.proposed is None:
                continue
            obs = observation(decision.observation)
            actions = policy.critic_actions(obs, decision.proposed[None], args.replan_steps)[0]
            current = features[index]
            following = features[index + 1] if discount else current
            rows.append(dict(
                state=current["state"],
                prefix_embedding=current["prefix_embedding"],
                next_state=following["state"],
                next_prefix_embedding=following["prefix_embedding"],
                actions=actions,
                reward=reward,
                discount=discount,
                mc_return=mc_return,
                task=episode.task,
                seed=episode.seed,
            ))
    for path, task, seed, branches in branch_groups:
        obs = observation(path)
        current = policy.features(obs)
        action_pool = policy.critic_actions(obs, np.stack([branch.action for branch in branches]), args.replan_steps)
        for branch, action in zip(branches, action_pool, strict=True):
            # The candidate and its recorded continuation form one terminal return.
            value = time_return(branch.total_steps, branch.success, args.discount)
            rows.append(dict(
                state=current["state"],
                prefix_embedding=current["prefix_embedding"],
                next_state=current["state"],
                next_prefix_embedding=current["prefix_embedding"],
                actions=action,
                reward=value,
                discount=0.0,
                mc_return=value,
                task=task,
                seed=seed,
            ))
    if not rows:
        raise ValueError("No critic actions with a recorded proposal")
    layout = Layout(model_identity(args), args.replan_steps, args.discount, len(rows[0]["prefix_embedding"]))
    data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, layout=json.dumps(asdict(layout)), **data)
    print(f"episodes={len(episodes)} branch_groups={len(branch_groups)} transitions={len(rows)}")


def config_for(layout, mc_warmup=1000):
    critic = CriticTrainingConfig(
        td_weight_schedule=StepSchedule(init_value=0.0, end_value=1.0, switch_step=mc_warmup)
    )
    return OnlineTrainConfig(name="handson_gi", rl=BestofNLearnerConfig(critic=critic, discount=layout.discount))


def definitions(config):
    critic = config.rl.critic
    def q_def(observation, action, rngs):
        return BroNetStateActionCritic(
            observation, action, critic.bronet_hidden_dim, critic.bronet_depth,
            critic.num_qs, critic.num_value_bins, rngs=rngs,
        )

    def v_def(observation, rngs):
        return BroNetStateValue(
            observation, critic.bronet_hidden_dim, critic.bronet_depth,
            critic.num_vs, critic.num_value_bins, rngs=rngs,
        )

    return q_def, v_def


def initialize(layout, config, seed):
    mesh = sharding.make_mesh(1)
    q_def, v_def = definitions(config)
    dummy_obs = {"state": jnp.zeros((1, DIM)), "prefix_embedding": jnp.zeros((1, layout.prefix_dim))}
    dummy_action = jnp.zeros((1, layout.replan_steps, DIM))
    q_key, v_key = jax.random.split(jax.random.key(seed))
    q, _ = init_state_action_critic_train_state(
        config, q_key, mesh, critic_def=q_def, dummy_obs=dummy_obs, dummy_act=dummy_action
    )
    v, _ = init_state_value_train_state(config, v_key, mesh, critic_def=v_def, dummy_obs=dummy_obs)
    return q, v


def load_cache(path):
    with np.load(path, allow_pickle=False) as saved:
        layout = Layout(**json.loads(str(saved["layout"])))
        return layout, {key: saved[key] for key in saved.files if key != "layout"}


def save_checkpoint(output, layout, q, v, identities):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary) / "checkpoint"
        directory.mkdir()
        with ocp.StandardCheckpointer() as checkpoint:
            checkpoint.save(directory / "state", {"q": q, "v": v})
            checkpoint.wait_until_finished()
        (directory / "metadata.json").write_text(
            json.dumps({"layout": asdict(layout), "training_episodes": sorted(identities)}, indent=2) + "\n"
        )
        directory.rename(output)


def episode_ids(data):
    return {(str(task), int(seed)) for task, seed in zip(data["task"], data["seed"], strict=True)}


def update_critic(step, config, key, state, target, transitions):
    if not LEGACY_NNX:
        return step(config, key, state, target, transitions)
    # Older NNX exposes VariableState wrappers that GI cannot multiply directly.
    updated, metrics = step(config, key, replace(state, ema_decay=None), target, transitions)
    decay = state.ema_decay
    averaged = jax.tree.map(
        lambda old, new: decay * old + (1 - decay) * new, state.ema_params, updated.params
    )
    return replace(updated, ema_decay=decay, ema_params=averaged), metrics


def train(args):
    layout, data = load_cache(args.features)
    config = config_for(layout, args.mc_warmup)
    q, v = initialize(layout, config, args.seed)

    @jax.jit
    def update(q_state, v_state, key, batch):
        q_state, q_metrics = update_critic(train_q_step, config, key, q_state, v_state, batch)
        v_state, v_metrics = update_critic(train_value_step, config, key, v_state, q_state, batch)
        return q_state, v_state, q_metrics["loss"], v_metrics["loss"]

    rng = np.random.default_rng(args.seed)
    key = jax.random.key(args.seed)
    for step in range(args.steps):
        indices = rng.integers(len(data["actions"]), size=args.batch_size)
        batch = {name: jnp.asarray(data[name][indices], dtype=jnp.float32) for name in (
            "state", "prefix_embedding", "actions", "next_state", "next_prefix_embedding",
            "reward", "discount", "mc_return",
        )}
        transitions = (
            {"state": batch["state"], "prefix_embedding": batch["prefix_embedding"]},
            batch["actions"],
            {"state": batch["next_state"], "prefix_embedding": batch["next_prefix_embedding"]},
            batch["reward"], batch["discount"], batch["mc_return"],
        )
        q, v, q_loss, v_loss = update(q, v, key, transitions)
        losses = np.asarray([q_loss, v_loss])
        if not np.isfinite(losses).all():
            raise ValueError(f"Nonfinite Q/V loss at step {step + 1}")
        print(f"step={step + 1} q_loss={losses[0]:.6f} v_loss={losses[1]:.6f}", flush=True)
    save_checkpoint(args.output, layout, q, v, episode_ids(data))


class Critic:
    def __init__(self, path):
        path = path.resolve()
        metadata = json.loads((path / "metadata.json").read_text())
        self.layout = Layout(**metadata["layout"])
        self.training_episodes = {tuple(episode) for episode in metadata["training_episodes"]}
        config = config_for(self.layout)
        q, v = initialize(self.layout, config, seed=0)
        with ocp.StandardCheckpointer() as checkpoint:
            restored = checkpoint.restore(path / "state", {"q": q, "v": v})
        model = create_critic(restored["q"], config)
        model.eval()
        graph, self.params = nnx.split(model)

        @jax.jit
        def score(params, features, actions):
            critic = nnx.merge(graph, params)
            logits = critic(features, flatten_action_horizon(actions))
            return summarize_critic_values(logits, config)

        self.score_batch = score

    def score(self, features, actions):
        obs = {key: jnp.asarray(value) for key, value in features.items()}
        values = np.asarray(self.score_batch(self.params, obs, jnp.asarray(actions, dtype=jnp.float32)))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite critic scores")
        return values


def evaluate(args):
    critic = Critic(args.rm)
    layout, data = load_cache(args.features)
    if layout != critic.layout:
        raise ValueError("Feature layout differs from the RM checkpoint")
    overlap = critic.training_episodes & episode_ids(data)
    if overlap:
        raise ValueError(f"Training/evaluation task-seed overlap: {sorted(overlap)}")
    scores = []
    for start in range(0, len(data["actions"]), args.batch_size):
        rows = slice(start, start + args.batch_size)
        features = {key: data[key][rows] for key in ("state", "prefix_embedding")}
        scores.append(critic.score(features, data["actions"][rows]))
    residual = np.concatenate(scores) - data["mc_return"]
    print(json.dumps(dict(episodes=len(episode_ids(data)), transitions=len(residual),
                          rmse=float(np.sqrt(np.mean(residual**2))))))
