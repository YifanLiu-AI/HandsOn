"""HandsOn × Generalist Improvement training, scoring and deployment."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GI = ROOT / "third_party" / "generalist-improvement"


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def replan_steps(value):
    from .replay import HORIZON

    result = positive(value)
    if result > HORIZON:
        raise argparse.ArgumentTypeError(f"Expected at most {HORIZON} control steps")
    return result


def discount(value):
    result = float(value)
    if not 0 < result < 1:
        raise argparse.ArgumentTypeError("Expected a discount in (0, 1)")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    model = argparse.ArgumentParser(add_help=False)
    for flag in ("checkpoint", "normalization", "tokenizer"):
        model.add_argument(f"--{flag}", type=Path, required=True)
    model.add_argument("--head", type=Path, help="Action projection from policy-train")
    trainer = argparse.ArgumentParser(add_help=False)
    trainer.add_argument("--steps", type=positive, required=True)
    trainer.add_argument("--batch-size", type=positive, default=1)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--output", type=Path, required=True)

    policy = commands.add_parser("policy-train", parents=[model, trainer], help="GI success-filtered π0.5 updates")
    policy.add_argument("--replan-steps", type=replan_steps, default=30)
    policy.add_argument("--lr", type=float, default=1e-4)
    policy.add_argument("--branches", type=Path, action="append", default=[])
    policy.add_argument("--expert", action="append", type=Path, default=[])
    policy.add_argument("episodes", nargs="*", type=Path)

    cache = commands.add_parser("rm-encode", parents=[model], help="Encode HandsOn replay into Q/V transitions")
    cache.add_argument("--replan-steps", type=replan_steps, default=30)
    cache.add_argument("--discount", type=discount, default=0.995)
    cache.add_argument("--output", type=Path, required=True)
    cache.add_argument("--branches", type=Path, action="append", default=[])
    cache.add_argument("episodes", nargs="*", type=Path)

    fit = commands.add_parser("rm-train", parents=[trainer], help="Train GI Q/V critics on cached transitions")
    fit.set_defaults(batch_size=64)
    fit.add_argument("--features", type=Path, required=True)
    fit.add_argument("--mc-warmup", type=int, default=1000)

    check = commands.add_parser("rm-eval", help="Evaluate return RMSE on disjoint task/seed episodes")
    check.add_argument("--features", type=Path, required=True)
    check.add_argument("--rm", type=Path, required=True)
    check.add_argument("--batch-size", type=positive, default=64)

    score = commands.add_parser("rm-score", parents=[model], help="Score an EEF52 candidate pool")
    for flag in ("rm", "observation", "actions", "output"):
        score.add_argument(f"--{flag}", type=Path, required=True)

    sample = commands.add_parser("policy-sample", parents=[model], help="Sample a seeded EEF52 candidate pool")
    sample.add_argument("--observation", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--candidates", type=positive, default=1)
    sample.add_argument("--candidate-batch-size", type=positive, default=1)

    serve = commands.add_parser("serve", parents=[model], help="Serve π0.5 or GI Best-of-N via HandsOn HTTP")
    serve.add_argument("--rm", type=Path)
    serve.add_argument("--replan-steps", type=replan_steps, default=30)
    serve.add_argument("--candidates", type=positive, default=1)
    serve.add_argument("--candidate-batch-size", type=positive, default=1)
    serve.add_argument("--bind", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--task")
    serve.add_argument("--record-replay", action="store_true", help="Record transitions in native HandsOn evaluation")
    serve.add_argument("--metadata-output", type=Path, help="Metadata for native evaluation --policy-metadata")

    args = parser.parse_args()
    if getattr(args, "mc_warmup", 0) < 0:
        parser.error("--mc-warmup must be nonnegative")
    uses_gi = args.command not in {"serve", "policy-sample"} or getattr(args, "rm", None) is not None
    if uses_gi and not (GI / "src" / "rl").is_dir():
        parser.error("Initialize GI with git submodule update --init third_party/generalist-improvement")
    sys.path[:0] = [
        str(ROOT / "handson"),
        str(ROOT / "openpi" / "src"),
        str(ROOT / "openpi" / "packages" / "openpi-client" / "src"),
        str(GI),
    ]
    if output := getattr(args, "output", None):
        if output.exists():
            parser.error(f"Output already exists: {output}")
    if uses_gi:
        from .compat import support_gi

        support_gi()
    if args.command == "policy-train":
        from .policy import train

        train(args)
    elif args.command in {"rm-encode", "rm-train", "rm-eval"}:
        from . import critic

        action = {"rm-encode": critic.encode, "rm-train": critic.train, "rm-eval": critic.evaluate}
        action[args.command](args)
    else:
        from . import inference

        action = {"rm-score": inference.score, "policy-sample": inference.sample, "serve": inference.serve}
        action[args.command](args)


if __name__ == "__main__":
    main()
