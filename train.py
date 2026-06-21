#!/usr/bin/env python3
"""Train the basin-attraction classifier."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

try:
    from lightning.pytorch import Trainer, seed_everything
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import WandbLogger
except ModuleNotFoundError:
    from pytorch_lightning import Trainer, seed_everything
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import WandbLogger

from modules import BasinClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "multi_posterior.yaml"


class NpzBasinDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load concatenated point/vector features and integer vertex labels."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            self.features = torch.from_numpy(data["features"].astype(np.float32, copy=True))
            self.labels = torch.from_numpy(data["labels"].astype(np.int64, copy=True))
            self.target_dim = int(data["targets"].shape[1]) if "targets" in data.files else None

        if self.features.ndim != 2:
            raise ValueError(f"{path} features must be rank 2, got shape {tuple(self.features.shape)}")
        if self.labels.ndim != 1:
            raise ValueError(f"{path} labels must be rank 1, got shape {tuple(self.labels.shape)}")
        if len(self.features) != len(self.labels):
            raise ValueError(f"{path} has mismatched feature and label counts")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def dropout_probability(value: str) -> float:
    parsed = nonnegative_float(value)
    if parsed >= 1.0:
        raise argparse.ArgumentTypeError("must be less than 1")
    return parsed


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def flattened_defaults(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "data_dir": project_path(config["data"]["dir"]),
        "use_multi_posterior": bool(config["data"].get("use_multi_posterior", False)),
        "checkpoint_dir": project_path(config["logging"]["checkpoint_dir"]),
        "model_type": str(config["model"].get("architecture", "mlp")).lower(),
        "batch_size": config["training"]["batch_size"],
        "num_workers": config["training"]["num_workers"],
        "max_epochs": config["training"]["max_epochs"],
        "hidden_dim": config["model"]["hidden_dim"],
        "dropout": config["model"]["dropout"],
        "lr": config["optimizer"]["lr"],
        "weight_decay": config["optimizer"]["weight_decay"],
        "seed": config["training"]["seed"],
        "accelerator": config["training"]["accelerator"],
        "devices": config["training"]["devices"],
        "deterministic": config["training"]["deterministic"],
        "log_every_n_steps": config["training"]["log_every_n_steps"],
        "use_wandb": config["logging"]["use_wandb"],
        "wandb_entity": config["logging"]["wandb_entity"],
        "wandb_project": config["logging"]["wandb_project"],
        "wandb_name": config["logging"]["wandb_name"],
    }


def add_if_supported(kwargs: dict[str, Any], name: str, value: Any, parameters: set[str]) -> None:
    if name in parameters:
        kwargs[name] = value


def build_trainer(args: argparse.Namespace, logger: WandbLogger | bool) -> Trainer:
    checkpoint = ModelCheckpoint(
        dirpath=args.checkpoint_dir,
        filename="epoch={epoch:03d}-val_loss={val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [checkpoint]
    if logger:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    parameters = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kwargs: dict[str, Any] = {
        "max_epochs": args.max_epochs,
        "logger": logger,
        "callbacks": callbacks,
    }
    add_if_supported(trainer_kwargs, "accelerator", args.accelerator, parameters)
    add_if_supported(trainer_kwargs, "devices", args.devices, parameters)
    add_if_supported(trainer_kwargs, "deterministic", args.deterministic, parameters)
    add_if_supported(trainer_kwargs, "log_every_n_steps", args.log_every_n_steps, parameters)
    add_if_supported(trainer_kwargs, "default_root_dir", args.checkpoint_dir, parameters)
    add_if_supported(trainer_kwargs, "enable_checkpointing", True, parameters)

    return Trainer(**trainer_kwargs)


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML config file")
    config_args, remaining = config_parser.parse_known_args()
    defaults = flattened_defaults(load_config(config_args.config))

    parser = argparse.ArgumentParser(description="Train a basin-attraction classifier.")
    parser.add_argument("--config", type=Path, default=config_args.config, help="YAML config file")
    parser.add_argument("--data-dir", type=Path, default=defaults["data_dir"], help="directory containing train/val/test npz files")
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults["checkpoint_dir"], help="checkpoint/log output directory")
    parser.add_argument("--batch-size", type=positive_int, default=defaults["batch_size"], help="batch size")
    parser.add_argument("--num-workers", type=int, default=defaults["num_workers"], help="DataLoader workers")
    parser.add_argument("--max-epochs", type=positive_int, default=defaults["max_epochs"], help="maximum training epochs")
    parser.add_argument(
        "--model-type",
        choices=("mlp", "transformer"),
        default=defaults["model_type"],
        help="model architecture",
    )
    parser.add_argument("--hidden-dim", type=positive_int, default=defaults["hidden_dim"], help="model hidden dimension")
    parser.add_argument("--dropout", type=dropout_probability, default=defaults["dropout"], help="dropout probability")
    parser.add_argument("--lr", type=nonnegative_float, default=defaults["lr"], help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=nonnegative_float, default=defaults["weight_decay"], help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=defaults["seed"], help="random seed")
    parser.add_argument("--accelerator", default=defaults["accelerator"], help="Lightning accelerator")
    parser.add_argument("--devices", default=defaults["devices"], help="Lightning devices setting")
    parser.add_argument("--log-every-n-steps", type=positive_int, default=defaults["log_every_n_steps"], help="Lightning logging frequency")
    parser.add_argument("--wandb-entity", default=defaults["wandb_entity"], help="Weights & Biases entity")
    parser.add_argument("--wandb-project", default=defaults["wandb_project"], help="Weights & Biases project")
    parser.add_argument("--wandb-name", default=defaults["wandb_name"], help="Weights & Biases run name")
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--wandb", dest="use_wandb", action="store_true", help="enable Weights & Biases logging")
    wandb_group.add_argument("--no-wandb", dest="use_wandb", action="store_false", help="disable Weights & Biases logging")
    posterior_group = parser.add_mutually_exclusive_group()
    posterior_group.add_argument(
        "--multi-posterior",
        dest="use_multi_posterior",
        action="store_true",
        help="use the multi-posterior classifier",
    )
    posterior_group.add_argument(
        "--single-posterior",
        dest="use_multi_posterior",
        action="store_false",
        help="use the single-posterior classifier",
    )
    deterministic_group = parser.add_mutually_exclusive_group()
    deterministic_group.add_argument("--deterministic", dest="deterministic", action="store_true", help="request deterministic Lightning training")
    deterministic_group.add_argument("--no-deterministic", dest="deterministic", action="store_false", help="disable deterministic Lightning training")
    parser.set_defaults(
        use_wandb=defaults["use_wandb"],
        use_multi_posterior=defaults["use_multi_posterior"],
        deterministic=defaults["deterministic"],
    )
    return parser.parse_args(remaining)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, workers=True)

    train_dataset = NpzBasinDataset(args.data_dir / "train.npz")
    val_dataset = NpzBasinDataset(args.data_dir / "val.npz")
    test_dataset = NpzBasinDataset(args.data_dir / "test.npz")

    input_dim = int(train_dataset.features.shape[1])
    if train_dataset.target_dim is not None:
        output_dim = train_dataset.target_dim
    else:
        output_dim = int(max(torch.max(split.labels).item() for split in [train_dataset, val_dataset, test_dataset])) + 1

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

    model = BasinClassifier(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_multi_posterior=args.use_multi_posterior,
        model_type=args.model_type,
    )

    logger: WandbLogger | bool
    if args.use_wandb:
        logger = WandbLogger(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=args.wandb_name,
            log_model=True,
        )
        logger.experiment.config.update(
            {
                "data_dir": str(args.data_dir),
                "use_multi_posterior": args.use_multi_posterior,
                "model_type": args.model_type,
                "input_dim": input_dim,
                "output_dim": output_dim,
            },
            allow_val_change=True,
        )
    else:
        logger = False

    trainer = build_trainer(args, logger)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if len(test_dataset) > 0:
        trainer.test(model, dataloaders=test_loader, ckpt_path="best")


if __name__ == "__main__":
    main()
