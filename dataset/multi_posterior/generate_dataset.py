#!/usr/bin/env python3
"""Generate separate basin-attraction datasets for many posterior distributions."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import vector_field as vf  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data_1000"


@dataclass(frozen=True)
class GenerationTask:
    """A chunk of points for one posterior distribution."""

    posterior_index: int
    k: int
    posterior: np.ndarray
    indices: np.ndarray
    points: np.ndarray
    t_end: float
    steps: int
    quadrature_order: int


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def dimension_int(value: str) -> int:
    parsed = positive_int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("must be at least 2")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return parsed


def simplex_tangent_basis(k: int) -> np.ndarray:
    """Return an orthonormal basis for the hyperplane sum(x) = 0."""

    if k < 2:
        raise ValueError("simplex dimension must be at least 2")

    centering = np.eye(k, dtype=float) - np.full((k, k), 1.0 / float(k), dtype=float)
    basis, _ = np.linalg.qr(centering[:, : k - 1])
    return basis[:, : k - 1]


def sample_posteriors(*, k: int, num_posteriors: int, seed: int) -> np.ndarray:
    """Sample posterior vectors uniformly from the probability simplex."""

    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(k, dtype=float), size=num_posteriors)


def sample_simplex_plane_points(
    *,
    k: int,
    num_samples: int,
    variance: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample isotropic Gaussian points on the affine simplex plane."""

    rng = np.random.default_rng(seed)
    basis = simplex_tangent_basis(k)
    coordinates = rng.normal(
        loc=0.0,
        scale=math.sqrt(variance),
        size=(num_samples, k - 1),
    )
    barycenter = np.full(k, 1.0 / float(k), dtype=float)
    points = barycenter[None, :] + coordinates @ basis.T
    return points.astype(float, copy=False), basis


def rk4_step(point: np.ndarray, dt: float, nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Advance one Runge-Kutta step for dX/dt = F0(X)."""

    k1 = vf.mean_velocity(point, nodes, weights)
    k2 = vf.mean_velocity(point + 0.5 * dt * k1, nodes, weights)
    k3 = vf.mean_velocity(point + 0.5 * dt * k2, nodes, weights)
    k4 = vf.mean_velocity(point + dt * k3, nodes, weights)
    return point + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_endpoint(
    initial_point: np.ndarray,
    *,
    t_end: float,
    steps: int,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the initial vector field value and final integrated endpoint."""

    point = initial_point.copy()
    initial_vector = vf.mean_velocity(point, nodes, weights)
    dt = t_end / float(steps)

    for _ in range(steps):
        point = rk4_step(point, dt, nodes, weights)

    return initial_vector, point


def nearest_vertex_labels(points: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(points[:, None, :] - vf.VERTICES[None, :, :], axis=2)
    return np.argmin(distances, axis=1).astype(np.int64, copy=False)


def split_indices(num_samples: int, workers: int, chunks_per_worker: int) -> list[np.ndarray]:
    num_chunks = min(num_samples, max(1, workers) * max(1, chunks_per_worker))
    return [chunk.astype(np.int64, copy=False) for chunk in np.array_split(np.arange(num_samples), num_chunks) if len(chunk)]


def compute_chunk(task: GenerationTask) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectors, endpoints, and labels for one point chunk."""

    vf.configure_dimension(task.k, posterior=task.posterior)
    nodes, weights = vf.quadrature_nodes(task.quadrature_order)
    vectors = np.empty_like(task.points)
    endpoints = np.empty_like(task.points)

    for row, point in enumerate(task.points):
        vector, endpoint = integrate_endpoint(
            point,
            t_end=task.t_end,
            steps=task.steps,
            nodes=nodes,
            weights=weights,
        )
        vectors[row] = vector
        endpoints[row] = endpoint

    labels = nearest_vertex_labels(endpoints)
    return task.posterior_index, task.indices, vectors, endpoints, labels


def compute_dataset_for_posterior(
    *,
    posterior_index: int,
    k: int,
    posterior: np.ndarray,
    points: np.ndarray,
    workers: int,
    chunks_per_worker: int,
    t_end: float,
    steps: int,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallelize initial-vector evaluation and trajectory integration."""

    vectors = np.empty_like(points)
    endpoints = np.empty_like(points)
    labels = np.empty(points.shape[0], dtype=np.int64)

    index_chunks = split_indices(points.shape[0], workers, chunks_per_worker)
    tasks = [
        GenerationTask(
            posterior_index=posterior_index,
            k=k,
            posterior=posterior,
            indices=indices,
            points=points[indices],
            t_end=t_end,
            steps=steps,
            quadrature_order=quadrature_order,
        )
        for indices in index_chunks
    ]

    if len(tasks) == 1:
        results = [compute_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as executor:
            results = executor.map(compute_chunk, tasks)

    for _, indices, chunk_vectors, chunk_endpoints, chunk_labels in results:
        vectors[indices] = chunk_vectors
        endpoints[indices] = chunk_endpoints
        labels[indices] = chunk_labels

    return vectors, endpoints, labels


def split_dataset(
    *,
    num_samples: int,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> dict[str, np.ndarray]:
    if train_frac + val_frac > 1.0:
        raise ValueError("--train-frac + --val-frac must be <= 1")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(num_samples)
    train_end = int(round(train_frac * num_samples))
    val_end = train_end + int(round(val_frac * num_samples))

    return {
        "train": permutation[:train_end],
        "val": permutation[train_end:val_end],
        "test": permutation[val_end:],
    }


def write_npz_split(
    path: Path,
    *,
    k: int,
    points: np.ndarray,
    vectors: np.ndarray,
    endpoints: np.ndarray,
    labels: np.ndarray,
    posterior_index: int | None = None,
    posterior: np.ndarray | None = None,
    posterior_indices: np.ndarray | None = None,
    posteriors: np.ndarray | None = None,
) -> None:
    features = np.concatenate([points, vectors], axis=1)
    targets = np.eye(k, dtype=np.float32)[labels]
    payload = {
        "points": points.astype(np.float32),
        "vectors": vectors.astype(np.float32),
        "features": features.astype(np.float32),
        "endpoints": endpoints.astype(np.float32),
        "labels": labels.astype(np.int64),
        "targets": targets,
    }
    if posterior_index is not None:
        payload["posterior_index"] = np.array(posterior_index, dtype=np.int64)
    if posterior is not None:
        payload["posterior"] = posterior.astype(np.float32)
    if posterior_indices is not None:
        payload["posterior_indices"] = posterior_indices.astype(np.int64)
    if posteriors is not None:
        payload["posteriors"] = posteriors.astype(np.float32)

    np.savez_compressed(path, **payload)


def label_counts_by_split(labels: np.ndarray, splits: dict[str, np.ndarray], *, k: int) -> dict[str, list[int]]:
    return {
        split_name: np.bincount(labels[indices], minlength=k).astype(int).tolist()
        for split_name, indices in splits.items()
    }


def split_arrays(
    *,
    points: np.ndarray,
    vectors: np.ndarray,
    endpoints: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    return {
        split_name: {
            "points": points[indices],
            "vectors": vectors[indices],
            "endpoints": endpoints[indices],
            "labels": labels[indices],
        }
        for split_name, indices in splits.items()
    }


def write_mixed_npz_splits(
    *,
    k: int,
    output_dir: Path,
    split_parts: dict[str, dict[str, list[np.ndarray]]],
    posteriors: np.ndarray,
    seed: int,
) -> tuple[dict[str, int], dict[str, list[int]]]:
    split_counts: dict[str, int] = {}
    split_label_counts: dict[str, list[int]] = {}

    for split_offset, split_name in enumerate(("train", "val", "test")):
        parts = split_parts[split_name]
        points = np.concatenate(parts["points"], axis=0)
        vectors = np.concatenate(parts["vectors"], axis=0)
        endpoints = np.concatenate(parts["endpoints"], axis=0)
        labels = np.concatenate(parts["labels"], axis=0)
        posterior_indices = np.concatenate(parts["posterior_indices"], axis=0)

        if len(labels) > 0:
            rng = np.random.default_rng(seed + split_offset)
            order = rng.permutation(len(labels))
            points = points[order]
            vectors = vectors[order]
            endpoints = endpoints[order]
            labels = labels[order]
            posterior_indices = posterior_indices[order]

        write_npz_split(
            output_dir / f"{split_name}.npz",
            k=k,
            points=points,
            vectors=vectors,
            endpoints=endpoints,
            labels=labels,
            posterior_indices=posterior_indices,
            posteriors=posteriors[posterior_indices],
        )

        split_counts[split_name] = int(len(labels))
        split_label_counts[split_name] = np.bincount(labels, minlength=k).astype(int).tolist()

    return split_counts, split_label_counts


def write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def generate_one_posterior(
    *,
    posterior_index: int,
    k: int,
    posterior: np.ndarray,
    output_dir: Path,
    samples_per_posterior: int,
    train_frac: float,
    val_frac: float,
    plane_variance: float,
    seed: int,
    workers: int,
    chunks_per_worker: int,
    t_end: float,
    steps: int,
    quadrature_order: int,
) -> tuple[dict[str, object], dict[str, dict[str, np.ndarray]]]:
    vf.configure_dimension(k, posterior=posterior)
    posterior_dir = output_dir / f"posterior_{posterior_index:03d}"
    posterior_dir.mkdir(parents=True, exist_ok=True)

    points, basis = sample_simplex_plane_points(
        k=k,
        num_samples=samples_per_posterior,
        variance=plane_variance,
        seed=seed,
    )
    inside_simplex = np.all(points >= -1.0e-12, axis=1)

    vectors, endpoints, labels = compute_dataset_for_posterior(
        posterior_index=posterior_index,
        k=k,
        posterior=posterior,
        points=points,
        workers=workers,
        chunks_per_worker=chunks_per_worker,
        t_end=t_end,
        steps=steps,
        quadrature_order=quadrature_order,
    )

    splits = split_dataset(
        num_samples=samples_per_posterior,
        train_frac=train_frac,
        val_frac=val_frac,
        seed=seed + 1,
    )
    split_data = split_arrays(
        points=points,
        vectors=vectors,
        endpoints=endpoints,
        labels=labels,
        splits=splits,
    )

    for split_name, arrays in split_data.items():
        write_npz_split(
            posterior_dir / f"{split_name}.npz",
            k=k,
            points=arrays["points"],
            vectors=arrays["vectors"],
            endpoints=arrays["endpoints"],
            labels=arrays["labels"],
            posterior_index=posterior_index,
            posterior=posterior,
        )

    counts = np.bincount(labels, minlength=k)
    split_counts = {split_name: int(len(indices)) for split_name, indices in splits.items()}
    split_label_counts = label_counts_by_split(labels, splits, k=k)
    metadata: dict[str, object] = {
        "posterior_index": posterior_index,
        "posterior": posterior.tolist(),
        "k": k,
        "num_samples": samples_per_posterior,
        "num_train_samples": split_counts["train"],
        "num_val_samples": split_counts["val"],
        "num_test_samples": split_counts["test"],
        "split_counts": split_counts,
        "label_counts": counts.astype(int).tolist(),
        "split_label_counts": split_label_counts,
        "inside_simplex_count": int(inside_simplex.sum()),
        "inside_simplex_fraction": float(inside_simplex.mean()),
        "plane_distribution": "isotropic Gaussian in tangent coordinates",
        "plane_variance": plane_variance,
        "simplex_tangent_basis": basis.tolist(),
        "t_end": t_end,
        "steps": steps,
        "quadrature_order": quadrature_order,
        "seed": seed,
        "split_seed": seed + 1,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": 1.0 - train_frac - val_frac,
        "feature_layout": ["initial_point", "initial_vector"],
        "feature_dim": 2 * k,
        "target_dim": k,
    }
    write_json(posterior_dir / "metadata.json", metadata)
    return metadata, split_data


def parse_args() -> argparse.Namespace:
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="Generate separate basin datasets for multiple posteriors.")
    parser.add_argument("--k", type=dimension_int, default=vf.DEFAULT_K, help="ambient simplex dimension")
    parser.add_argument("--num-posteriors", type=positive_int, default=50, help="number of posterior vectors")
    parser.add_argument(
        "--samples-per-posterior",
        type=positive_int,
        default=5000,
        help="total number of samples generated for each posterior before splitting",
    )
    parser.add_argument("--train-frac", type=fraction, default=0.8, help="fraction of samples written to train.npz")
    parser.add_argument("--val-frac", type=fraction, default=0.1, help="fraction of samples written to val.npz")
    parser.add_argument("--num-unseen-val", type=int, default=10, help="number of posteriors for val not for training")
    parser.add_argument("--plane-variance", type=positive_float, default=1.0, help="Gaussian variance in the simplex plane")
    parser.add_argument("--seed", type=int, default=20240613, help="random seed")
    parser.add_argument("--workers", type=positive_int, default=default_workers, help="parallel CPU workers")
    parser.add_argument("--chunks-per-worker", type=positive_int, default=1, help="work chunks assigned per worker")
    parser.add_argument("--quadrature-order", type=positive_int, default=128, help="Gauss-Legendre quadrature order")
    parser.add_argument("--t-end", type=positive_float, default=10.0, help="final integration time")
    parser.add_argument("--steps", type=positive_int, default=40, help="number of RK4 integration steps")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="directory for generated dataset files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_frac + args.val_frac > 1.0:
        raise SystemExit("--train-frac + --val-frac must be <= 1")

    vf.configure_dimension(args.k)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    posteriors = sample_posteriors(k=args.k, num_posteriors=args.num_posteriors, seed=args.seed)
    np.save(args.output_dir / "posteriors.npy", posteriors.astype(np.float32))

    print(
        f"Generating {args.num_posteriors} posterior dataset(s) in K={args.k}, "
        f"{args.samples_per_posterior} point(s) each, "
        f"train/val/test fractions {args.train_frac:g}/{args.val_frac:g}/{1.0 - args.train_frac - args.val_frac:g}, "
        f"with {args.workers} worker(s)."
    )

    posterior_metadata = []
    split_parts: dict[str, dict[str, list[np.ndarray]]] = {
        split_name: {
            "points": [],
            "vectors": [],
            "endpoints": [],
            "labels": [],
            "posterior_indices": [],
        }
        for split_name in ("train", "val", "test")
    }

    for posterior_index, posterior in enumerate(posteriors):
        posterior_text = ", ".join(f"{value:.6f}" for value in posterior)
        print(f"[{posterior_index + 1}/{args.num_posteriors}] posterior_{posterior_index:03d}: [{posterior_text}]")
        metadata, split_data = generate_one_posterior(
            posterior_index=posterior_index,
            k=args.k,
            posterior=posterior,
            output_dir=args.output_dir,
            samples_per_posterior=args.samples_per_posterior,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            plane_variance=args.plane_variance,
            seed=args.seed + 10_000 + posterior_index,
            workers=args.workers,
            chunks_per_worker=args.chunks_per_worker,
            t_end=args.t_end,
            steps=args.steps,
            quadrature_order=args.quadrature_order,
        )
        for split_name, arrays in split_data.items():
            split_parts[split_name]["points"].append(arrays["points"])
            split_parts[split_name]["vectors"].append(arrays["vectors"])
            split_parts[split_name]["endpoints"].append(arrays["endpoints"])
            split_parts[split_name]["labels"].append(arrays["labels"])
            split_parts[split_name]["posterior_indices"].append(
                np.full(len(arrays["labels"]), posterior_index, dtype=np.int64)
            )

        posterior_metadata.append(
            {
                "posterior_index": posterior_index,
                "posterior": posterior.tolist(),
                "label_counts": metadata["label_counts"],
                "split_label_counts": metadata["split_label_counts"],
                "split_counts": metadata["split_counts"],
                "path": f"posterior_{posterior_index:03d}/train.npz",
                "paths": {
                    split_name: f"posterior_{posterior_index:03d}/{split_name}.npz"
                    for split_name in ("train", "val", "test")
                },
            }
        )

    mixed_split_counts, mixed_split_label_counts = write_mixed_npz_splits(
        k=args.k,
        output_dir=args.output_dir,
        split_parts=split_parts,
        posteriors=posteriors,
        seed=args.seed + 20_000,
    )

    root_metadata: dict[str, object] = {
        "k": args.k,
        "num_posteriors": args.num_posteriors,
        "samples_per_posterior": args.samples_per_posterior,
        "total_samples": args.num_posteriors * args.samples_per_posterior,
        "total_train_samples": mixed_split_counts["train"],
        "total_val_samples": mixed_split_counts["val"],
        "total_test_samples": mixed_split_counts["test"],
        "split_counts": mixed_split_counts,
        "split_label_counts": mixed_split_label_counts,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "test_frac": 1.0 - args.train_frac - args.val_frac,
        "posterior_distribution": f"Dirichlet(alpha=ones({args.k}))",
        "posteriors_file": "posteriors.npy",
        "mixed": True,
        "mixing_note": "Root train/val/test files concatenate per-posterior splits; per-posterior split files are also stored separately.",
        "split_files": {
            split_name: f"{split_name}.npz"
            for split_name in ("train", "val", "test")
        },
        "plane_variance": args.plane_variance,
        "t_end": args.t_end,
        "steps": args.steps,
        "quadrature_order": args.quadrature_order,
        "seed": args.seed,
        "workers": args.workers,
        "chunks_per_worker": args.chunks_per_worker,
        "posterior_datasets": posterior_metadata,
    }
    write_json(args.output_dir / "metadata.json", root_metadata)
    print(f"Wrote multi-posterior dataset to {args.output_dir}.")


if __name__ == "__main__":
    main()
