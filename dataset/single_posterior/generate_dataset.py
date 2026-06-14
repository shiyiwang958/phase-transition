#!/usr/bin/env python3
"""Generate basin-attraction labels for one posterior distribution.

Each sample stores the initial point, the vector field at that point, their
concatenation, and the nearest-vertex label after integrating the vector field.
"""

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


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent/'data'


@dataclass(frozen=True)
class GenerationTask:
    """A chunk of initial points owned by one worker process."""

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


def sample_simplex_plane_points(
    *,
    num_samples: int,
    variance: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample isotropic Gaussian points on the affine simplex plane."""

    rng = np.random.default_rng(seed)
    basis = simplex_tangent_basis(vf.K)
    coordinates = rng.normal(
        loc=0.0,
        scale=math.sqrt(variance),
        size=(num_samples, vf.K - 1),
    )
    points = vf.BARYCENTER[None, :] + coordinates @ basis.T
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


def compute_chunk(task: GenerationTask) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectors, endpoints, and labels for one point chunk."""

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
    return task.indices, vectors, endpoints, labels


def split_indices(num_samples: int, workers: int, chunks_per_worker: int) -> list[np.ndarray]:
    num_chunks = min(num_samples, max(1, workers) * max(1, chunks_per_worker))
    return [chunk.astype(np.int64, copy=False) for chunk in np.array_split(np.arange(num_samples), num_chunks) if len(chunk)]


def compute_dataset(
    points: np.ndarray,
    *,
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

    for indices, chunk_vectors, chunk_endpoints, chunk_labels in results:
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
    points: np.ndarray,
    vectors: np.ndarray,
    endpoints: np.ndarray,
    labels: np.ndarray,
) -> None:
    features = np.concatenate([points, vectors], axis=1)
    targets = np.eye(vf.K, dtype=np.float32)[labels]
    np.savez_compressed(
        path,
        points=points.astype(np.float32),
        vectors=vectors.astype(np.float32),
        features=features.astype(np.float32),
        endpoints=endpoints.astype(np.float32),
        labels=labels.astype(np.int64),
        targets=targets,
    )


def write_outputs(
    *,
    output_dir: Path,
    points: np.ndarray,
    vectors: np.ndarray,
    endpoints: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    metadata: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, indices in splits.items():
        write_npz_split(
            output_dir / f"{split_name}.npz",
            points=points[indices],
            vectors=vectors[indices],
            endpoints=endpoints[indices],
            labels=labels[indices],
        )

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="Generate a single-posterior basin-attraction dataset.")
    parser.add_argument("--num-samples", type=positive_int, default=1024, help="number of initial points")
    parser.add_argument("--plane-variance", type=positive_float, default=1.0, help="Gaussian variance in the simplex plane")
    parser.add_argument("--seed", type=int, default=20240613, help="random seed for points and splits")
    parser.add_argument("--workers", type=positive_int, default=default_workers, help="parallel CPU workers")
    parser.add_argument("--chunks-per-worker", type=positive_int, default=4, help="work chunks assigned per worker")
    parser.add_argument("--quadrature-order", type=positive_int, default=128, help="Gauss-Legendre quadrature order")
    parser.add_argument("--t-end", type=positive_float, default=10.0, help="final integration time")
    parser.add_argument("--steps", type=positive_int, default=40, help="number of RK4 integration steps")
    parser.add_argument("--train-frac", type=fraction, default=0.8, help="fraction of samples written to train.npz")
    parser.add_argument("--val-frac", type=fraction, default=0.1, help="fraction of samples written to val.npz")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="directory for generated dataset files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    points, basis = sample_simplex_plane_points(
        num_samples=args.num_samples,
        variance=args.plane_variance,
        seed=args.seed,
    )
    inside_simplex = np.all(points >= -1.0e-12, axis=1)

    print(
        f"Generated {len(points)} initial points on the simplex plane "
        f"({inside_simplex.sum()} inside the simplex)."
    )
    print(
        f"Computing initial vectors and RK4 endpoints with "
        f"{min(args.workers, len(points))} worker(s), t_end={args.t_end:g}, steps={args.steps}."
    )

    vectors, endpoints, labels = compute_dataset(
        points,
        workers=args.workers,
        chunks_per_worker=args.chunks_per_worker,
        t_end=args.t_end,
        steps=args.steps,
        quadrature_order=args.quadrature_order,
    )
    splits = split_dataset(
        num_samples=args.num_samples,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed + 1,
    )

    counts = np.bincount(labels, minlength=vf.K)
    metadata: dict[str, object] = {
        "k": vf.K,
        "posterior": vf.POSTERIOR.tolist(),
        "vertices": vf.VERTICES.tolist(),
        "barycenter": vf.BARYCENTER.tolist(),
        "simplex_tangent_basis": basis.tolist(),
        "plane_distribution": "isotropic Gaussian in tangent coordinates",
        "plane_variance": args.plane_variance,
        "num_samples": args.num_samples,
        "inside_simplex_count": int(inside_simplex.sum()),
        "inside_simplex_fraction": float(inside_simplex.mean()),
        "t_end": args.t_end,
        "steps": args.steps,
        "quadrature_order": args.quadrature_order,
        "seed": args.seed,
        "workers": args.workers,
        "chunks_per_worker": args.chunks_per_worker,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "test_frac": 1.0 - args.train_frac - args.val_frac,
        "label_counts": counts.astype(int).tolist(),
        "feature_layout": ["initial_point", "initial_vector"],
        "feature_dim": 2 * vf.K,
        "target_dim": vf.K,
    }

    write_outputs(
        output_dir=args.output_dir,
        points=points,
        vectors=vectors,
        endpoints=endpoints,
        labels=labels,
        splits=splits,
        metadata=metadata,
    )

    count_text = ", ".join(f"vertex_{index + 1}: {count}" for index, count in enumerate(counts))
    print(f"Wrote dataset to {args.output_dir}. Label counts: {count_text}.")


if __name__ == "__main__":
    main()
