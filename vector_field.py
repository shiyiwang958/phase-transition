#!/usr/bin/env python3
"""Plot the time-averaged vector field from vector_field.nb.

The Mathematica notebook defines F0(x) as a p_t-weighted time average of F.
For plotting, each worker handles an angular sector of the disk in the
simplex plane; the parent process combines all arrows into one figure.
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


EPS = 1.0e-3
DEFAULT_K = 3
DEFAULT_VARIANCE = 1.0
DEFAULT_POSTERIOR = np.array([0.6, 0.3, 0.1], dtype=float)

K = DEFAULT_K
VARIANCE = DEFAULT_VARIANCE
POSTERIOR = DEFAULT_POSTERIOR.copy()
VERTICES = np.eye(K, dtype=float)
BARYCENTER = np.full(K, 1.0 / K, dtype=float)
U = np.array([1.0, -1.0, 0.0], dtype=float) / math.sqrt(2.0)
V = np.array([1.0, 1.0, -2.0], dtype=float) / math.sqrt(6.0)
GAUSSIAN_NORM = (2.0 * math.pi * VARIANCE) ** (-K / 2.0)


@dataclass(frozen=True)
class SectorTask:
    """A set of angular samples owned by one worker."""

    worker_id: int
    theta_indices: np.ndarray
    nr: int
    ntheta: int
    radius: float
    quadrature_order: int
    k: int
    variance: float
    posterior: np.ndarray


def validate_dimension(value: int) -> int:
    """Return a valid ambient simplex dimension."""

    parsed = int(value)
    if parsed < 2:
        raise ValueError("ambient simplex dimension K must be at least 2")
    return parsed


def uniform_posterior(k: int) -> np.ndarray:
    """Return the default posterior for non-3D configurations."""

    return np.full(k, 1.0 / float(k), dtype=float)


def validate_posterior(values: Sequence[float] | np.ndarray, *, k: int | None = None) -> np.ndarray:
    """Return a validated posterior probability vector."""

    expected_k = K if k is None else validate_dimension(k)
    posterior = np.asarray(values, dtype=float)
    if posterior.shape != (expected_k,):
        raise ValueError(f"posterior must have length {expected_k}, got shape {posterior.shape}")
    if not np.all(np.isfinite(posterior)):
        raise ValueError("posterior entries must be finite")
    if np.any(posterior < 0.0):
        raise ValueError("posterior entries must be nonnegative")
    total = float(np.sum(posterior))
    if total <= 0.0:
        raise ValueError("posterior entries must sum to a positive value")
    posterior = posterior / total
    return posterior


def configure_dimension(
    k: int,
    *,
    posterior: Sequence[float] | np.ndarray | None = None,
    variance: float | None = None,
) -> np.ndarray:
    """Configure the ambient dimension used by F0 evaluations."""

    global K, VARIANCE, POSTERIOR, VERTICES, BARYCENTER, GAUSSIAN_NORM

    new_k = validate_dimension(k)
    new_variance = VARIANCE if variance is None else float(variance)
    if not math.isfinite(new_variance) or new_variance <= 0.0:
        raise ValueError("variance must be positive and finite")

    if posterior is None:
        if POSTERIOR.shape == (new_k,):
            posterior_values = POSTERIOR
        elif new_k == DEFAULT_K:
            posterior_values = DEFAULT_POSTERIOR
        else:
            posterior_values = uniform_posterior(new_k)
    else:
        posterior_values = posterior

    K = new_k
    VARIANCE = new_variance
    POSTERIOR = validate_posterior(posterior_values, k=K)
    VERTICES = np.eye(K, dtype=float)
    BARYCENTER = np.full(K, 1.0 / float(K), dtype=float)
    GAUSSIAN_NORM = (2.0 * math.pi * VARIANCE) ** (-K / 2.0)
    return POSTERIOR


def set_posterior(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Update the module-level posterior used by F0 evaluations."""

    global POSTERIOR
    POSTERIOR = validate_posterior(values)
    return POSTERIOR


def parse_posterior_values(values: Sequence[str]) -> np.ndarray:
    """Parse either '--posterior 0.5 0.25 0.25' or '--posterior 0.5,0.25,0.25'."""

    raw_values: list[str] = []
    for value in values:
        raw_values.extend(part for part in str(value).split(",") if part)

    if len(raw_values) != K:
        raise argparse.ArgumentTypeError(f"--posterior requires {K} values")

    try:
        return validate_posterior([float(value) for value in raw_values])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def simplex_circle_points_for_thetas(
    theta_indices: Iterable[int],
    *,
    nr: int,
    ntheta: int,
    radius: float,
) -> np.ndarray:
    """Return points in the simplex plane for selected angular indices."""

    if K != 3:
        raise ValueError("simplex_circle_points_for_thetas only supports K=3")

    points: list[np.ndarray] = []
    rhos = np.linspace(0.0, radius, nr + 1)

    for theta_index in theta_indices:
        theta = 2.0 * math.pi * float(theta_index) / float(ntheta)
        direction = math.cos(theta) * U + math.sin(theta) * V
        for rho in rhos:
            points.append(BARYCENTER + rho * direction)

    if not points:
        return np.empty((0, K), dtype=float)
    return np.vstack(points)


def quadrature_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes for u = -log(1 - t), t in [0, 1 - EPS]."""

    raw_nodes, raw_weights = np.polynomial.legendre.leggauss(order)
    upper = math.log(1.0 / EPS)
    nodes = 0.5 * upper * (raw_nodes + 1.0)
    weights = 0.5 * upper * raw_weights
    return nodes, weights


def integrated_vertex_weights(point: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute integral weights A_i for F0(point).

    With s = 1 - t and u = -log(s),

        A_i = integral posterior_i * phi(e_i + (x - e_i) / s) * s^(-K) ds

    becomes

        A_i = integral posterior_i * phi(e_i + (x - e_i) * exp(u)) * exp((K - 1)u) du.

    Then F0(x) = sum_i A_i (e_i - x) / sum_i A_i.
    """

    exp_u = np.exp(nodes)
    log_jacobian = (K - 1) * nodes
    accum = np.zeros(K, dtype=float)

    for vertex_index, vertex in enumerate(VERTICES):
        samples = vertex + (point - vertex) * exp_u[:, None]
        deltas = samples - BARYCENTER
        squared_norms = np.einsum("ij,ij->i", deltas, deltas)
        phi = GAUSSIAN_NORM * np.exp(-squared_norms / (2.0 * VARIANCE))
        integrand = POSTERIOR[vertex_index] * phi * np.exp(log_jacobian)
        accum[vertex_index] = float(np.dot(weights, integrand))

    return accum


def mean_velocity(point: np.ndarray, nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Evaluate the notebook's F0 at one point."""

    vertex_weights = integrated_vertex_weights(point, nodes, weights)
    occupancy = float(np.sum(vertex_weights))
    if occupancy <= 1.0e-300:
        return np.zeros(K, dtype=float)

    return np.sum(vertex_weights[:, None] * (VERTICES - point), axis=0) / occupancy


def compute_sector(task: SectorTask) -> tuple[np.ndarray, np.ndarray]:
    """Compute F0 arrows for one angular sector."""

    configure_dimension(task.k, posterior=task.posterior, variance=task.variance)
    nodes, weights = quadrature_nodes(task.quadrature_order)
    points = simplex_circle_points_for_thetas(
        task.theta_indices,
        nr=task.nr,
        ntheta=task.ntheta,
        radius=task.radius,
    )
    vectors = np.vstack([mean_velocity(point, nodes, weights) for point in points])
    return points, vectors


def split_theta_indices(ntheta: int, workers: int) -> list[np.ndarray]:
    """Split angular regions as evenly as possible across workers."""

    effective_workers = max(1, min(workers, ntheta))
    return [chunk.astype(int) for chunk in np.array_split(np.arange(ntheta), effective_workers) if len(chunk)]


def compute_vector_field(
    *,
    nr: int,
    ntheta: int,
    radius: float,
    workers: int,
    quadrature_order: int,
    posterior: np.ndarray | None = None,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute all points and F0 vectors, parallelized by disk sectors."""

    if k is not None:
        configure_dimension(k)
    if K != 3:
        raise ValueError("compute_vector_field only supports K=3 because it samples a 2D disk for plotting")

    posterior_array = set_posterior(POSTERIOR if posterior is None else posterior)
    theta_chunks = split_theta_indices(ntheta, workers)
    tasks = [
        SectorTask(
            worker_id=index,
            theta_indices=chunk,
            nr=nr,
            ntheta=ntheta,
            radius=radius,
            quadrature_order=quadrature_order,
            k=K,
            variance=VARIANCE,
            posterior=posterior_array,
        )
        for index, chunk in enumerate(theta_chunks)
    ]

    if len(tasks) == 1:
        results = [compute_sector(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
            results = list(executor.map(compute_sector, tasks))

    points = np.vstack([result[0] for result in results])
    vectors = np.vstack([result[1] for result in results])
    return points, vectors


def equal_axis_3d(ax: plt.Axes, points: np.ndarray) -> None:
    """Give a 3D axis equal data scaling."""

    minima = points.min(axis=0)
    maxima = points.max(axis=0)
    centers = 0.5 * (minima + maxima)
    half_range = 0.5 * float(np.max(maxima - minima))
    padding = 0.08
    half_range *= 1.0 + padding

    ax.set_xlim(centers[0] - half_range, centers[0] + half_range)
    ax.set_ylim(centers[1] + half_range, centers[1] - half_range)
    ax.set_zlim(centers[2] - half_range, centers[2] + half_range)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def draw_plot(
    points: np.ndarray,
    vectors: np.ndarray,
    *,
    output: Path,
    radius: float,
    scale: float,
    dpi: int,
) -> None:
    """Draw the simplex, disk boundary, and combined vector field."""

    if K != 3:
        raise ValueError("draw_plot only supports K=3")

    fig = plt.figure(figsize=(9.5, 8.0), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    simplex = Poly3DCollection([VERTICES], alpha=0.22, facecolor="#8ecae6", edgecolor="black", linewidth=1.3)
    ax.add_collection3d(simplex)
    closed_vertices = np.vstack([VERTICES, VERTICES[0]])
    ax.plot(closed_vertices[:, 0], closed_vertices[:, 1], closed_vertices[:, 2], color="black", linewidth=1.6)

    theta_boundary = np.linspace(0.0, 2.0 * math.pi, 241)
    boundary = np.array(
        [BARYCENTER + radius * (math.cos(theta) * U + math.sin(theta) * V) for theta in theta_boundary]
    )
    ax.plot(boundary[:, 0], boundary[:, 1], boundary[:, 2], color="#d00000", linewidth=1.8)

    magnitudes = np.linalg.norm(vectors, axis=1)
    colors = plt.cm.viridis(magnitudes / max(float(magnitudes.max()), 1.0e-12))
    ax.quiver(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        vectors[:, 0],
        vectors[:, 1],
        vectors[:, 2],
        length=scale,
        normalize=False,
        colors=colors,
        arrow_length_ratio=0.25,
        linewidth=0.9,
    )

    for index, vertex in enumerate(VERTICES):
        label_direction = vertex - BARYCENTER
        label_position = vertex + 0.08 * label_direction / np.linalg.norm(label_direction)
        ax.text(
            label_position[0],
            label_position[1],
            label_position[2],
            f"p{index + 1}={POSTERIOR[index]:.2f}",
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=23.0, azim=-52.0)
    equal_axis_3d(ax, np.vstack([points, boundary, VERTICES]))
    ax.grid(False)
    ax.set_title("Time-averaged vector field F0 on simplex disk")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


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


def parse_args() -> argparse.Namespace:
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="Plot the F0 vector field from vector_field.nb.")
    parser.add_argument("--k", type=dimension_int, default=DEFAULT_K, help="ambient simplex dimension")
    parser.add_argument("--nr", type=positive_int, default=8, help="number of radial intervals")
    parser.add_argument("--ntheta", type=positive_int, default=30, help="number of angular sectors")
    parser.add_argument("--radius", type=float, default=math.sqrt(VARIANCE), help="disk radius in the simplex plane")
    parser.add_argument("--scale", type=float, default=1.0, help="Matplotlib quiver arrow length multiplier")
    parser.add_argument("--workers", type=positive_int, default=default_workers, help="parallel CPU workers")
    parser.add_argument("--quadrature-order", type=positive_int, default=128, help="Gauss-Legendre quadrature order")
    parser.add_argument("--dpi", type=positive_int, default=220, help="output PNG resolution")
    parser.add_argument(
        "--posterior",
        nargs="+",
        default=None,
        metavar="P",
        help="posterior probabilities, e.g. '--posterior 0.5 0.25 0.25' or '--posterior 0.5,0.25,0.25'",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output_plots") / "vector_field_F0.png",
        help="output plot path",
    )
    args = parser.parse_args()
    configure_dimension(args.k)
    if args.posterior is None:
        args.posterior = POSTERIOR
    else:
        args.posterior = parse_posterior_values(args.posterior)
    return args


def main() -> None:
    args = parse_args()
    points, vectors = compute_vector_field(
        nr=args.nr,
        ntheta=args.ntheta,
        radius=args.radius,
        workers=args.workers,
        quadrature_order=args.quadrature_order,
        posterior=args.posterior,
        k=args.k,
    )
    draw_plot(points, vectors, output=args.output, radius=args.radius, scale=args.scale, dpi=args.dpi)
    posterior_text = ", ".join(f"{value:.6g}" for value in POSTERIOR)
    print(
        f"Wrote {args.output} using {min(args.workers, args.ntheta)} worker region(s) "
        f"with posterior [{posterior_text}]."
    )


if __name__ == "__main__":
    main()
