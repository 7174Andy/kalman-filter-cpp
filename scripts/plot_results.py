"""Plot the output of the EKF localization simulation.

Reads results/run.csv (written by ./build/app) and data/landmarks.csv, and
saves figures to docs/. Works at every stage of the project: it plots only
the columns that exist in run.csv.

    Stage D:   t, true_x, true_y, true_theta              -> trajectory
    Stage E:   + dr_x, dr_y, dr_theta                      -> + dead reckoning
    Stage G/H: + ekf_x, ekf_y, ekf_theta, P_xx, P_xy, ... -> + EKF, ellipses,
                                                              error plot

Usage (from the project root):
    python3 scripts/plot_results.py
    python3 scripts/plot_results.py --run results/run.csv --out docs --show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

TRUTH_STYLE = dict(color="black", linewidth=1.8, label="Truth")
DR_STYLE = dict(color="0.55", linewidth=1.4, linestyle="--", label="Dead reckoning")
EKF_STYLE = dict(color="tab:blue", linewidth=1.4, label="EKF")


def wrap(angle):
    """Wrap angles in radians to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def has(df, *columns):
    return all(c in df.columns for c in columns)


def position_rmse(df, prefix):
    err = np.hypot(df[f"{prefix}_x"] - df.true_x, df[f"{prefix}_y"] - df.true_y)
    return float(np.sqrt(np.mean(err**2)))


def add_covariance_ellipse(ax, x, y, pxx, pxy, pyy, n_sigma=3.0):
    """Draw the n-sigma ellipse of a 2x2 position covariance at (x, y)."""
    cov = np.array([[pxx, pxy], [pxy, pyy]])
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 0.0, None)  # guard tiny negative round-off
    angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
    width, height = 2 * n_sigma * np.sqrt(eigvals[::-1])
    ax.add_patch(
        Ellipse((x, y), width, height, angle=angle, fill=False,
                edgecolor=EKF_STYLE["color"], linewidth=0.8, alpha=0.7)
    )


def plot_trajectory(run, landmarks, out_dir, ellipse_every):
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(landmarks.x, landmarks.y, marker="^", s=70, color="tab:orange",
               edgecolor="black", linewidth=0.6, zorder=3, label="Landmarks")
    for lm in landmarks.itertuples():
        ax.annotate(str(lm.id), (lm.x, lm.y), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color="0.3")

    ax.plot(run.true_x, run.true_y, **TRUTH_STYLE)
    if has(run, "dr_x", "dr_y"):
        ax.plot(run.dr_x, run.dr_y, **DR_STYLE)
    if has(run, "ekf_x", "ekf_y"):
        ax.plot(run.ekf_x, run.ekf_y, **EKF_STYLE)
        if has(run, "P_xx", "P_xy", "P_yy"):
            for row in run.iloc[::ellipse_every].itertuples():
                add_covariance_ellipse(ax, row.ekf_x, row.ekf_y,
                                       row.P_xx, row.P_xy, row.P_yy)

    start = run.iloc[0]
    ax.plot(start.true_x, start.true_y, "o", color="black", markersize=6, zorder=4)
    ax.annotate("start", (start.true_x, start.true_y), textcoords="offset points",
                xytext=(8, -12), fontsize=9)

    title = "Robot trajectory"
    if has(run, "ekf_x"):
        title += "  (ellipses: EKF 3\u03c3 position uncertainty)"
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(True, color="0.9")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    path = out_dir / "trajectory.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    return fig


def plot_errors(run, out_dir):
    """EKF error vs time with +/-3 sigma bounds (needs ekf_* and P_* columns)."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    rows = [
        ("x", run.ekf_x - run.true_x, run.P_xx, "x error (m)"),
        ("y", run.ekf_y - run.true_y, run.P_yy, "y error (m)"),
        ("theta", wrap(run.ekf_theta - run.true_theta), run.P_thetatheta,
         "\u03b8 error (rad)"),
    ]
    for ax, (_, err, var, label) in zip(axes, rows):
        bound = 3 * np.sqrt(np.clip(var, 0.0, None))
        ax.fill_between(run.t, -bound, bound, color="tab:blue", alpha=0.15,
                        label="\u00b13\u03c3")
        ax.plot(run.t, err, color="black", linewidth=1.0, label="EKF \u2212 truth")
        ax.axhline(0, color="0.6", linewidth=0.6)
        inside = float(np.mean(np.abs(err) <= bound)) * 100
        ax.set_ylabel(label)
        ax.set_title(f"{inside:.1f}% of steps inside \u00b13\u03c3", fontsize=9,
                     loc="right")
        ax.grid(True, color="0.9")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("EKF error with 3\u03c3 bounds")
    fig.tight_layout()

    path = out_dir / "errors.png"
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="results/run.csv")
    parser.add_argument("--landmarks", default="data/landmarks.csv")
    parser.add_argument("--out", default="docs", help="folder for the PNGs")
    parser.add_argument("--ellipse-every", type=int, default=40,
                        help="draw a covariance ellipse every N steps")
    parser.add_argument("--show", action="store_true", help="also open a window")
    args = parser.parse_args()

    run = pd.read_csv(args.run)
    landmarks = pd.read_csv(args.landmarks)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(run)} rows ({run.t.iloc[0]:.1f} to {run.t.iloc[-1]:.1f} s) "
          f"and {len(landmarks)} landmarks")
    for prefix, name in (("dr", "Dead reckoning"), ("ekf", "EKF")):
        if has(run, f"{prefix}_x", f"{prefix}_y"):
            print(f"{name} position RMSE: {position_rmse(run, prefix):.3f} m")

    plot_trajectory(run, landmarks, out_dir, args.ellipse_every)
    if has(run, "ekf_x", "ekf_y", "ekf_theta", "P_xx", "P_yy", "P_thetatheta"):
        plot_errors(run, out_dir)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
