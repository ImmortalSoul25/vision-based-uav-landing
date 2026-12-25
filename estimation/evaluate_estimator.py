import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from estimation.state_estimator import (
    NavigationState,
    MotionMeasurement,
    StateEstimator,
    EstimatorStatus,
    wrap_angle
)


def calculate_rmse(errors):

    errors = np.asarray(errors)

    valid = np.isfinite(errors)

    if not np.any(valid):
        return np.nan

    return np.sqrt(
        np.mean(errors[valid] ** 2)
    )


def run_experiment():

    rng = np.random.default_rng(42)

    dt = 0.1

    times = np.arange(
        101, dtype=float
    ) * dt

    n = len(times)

    estimator = StateEstimator()

    truth = np.zeros((n, 4))

    measurements = np.full(
        (n, 4), np.nan
    )

    estimates = np.full(
        (n, 4), np.nan
    )

    outage_age = np.zeros(n)

    status_history = []

    accepted_history = np.zeros(
        n, dtype=bool
    )

    noise_std = np.array([
        0.8,
        0.15,
        0.15,
        np.deg2rad(0.1)
    ])

    true_speed = 15.0

    true_gamma = np.deg2rad(-5.0)

    horizontal_speed = (
        true_speed * np.cos(true_gamma)
    )

    vertical_speed = (
        true_speed * np.sin(true_gamma)
    )

    for i, t in enumerate(times):

        # Ground truth: evaluation only
        true_state = np.array([
            150.0 - horizontal_speed * t,
            5.0,
            15.0 + vertical_speed * t,
            0.0
        ])

        truth[i] = true_state

        # Idealized onboard navigation sensors
        # with deliberately introduced errors.
        motion = MotionMeasurement(
            airspeed=(
                true_speed
                + 0.2
                + rng.normal(0, 0.1)
            ),
            gamma=(
                true_gamma
                + np.deg2rad(0.1)
                + rng.normal(
                    0, np.deg2rad(0.05)
                )
            ),
            yaw_rate=(
                np.deg2rad(0.1)
                + rng.normal(
                    0, np.deg2rad(0.05)
                )
            )
        )

        short_outage = 30 <= i < 37

        long_outage = 65 <= i < 78

        measurement = None

        if not (short_outage or long_outage):

            noisy_state = (
                true_state
                + rng.normal(0, noise_std)
            )

            # Deliberately incorrect visual pose.
            if i == 50:

                noisy_state[0] += 15.0
                noisy_state[1] += 8.0
                noisy_state[2] += 4.0
                noisy_state[3] += np.deg2rad(20)

            measurements[i] = noisy_state

            measurement = (
                NavigationState.from_array(
                    noisy_state
                )
            )

        # Predict from previous frame to current frame.
        # There is no elapsed interval at t = 0.
        if i > 0:
            estimator.predict(motion, dt)

        if measurement is not None:

            accepted_history[i] = (
                estimator.correct(measurement)
            )

        if estimator.initialized:

            estimates[i] = (
                estimator.state.as_array()
            )

        outage_age[i] = (
            estimator.time_since_update
        )

        status_history.append(
            estimator.status
        )

    return {
        "times": times,
        "truth": truth,
        "measurements": measurements,
        "estimates": estimates,
        "outage_age": outage_age,
        "statuses": status_history,
        "accepted": accepted_history,
        "estimator": estimator
    }


def print_results(data):

    truth = data["truth"]

    measurements = data["measurements"]

    estimates = data["estimates"]

    estimator = data["estimator"]

    accepted = data["accepted"]

    visual_errors = measurements - truth

    filtered_errors = estimates - truth

    visual_errors[:, 3] = np.rad2deg(
        wrap_angle(visual_errors[:, 3])
    )

    filtered_errors[:, 3] = np.rad2deg(
        wrap_angle(filtered_errors[:, 3])
    )

    print("\nSTATE ESTIMATION EVALUATION")
    print("-" * 65)

    print(
        f"{'Variable':<15}"
        f"{'Raw RMSE':>12}"
        f"{'Matched RMSE':>16}"
        f"{'All est. RMSE':>16}"
    )

    names = [
        "Distance (m)",
        "Cross-track (m)",
        "Altitude (m)",
        "Yaw (deg)"
    ]

    for j, name in enumerate(names):

        available = np.isfinite(
            measurements[:, j]
        )

        raw_rmse = calculate_rmse(
            visual_errors[available, j]
        )

        matched_rmse = calculate_rmse(
            filtered_errors[available, j]
        )

        all_rmse = calculate_rmse(
            filtered_errors[:, j]
        )

        print(
            f"{name:<15}"
            f"{raw_rmse:>12.4f}"
            f"{matched_rmse:>16.4f}"
            f"{all_rmse:>16.4f}"
        )

    print("\nAccepted measurements:",
          estimator.accepted_measurements)

    print("Rejected measurements:",
          estimator.rejected_measurements)

    print("Missing measurements:",
          np.sum(
              ~np.isfinite(measurements[:, 0])
          ))

    print("Injected outlier accepted:",
          accepted[50])

    unreliable_count = sum(
        status == EstimatorStatus.UNRELIABLE
        for status in data["statuses"]
    )

    print("Unreliable frames:",
          unreliable_count)

    print("Maximum outage age:",
          f"{np.max(data['outage_age']):.2f} s")


def plot_results(data):

    times = data["times"]

    truth = data["truth"].copy()

    measurements = data["measurements"].copy()

    estimates = data["estimates"].copy()

    truth[:, 3] = np.rad2deg(truth[:, 3])

    measurements[:, 3] = np.rad2deg(
        measurements[:, 3]
    )

    estimates[:, 3] = np.rad2deg(
        estimates[:, 3]
    )

    fig, axes = plt.subplots(
        3, 2, figsize=(15, 11)
    )

    axes = axes.ravel()

    names = [
        "Distance (m)",
        "Cross-track (m)",
        "Altitude (m)",
        "Yaw (deg)"
    ]

    for j in range(4):

        ax = axes[j]

        ax.plot(
            times,
            truth[:, j],
            label="Ground truth",
            linewidth=2
        )

        ax.scatter(
            times,
            measurements[:, j],
            s=10,
            alpha=0.5,
            label="Raw vision"
        )

        ax.plot(
            times,
            estimates[:, j],
            label="Filtered estimate",
            linewidth=1.5
        )

        ax.set_title(names[j])

        ax.set_xlabel("Time (s)")

        ax.grid(alpha=0.3)

        ax.legend()

    axes[4].plot(
        times,
        data["outage_age"]
    )

    axes[4].axhline(
        1.0,
        color="red",
        linestyle="--",
        label="Prediction limit"
    )

    axes[4].set_title(
        "Time since accepted visual pose"
    )

    axes[4].set_ylabel("Seconds")

    axes[4].legend()

    status_values = {
        EstimatorStatus.UNINITIALIZED: 0,
        EstimatorStatus.UNRELIABLE: 1,
        EstimatorStatus.PREDICTING: 2,
        EstimatorStatus.TRACKING: 3
    }

    numeric_status = [
        status_values[s]
        for s in data["statuses"]
    ]

    axes[5].step(
        times,
        numeric_status,
        where="post"
    )

    axes[5].set_yticks(
        [0, 1, 2, 3],
        [
            "UNINITIALIZED",
            "UNRELIABLE",
            "PREDICTING",
            "TRACKING"
        ]
    )

    axes[5].set_title(
        "Estimator status"
    )

    for ax in axes:

        ax.axvspan(
            3.0, 3.7,
            color="orange",
            alpha=0.1
        )

        ax.axvspan(
            6.5, 7.8,
            color="red",
            alpha=0.08
        )

        ax.axvline(
            5.0,
            color="red",
            linestyle=":",
            alpha=0.6
        )

        ax.set_xlabel("Time (s)")

        ax.grid(alpha=0.3)

    fig.suptitle(
        "Prediction-Correction State Estimation",
        fontsize=16
    )

    fig.tight_layout()

    output_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "estimation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "estimator_evaluation.png"
    )

    fig.savefig(
        output_path,
        dpi=150
    )

    print("\nSaved:", output_path)

    plt.show()


if __name__ == "__main__":

    data = run_experiment()

    print_results(data)

    plot_results(data)