import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dynamics.aircraft_state import (
    AircraftState,
    AircraftCommand
)

from dynamics.fixed_wing import FixedWingAircraft


SCENARIOS = {

    "straight": AircraftCommand(
        airspeed_mps=15,
        roll_deg=0,
        gamma_deg=0
    ),

    "right_turn": AircraftCommand(
        airspeed_mps=15,
        roll_deg=20,
        gamma_deg=0
    ),

    "left_turn": AircraftCommand(
        airspeed_mps=15,
        roll_deg=-20,
        gamma_deg=0
    ),

    "descent": AircraftCommand(
        airspeed_mps=15,
        roll_deg=0,
        gamma_deg=-5
    ),

    "climb": AircraftCommand(
        airspeed_mps=15,
        roll_deg=0,
        gamma_deg=5
    ),

    "combined": AircraftCommand(
        airspeed_mps=18,
        roll_deg=-15,
        gamma_deg=-5
    )
}


def simulate(
    scenario,
    duration=8.0,
    dt=0.05,
    method="rk4"
):

    initial_state = AircraftState(
        distance_m=150.0,
        cross_track_m=10.0,
        altitude_m=20.0,
        airspeed_mps=15.0
    )

    aircraft = FixedWingAircraft(
        state=initial_state
    )

    command = SCENARIOS[scenario]

    times = [0.0]

    history = [
        aircraft.state.to_vector()
    ]

    n_steps = int(round(duration / dt))

    for _ in range(n_steps):

        state = aircraft.step(
            command,
            dt=dt,
            method=method
        )

        times.append(aircraft.time)

        history.append(state.to_vector())

        # Stop at ground contact.
        # No touchdown physics implemented yet.

        if state.altitude_m <= 0:

            print("Ground contact reached")

            break

    return (
        np.array(times),
        np.array(history),
        aircraft
    )


def plot_results(
    times,
    history,
    aircraft,
    scenario,
    show=True
):

    d = history[:, 0]
    e = history[:, 1]
    h = history[:, 2]

    speed = history[:, 3]

    roll = np.degrees(history[:, 4])
    gamma = np.degrees(history[:, 5])

    yaw = np.degrees(
        np.unwrap(history[:, 6])
    )

    pitch = gamma + aircraft.config.alpha_deg

    command = SCENARIOS[scenario]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    fig.suptitle(
        f"Fixed-Wing Simulation: {scenario}",
        fontsize=16
    )

    # ---------------------------
    # 1. Top-down trajectory
    # ---------------------------

    ax = axes[0, 0]

    ax.plot(e, -d, label="Trajectory")

    ax.axvline(
        0,
        linestyle="--",
        label="Runway centreline"
    )

    ax.axhline(
        0,
        linestyle=":",
        label="Threshold"
    )

    ax.scatter(e[0], -d[0], label="Start")
    ax.scatter(e[-1], -d[-1], label="End")

    ax.set_xlabel("Cross-track (m)")
    ax.set_ylabel("Along-track (m)")
    ax.set_title("Top-down trajectory")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()

    # ---------------------------
    # 2. Side view
    # ---------------------------

    ax = axes[0, 1]

    ax.plot(-d, h)

    ax.axhline(0, linestyle="--")

    ax.set_xlabel("Along-track (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("Side-view trajectory")

    # ---------------------------
    # 3. Airspeed response
    # ---------------------------

    ax = axes[0, 2]

    ax.plot(times, speed, label="Actual")

    ax.axhline(
        command.airspeed_mps,
        linestyle="--",
        label="Command"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Airspeed (m/s)")
    ax.set_title("Airspeed response")
    ax.legend()

    # ---------------------------
    # 4. Roll response
    # ---------------------------

    ax = axes[1, 0]

    ax.plot(times, roll, label="Actual")

    ax.axhline(
        command.roll_deg,
        linestyle="--",
        label="Command"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Roll (deg)")
    ax.set_title("Bank-angle response")
    ax.legend()

    # ---------------------------
    # 5. Heading
    # ---------------------------

    ax = axes[1, 1]

    ax.plot(times, yaw)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Yaw (deg)")
    ax.set_title("Heading evolution")

    # ---------------------------
    # 6. Flight-path and pitch
    # ---------------------------

    ax = axes[1, 2]

    ax.plot(
        times, gamma,
        label="Flight-path angle"
    )

    ax.plot(
        times, pitch,
        label="Pitch attitude"
    )

    ax.axhline(
        command.gamma_deg,
        linestyle="--",
        label="Gamma command"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title("Vertical response")
    ax.legend()

    for ax in axes.flat:

        ax.grid(True, alpha=0.3)

    fig.tight_layout()

    output_dir = Path("results") / "dynamics"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"{scenario}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"\nSaved: {output_path}")

    if show:

        plt.show()

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="straight"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=8.0
    )

    parser.add_argument(
        "--dt",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--method",
        choices=["euler", "rk4"],
        default="rk4"
    )

    parser.add_argument(
        "--no-show",
        action="store_true"
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("Duration must be positive")

    times, history, aircraft = simulate(
        scenario=args.scenario,
        duration=args.duration,
        dt=args.dt,
        method=args.method
    )

    state = aircraft.state

    print("\nAIRCRAFT SIMULATION")
    print("-" * 50)

    print("Scenario:", args.scenario)
    print("Integration:", args.method)

    print(f"Simulation time: {aircraft.time:.2f} s")

    print("\nFINAL AIRCRAFT STATE")

    print(f"Distance: {state.distance_m:.3f} m")
    print(f"Cross-track: {state.cross_track_m:.3f} m")
    print(f"Altitude: {state.altitude_m:.3f} m")
    print(f"Airspeed: {state.airspeed_mps:.3f} m/s")

    print(f"Roll: {state.roll_deg:.3f} deg")
    print(f"Gamma: {state.gamma_deg:.3f} deg")
    print(f"Yaw: {state.yaw_deg:.3f} deg")

    print(
        f"Pitch: "
        f"{state.pitch_deg(aircraft.config.alpha_deg):.3f} deg"
    )

    plot_results(
        times,
        history,
        aircraft,
        args.scenario,
        show=not args.no_show
    )


if __name__ == "__main__":
    main()