import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from dynamics.aircraft_state import AircraftState
from dynamics.fixed_wing import FixedWingAircraft

from guidance.controller import (
    GuidanceMeasurement,
    GuidanceConfig,
    ApproachController
)


SCENARIOS = {
    "centered": {
        "distance_m": 150.0,
        "cross_track_m": 0.0,
        "altitude_m": 15.0,
        "yaw_deg": 0.0
    },

    "offset_right": {
        "distance_m": 150.0,
        "cross_track_m": 10.0,
        "altitude_m": 15.0,
        "yaw_deg": 0.0
    },

    "offset_left": {
        "distance_m": 150.0,
        "cross_track_m": -10.0,
        "altitude_m": 15.0,
        "yaw_deg": 0.0
    },

    "heading_error": {
        "distance_m": 150.0,
        "cross_track_m": 0.0,
        "altitude_m": 15.0,
        "yaw_deg": 15.0
    },

    "too_high": {
        "distance_m": 150.0,
        "cross_track_m": 0.0,
        "altitude_m": 22.0,
        "yaw_deg": 0.0
    },

    "too_low": {
        "distance_m": 150.0,
        "cross_track_m": 0.0,
        "altitude_m": 8.0,
        "yaw_deg": 0.0
    },

    "combined": {
        "distance_m": 150.0,
        "cross_track_m": 15.0,
        "altitude_m": 20.0,
        "yaw_deg": 10.0
    }
}


def simulate(
    scenario_name,
    config=None,
    dt=0.05,
    max_time=30.0
):
    scenario = SCENARIOS[scenario_name]

    initial_state = AircraftState(
        distance_m=scenario["distance_m"],
        cross_track_m=scenario["cross_track_m"],
        altitude_m=scenario["altitude_m"],
        airspeed_mps=15.0,
        roll_rad=0.0,
        gamma_rad=0.0,
        yaw_rad=math.radians(scenario["yaw_deg"])
    )

    aircraft = FixedWingAircraft(
        state=initial_state
    )

    controller = ApproachController(config)

    history = []
    time = 0.0
    status = "TIMEOUT"

    while time < max_time:

        state = aircraft.state

        if state.altitude_m <= 0:
            status = "GROUND_CONTACT"
            break

        if state.distance_m <= 0:
            status = "THRESHOLD_REACHED"
            break

        measurement = GuidanceMeasurement(
            distance_m=state.distance_m,
            cross_track_m=state.cross_track_m,
            altitude_m=state.altitude_m,
            yaw_deg=state.yaw_deg
        )

        command, debug = controller.compute_command(
            measurement
        )

        history.append({
            "time": time,
            "distance": state.distance_m,
            "cross_track": state.cross_track_m,
            "altitude": state.altitude_m,
            "airspeed": state.airspeed_mps,
            "roll": state.roll_deg,
            "gamma": state.gamma_deg,
            "yaw": state.yaw_deg,

            **debug
        })

        aircraft.step(
            command,
            dt=dt,
            method="rk4"
        )

        time += dt

    final_state = aircraft.state

    if final_state.altitude_m <= 0:
        status = "GROUND_CONTACT"

    elif final_state.distance_m <= 0:
        status = "THRESHOLD_REACHED"

    return history, final_state, status, time


def plot_results(history, scenario_name):

    data = {
        key: np.array([
            row[key] for row in history
        ])
        for key in history[0]
    }

    t = data["time"]
    x = -data["distance"]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9)
    )

    fig.suptitle(
        f"Closed-Loop Approach: {scenario_name}",
        fontsize=16
    )

    # 1. Top-down trajectory
    ax = axes[0, 0]

    ax.plot(
        data["cross_track"],
        x,
        label="Aircraft"
    )

    ax.axvline(
        0,
        linestyle="--",
        label="Centreline"
    )

    ax.axhline(
        0,
        linestyle=":",
        label="Threshold"
    )

    ax.scatter(
        data["cross_track"][0],
        x[0],
        label="Start"
    )

    ax.scatter(
        data["cross_track"][-1],
        x[-1],
        label="End"
    )

    ax.set_xlabel("Cross-track (m)")
    ax.set_ylabel("Along-track (m)")
    ax.set_title("Top-down trajectory")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Glide-path tracking
    ax = axes[0, 1]

    ax.plot(
        x,
        data["altitude"],
        label="Actual altitude"
    )

    ax.plot(
        x,
        data["desired_altitude_m"],
        "--",
        label="Desired glide path"
    )

    ax.axhline(0, linestyle=":")

    ax.set_xlabel("Along-track (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("Vertical trajectory")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Cross-track error
    ax = axes[0, 2]

    ax.plot(t, data["cross_track"])
    ax.axhline(0, linestyle="--")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (m)")
    ax.set_title("Cross-track error")
    ax.grid(alpha=0.3)

    # 4. Heading tracking
    ax = axes[1, 0]

    ax.plot(
        t,
        data["yaw"],
        label="Actual heading"
    )

    ax.plot(
        t,
        data["desired_heading_deg"],
        "--",
        label="Desired heading"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Heading (deg)")
    ax.set_title("Heading response")
    ax.legend()
    ax.grid(alpha=0.3)

    # 5. Bank response
    ax = axes[1, 1]

    ax.plot(
        t,
        data["roll"],
        label="Actual bank"
    )

    ax.plot(
        t,
        data["bank_command_deg"],
        "--",
        label="Command"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Bank angle (deg)")
    ax.set_title("Bank-angle response")
    ax.legend()
    ax.grid(alpha=0.3)

    # 6. Flight-path angle response
    ax = axes[1, 2]

    ax.plot(
        t,
        data["gamma"],
        label="Actual gamma"
    )

    ax.plot(
        t,
        data["gamma_command_deg"],
        "--",
        label="Command"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Flight-path angle (deg)")
    ax.set_title("Vertical response")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    output_dir = (
        Path("results") / "guidance"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"{scenario_name}.png"
    )

    plt.savefig(output_path, dpi=150)

    print(f"\nSaved: {output_path}")

    plt.show()
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=SCENARIOS.keys(),
        default="offset_right"
    )

    parser.add_argument(
        "--lookahead",
        type=float,
        default=40.0
    )

    parser.add_argument(
        "--heading-gain",
        type=float,
        default=1.5
    )

    parser.add_argument(
        "--altitude-gain",
        type=float,
        default=0.8
    )

    args = parser.parse_args()

    config = GuidanceConfig(
        lookahead_m=args.lookahead,
        heading_gain=args.heading_gain,
        altitude_gain=args.altitude_gain
    )

    history, state, status, time = simulate(
        args.scenario,
        config=config
    )

    print("\nCLOSED-LOOP APPROACH")
    print("-" * 50)

    print(f"Scenario: {args.scenario}")
    print(f"Status: {status}")
    print(f"Time: {time:.2f} s")

    print("\nFINAL AIRCRAFT STATE")

    print(f"Distance: {state.distance_m:.3f} m")
    print(f"Cross-track: {state.cross_track_m:.3f} m")
    print(f"Altitude: {state.altitude_m:.3f} m")
    print(f"Airspeed: {state.airspeed_mps:.3f} m/s")
    print(f"Roll: {state.roll_deg:.3f} deg")
    print(f"Yaw: {state.yaw_deg:.3f} deg")
    print(f"Gamma: {state.gamma_deg:.3f} deg")

    aligned = (
        abs(state.cross_track_m) <= 1.0
        and abs(state.yaw_deg) <= 5.0
        and abs(state.roll_deg) <= 5.0
    )

    altitude_ok = (
        abs(
            state.altitude_m
            - config.threshold_height_m
        ) <= 0.75
    )

    approach_success = (
        status == "THRESHOLD_REACHED"
        and aligned
        and altitude_ok
    )

    print("\nAPPROACH EVALUATION")
    print(f"Lateral alignment: {aligned}")
    print(f"Altitude acceptable: {altitude_ok}")
    print(f"Approach successful: {approach_success}")

    plot_results(history, args.scenario)


if __name__ == "__main__":
    main()