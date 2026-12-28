import numpy as np
from dynamics.wind import WindProfile

from dynamics.aircraft_state import (
    AircraftState,
    AircraftCommand,
    AircraftConfig
)


def wrap_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi


class FixedWingAircraft:

    def __init__(self, state=None, config=None, *, wind: WindProfile = WindProfile()):
        self.wind = wind

        self.state = (
            state if state is not None
            else AircraftState()
        )

        self.config = (
            config if config is not None
            else AircraftConfig()
        )

        c = self.config

        if min(
            c.tau_roll,
            c.tau_gamma,
            c.tau_speed
        ) <= 0:
            raise ValueError(
                "Time constants must be positive"
            )

        if not 0 < c.min_airspeed <= c.max_airspeed:
            raise ValueError("Invalid airspeed limits")

        if not 0 < c.max_roll_deg < 90:
            raise ValueError("Invalid roll limit")

        if not -90 < c.min_gamma_deg <= c.max_gamma_deg < 90:
            raise ValueError("Invalid flight-path limits")

        if not np.isfinite(self.state.to_vector()).all():
            raise ValueError("Invalid initial state")

        if not (
            c.min_airspeed
            <= self.state.airspeed_mps
            <= c.max_airspeed
        ):
            raise ValueError("Initial airspeed outside limits")

        if abs(self.state.roll_deg) > c.max_roll_deg:
            raise ValueError("Initial roll outside limits")

        if not (
            c.min_gamma_deg
            <= self.state.gamma_deg
            <= c.max_gamma_deg
        ):
            raise ValueError("Initial gamma outside limits")

        self.time = 0.0

    def limit_command(self, command):

        c = self.config

        values = [
            command.airspeed_mps,
            command.roll_deg,
            command.gamma_deg
        ]

        if not np.isfinite(values).all():
            raise ValueError("Invalid aircraft command")

        speed = np.clip(
            command.airspeed_mps,
            c.min_airspeed,
            c.max_airspeed
        )

        roll = np.clip(
            command.roll_deg,
            -c.max_roll_deg,
            c.max_roll_deg
        )

        gamma = np.clip(
            command.gamma_deg,
            c.min_gamma_deg,
            c.max_gamma_deg
        )

        return AircraftCommand(
            airspeed_mps=float(speed),
            roll_deg=float(roll),
            gamma_deg=float(gamma)
        )

    def derivatives(self, vector, command, time_s=None):

        c = self.config

        d, e, h, V, phi, gamma, psi = vector

        if V <= 0:
            raise ValueError("Airspeed must be positive")

        command = self.limit_command(command)

        V_cmd = command.airspeed_mps

        phi_cmd = np.radians(command.roll_deg)

        gamma_cmd = np.radians(command.gamma_deg)

        # Translational kinematics

        d_dot = (
            -V * np.cos(gamma) * np.cos(psi)
        )

        e_dot = (
            V * np.cos(gamma) * np.sin(psi)
        )

        along, right = self.wind.at(self.time if time_s is None else time_s)
        d_dot -= along
        e_dot += right
        h_dot = V * np.sin(gamma)

        # Airspeed response

        V_dot = (
            V_cmd - V
        ) / c.tau_speed

        # Roll response

        phi_dot = (
            phi_cmd - phi
        ) / c.tau_roll

        # Flight-path response

        gamma_dot = (
            gamma_cmd - gamma
        ) / c.tau_gamma

        # Coordinated turn

        psi_dot = (
            c.gravity * np.tan(phi) / V
        )

        return np.array([
            d_dot,
            e_dot,
            h_dot,
            V_dot,
            phi_dot,
            gamma_dot,
            psi_dot
        ])

    def step(self, command, dt=0.05, method="rk4"):

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid time step")

        # Avoid excessively large integration steps.
        max_dt = 0.2 * min(
            self.config.tau_roll,
            self.config.tau_gamma,
            self.config.tau_speed
        )

        if dt > max_dt + 1e-12:
            raise ValueError(
                f"Time step must not exceed {max_dt:.3f} s"
            )

        x = self.state.to_vector()

        command = self.limit_command(command)

        if method == "euler":

            dx = self.derivatives(x, command)

            x_next = x + dt * dx

        elif method == "rk4":

            k1 = self.derivatives(
                x, command
            )

            k2 = self.derivatives(
                x + 0.5 * dt * k1,
                command, self.time + dt / 2
            )

            k3 = self.derivatives(
                x + 0.5 * dt * k2,
                command, self.time + dt / 2
            )

            k4 = self.derivatives(
                x + dt * k3,
                command, self.time + dt
            )

            x_next = x + (
                dt / 6
            ) * (k1 + 2*k2 + 2*k3 + k4)

        else:

            raise ValueError(
                f"Unknown integration method: {method}"
            )

        # Keep heading between -pi and +pi.

        x_next[6] = wrap_angle(x_next[6])

        self.state = AircraftState.from_vector(x_next)

        self.time += dt

        return self.state
