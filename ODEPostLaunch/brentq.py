
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# 1. Constants and Parameters

# Mars
mu_M = 4.2828e13       # Gravitational parameter (m^3/s^2)
R_M = 3.3895e6         # Mean radius (m)
g_M = 3.73             # Surface gravity (m/s^2)

# Spacecraft
m = 40000              # Total mass (kg)
payload_mass = 35000   # Payload mass (kg)
D = 2.0                # Diameter (m)
A = np.pi * (D / 2)**2 # Frontal area (m^2)
Cd = 0.09              # Drag coefficient

# Martian atmosphere
rho_0 = 0.016           # Surface density (kg/m^3)
H = 11000               # Scale height (m)

# Launch conditions
theta_deg = 10
theta = np.radians(theta_deg)
h_0 = 0

# Launcher
acceleration = 30 * 9.80665  # 30 Earth g (m/s^2)

# Numerical settings
max_time = 10000000
target_altitude = 300000     # 300 km

# 2. Atmospheric Density

def atmospheric_density(h):
    h = max(h, 0)
    return rho_0 * np.exp(-h / H)


# 3. Post Launch Differential Equations

def equations(t, state):

    X, Y, vx, vy = state

    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)
    h = r - R_M

    v = np.sqrt(vx**2 + vy**2)
    rho = atmospheric_density(h)

    drag_factor = (rho * Cd * A) / (2 * m)

    ax_drag = -drag_factor * v * vx
    ay_drag = -drag_factor * v * vy

    ax_gravity = -mu_M * X / r**3
    ay_gravity = -mu_M * (R_M + h_0 + Y) / r**3

    ax = ax_drag + ax_gravity
    ay = ay_drag + ay_gravity

    return [vx, vy, ax, ay]


# 4. Events

def escape_altitude_event(t, state):

    X, Y, vx, vy = state
    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)
    h = r - R_M

    return h - target_altitude


escape_altitude_event.terminal = True
escape_altitude_event.direction = 1


def impact_event(t, state):

    X, Y, vx, vy = state
    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)

    return r - R_M


impact_event.terminal = True
impact_event.direction = -1


# 5. Simulate One Trial Launch Velocity

def simulate_velocity(v_trial, return_solution=False):

    vx0 = v_trial * np.cos(theta)
    vy0 = v_trial * np.sin(theta)

    initial_conditions = [0, 0, vx0, vy0]

    solution = solve_ivp(
        equations,
        [0, max_time],
        initial_conditions,
        method="RK45",
        events=(escape_altitude_event, impact_event),
        rtol=1e-11,
        atol=1e-12,
        max_step=0.5
    )

    # Did the spacecraft reach 300 km while ascending?
    if len(solution.t_events[0]) == 0:

        if return_solution:
            return solution, None

        return -1e6

    # State at 300 km
    X, Y, vx, vy = solution.y[:, -1]

    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)
    speed = np.sqrt(vx**2 + vy**2)

    # Specific mechanical energy
    energy = 0.5 * speed**2 - mu_M / r

    if return_solution:
        return solution, energy

    return energy


# 6. Find Minimum Escape Velocity

print("\nSearching for minimum escape velocity...")

v_min = 5030.0
v_max = 7000.0

energy_min = simulate_velocity(v_min)
energy_max = simulate_velocity(v_max)

print(f"Energy at {v_min:.0f} m/s: {energy_min:.2f} J/kg")
print(f"Energy at {v_max:.0f} m/s: {energy_max:.2f} J/kg")

if energy_min < 0 and energy_max > 0:

    required_velocity = brentq(
        simulate_velocity,
        v_min,
        v_max,
        xtol=1e-7,
        rtol=1e-12
    )

    print("\nMinimum escape velocity found!")

elif energy_min >= 0:

    required_velocity = v_min
    print("\nThe lower trial velocity already meets the escape condition.")
    print("Reduce v_min if you want to search for a lower threshold.")

else:

    raise RuntimeError(
        "Could not bracket the escape velocity. "
        "Increase v_max or check whether the spacecraft reaches 300 km."
    )


# 7. Run Final Simulation at Required Velocity

solution, final_energy = simulate_velocity(
    required_velocity,
    return_solution=True
)

if final_energy is None:
    raise RuntimeError("Final trajectory did not reach the target altitude.")

t = solution.t
X = solution.y[0]
Y = solution.y[1]
vx = solution.y[2]
vy = solution.y[3]

r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)
altitude = r - R_M
speed = np.sqrt(vx**2 + vy**2)

specific_energy = 0.5 * speed**2 - mu_M / r
total_energy = m * specific_energy


# 8. Calculate Launcher Requirements (this is assuming the anayltical solutions calculated in part 2.1)

launcher_length = required_velocity**2 / (2 * acceleration)
acceleration_time = required_velocity / acceleration
launch_force = m * acceleration
mechanical_energy = 0.5 * m * required_velocity**2

average_power = mechanical_energy / acceleration_time
maximum_power = launch_force * required_velocity


# 9. Print Results

print("\n---------------- Final Results ----------------")

print("\nFLIGHT CONDITIONS")
print(f"Launch angle: {theta_deg:.2f} degrees")
print(f"Required launch velocity: {required_velocity:.8f} m/s")
print(f"Required launch velocity: {required_velocity/1000:.3f} km/s")
print(f"Target altitude: {target_altitude/1000:.0f} km")
print(f"Specific energy at target altitude: {final_energy:.2f} J/kg")

print("\nLAUNCHER REQUIREMENTS (30g)")
print(f"Acceleration: {acceleration:.2f} m/s^2")
print(f"Launcher length: {launcher_length:.6f} m")
print(f"Acceleration time: {acceleration_time:.8f} s")
print(f"Mechanical energy: {mechanical_energy:.6f} J")

print("\nENERGY AND POWER")
print(f"Mechanical energy: {mechanical_energy/1e9:.2f} GJ")
print(f"Average mechanical power: {average_power/1e6:.2f} MW")
print(f"Maximum mechanical power: {maximum_power/1e6:.2f} MW")

print("\nTRAJECTORY")
print(f"Maximum simulated altitude: {np.max(altitude)/1000:.2f} km")
print(f"Time to reach target altitude: {t[-1]:.2f} s")

print("\nESCAPE CHECK")
if final_energy >= 0:
    print("Positive or zero specific energy: escape condition satisfied.")
else:
    print("Negative specific energy: spacecraft remains gravitationally bound.")


# 10. Plot Complete Trajectory

plt.figure(figsize=(11, 7))
plt.plot(X / 1000, altitude / 1000, label="Spacecraft trajectory")
plt.axhline(0, color="black", linestyle="--", label="Martian surface")
plt.axhline(target_altitude / 1000, color="red",
            linestyle=":", label="300 km evaluation altitude")

plt.xlabel("Horizontal distance from launch point (km)")
plt.ylabel("Altitude above Mars (km)")
plt.title("Trajectory at Minimum Escape Velocity")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# 11. Plot Initial Flight (First 150 KM)

plt.figure(figsize=(10, 6))
plt.plot(X / 1000, altitude / 1000, label="Spacecraft trajectory")
plt.axhline(150, color="red", linestyle="--", label="150 km")

plt.xlabel("Horizontal distance (km)")
plt.ylabel("Altitude (km)")
plt.title("Initial Flight: First 150 km")
plt.ylim(0, 150)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# 12. Plot Altitude Against Time

plt.figure(figsize=(10, 5))
plt.plot(t, altitude / 1000)

plt.xlabel("Time (s)")
plt.ylabel("Altitude (km)")
plt.title("Altitude Against Time")
plt.grid(True)
plt.tight_layout()
plt.show()


# 13. Plot Speed Against Time

plt.figure(figsize=(10, 5))
plt.plot(t, speed)

plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Speed Against Time")
plt.grid(True)
plt.tight_layout()
plt.show()


# 14. Plot Specific Mechanical Energy

plt.figure(figsize=(10, 5))
plt.plot(t, specific_energy)

plt.axhline(0, color="red", linestyle="--",
            label="Escape energy threshold")

plt.xlabel("Time (s)")
plt.ylabel("Specific mechanical energy (J/kg)")
plt.title("Specific Mechanical Energy During Flight")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
