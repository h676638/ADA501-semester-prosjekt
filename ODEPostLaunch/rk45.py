
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# 1. Constants and Paramaters 

# Mars
mu_M = 4.2828e13       # Gravitational parameter (m^3/s^2)
R_M = 3.3895e6         # Mean radius of Mars (m)
g_M = 3.73             # Surface gravity (m/s^2)

# Spacecraft
m = 40000              # Total spacecraft mass (kg)
D = 2.0                # Diameter (m)
A = np.pi * (D / 2)**2 # Frontal area (m^2)
Cd = 0.09              # Drag coefficient

# Martian atmosphere (exponential approximation)
rho_0 = 0.016           # Surface atmospheric density (kg/m^3)
H = 11000               # Atmospheric scale height (m)

# Launch conditions
v_exit = 5030           # Initial launch speed (m/s)
theta_deg = 10          # Launch angle above horizontal (degrees)
h_0 = 0                  # Launch altitude (m)

theta = np.radians(theta_deg)

# Initial velocity components
vx0 = v_exit * np.cos(theta)
vy0 = v_exit * np.sin(theta)

# Initial conditions: [X, Y, vx, vy]
initial_conditions = [0, 0, vx0, vy0]


# 2. Atmospherioc Density
def atmospheric_density(h):

    # Avoid calculating densities below the surface
    h = max(h, 0)

    return rho_0 * np.exp(-h / H)


# 3. POST-LAUNCH Differential Equations

def equations(t, state):

    X, Y, vx, vy = state

    # Distance from the centre of Mars
    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)

    # Altitude above the Martian surface
    h = r - R_M

    # Total velocity
    v = np.sqrt(vx**2 + vy**2)

    # Atmospheric density
    rho = atmospheric_density(h)

    # Drag acceleration
    drag_factor = (rho * Cd * A) / (2 * m)

    ax_drag = -drag_factor * v * vx
    ay_drag = -drag_factor * v * vy

    # Gravitational acceleration (central Mars gravity)
    ax_gravity = -mu_M * X / r**3

    ay_gravity = -mu_M * (R_M + h_0 + Y) / r**3

    # Total acceleration
    ax = ax_drag + ax_gravity
    ay = ay_drag + ay_gravity


    return [
        vx,
        vy,
        ax,
        ay
    ]


# 4. when spacecraft returns to surface

def impact_event(t, state):

    X, Y, vx, vy = state

    r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)

    h = r - R_M

    return h


impact_event.terminal = True
impact_event.direction = -1


# 5. Silve the differential equations using RK45

max_time = 10000000  # Maximum simulation time (seconds)

solution = solve_ivp(
    equations,
    [0, max_time],
    initial_conditions,
    method="RK45",
    events=impact_event,
    rtol=1e-8,
    atol=1e-10,
    max_step=1.0
)


t = solution.t

X = solution.y[0]
Y = solution.y[1]
vx = solution.y[2]
vy = solution.y[3]

# 6. calculate altitude, speed and mechancial energy

r = np.sqrt(X**2 + (R_M + h_0 + Y)**2)

altitude = r - R_M

speed = np.sqrt(vx**2 + vy**2)

# Specific mechanical energy (J/kg)
specific_energy = 0.5 * speed**2 - mu_M / r

# Total mechanical energy (J)
total_energy = m * specific_energy

# 7. results

max_altitude = np.max(altitude)
max_altitude_km = max_altitude / 1000

initial_escape_speed = np.sqrt(2 * mu_M / (R_M + h_0))

print("\n---------------- SIMULATION RESULTS ----------------")

print(f"Initial launch speed: {v_exit:.2f} m/s")
print(f"Launch angle: {theta_deg:.2f} degrees")
print(f"Initial theoretical escape speed: "
      f"{initial_escape_speed:.2f} m/s")

print(f"Maximum altitude: {max_altitude_km:.2f} km")
print(f"Maximum simulation time reached: {t[-1]:.2f} s")

print(f"Final speed: {speed[-1]:.2f} m/s")
print(f"Final specific mechanical energy: "
      f"{specific_energy[-1]:.2f} J/kg")

print(f"Final total mechanical energy: "
      f"{total_energy[-1]:.3e} J")

if len(solution.t_events[0]) > 0:

    print("\nThe spacecraft has returned to the Martian surface.")

elif specific_energy[-1] > 0 and (
    X[-1] * vx[-1] + (R_M + h_0 + Y[-1]) * vy[-1] > 0
):

    print("\nThe spacecraft has positive energy and is moving outward.")
    print("It is on an escape trajectory.")

else:

    print("\nThe simulation ended without confirming escape.")
    print("Check the final energy and consider extending the simulation.")


# 8. Plot the Complete Trajectory

plt.figure(figsize=(10, 6))

plt.plot(X / 1000, altitude / 1000, label="Spacecraft trajectory")

plt.axhline(
    0,
    color="black",
    linestyle="--",
    label="Martian surface"
)

plt.xlabel("Horizontal distance from launch point (km)")
plt.ylabel("Altitude above Mars (km)")
plt.title("Spacecraft Trajectory Around Mars")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# 9. Plot Altitude Against Time

plt.figure(figsize=(10, 5))

plt.plot(t, altitude / 1000)

plt.xlabel("Time (s)")
plt.ylabel("Altitude (km)")
plt.title("Spacecraft Altitude Against Time")
plt.grid(True)
plt.tight_layout()
plt.show()


# 10. Plot Speed Against Time

plt.figure(figsize=(10, 5))

plt.plot(t, speed)

plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Spacecraft Speed Against Time")
plt.grid(True)
plt.tight_layout()
plt.show()


# 11. Plot Specific Mechanical Energy Against Time

plt.figure(figsize=(10, 5))

plt.plot(t, specific_energy)

plt.axhline(
    0,
    color="red",
    linestyle="--",
    label="Escape energy threshold"
)

plt.xlabel("Time (s)")
plt.ylabel("Specific mechanical energy (J/kg)")
plt.title("Specific Mechanical Energy During Flight")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
