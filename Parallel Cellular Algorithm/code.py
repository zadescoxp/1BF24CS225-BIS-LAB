
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Configuration
road_length = 100
num_vehicles = 30
max_speed = 5
braking_probability = 0.2
iterations = 200

# Initialize vehicle positions and velocities
positions = np.sort(
    np.random.choice(
        road_length, num_vehicles, replace=False
    )
)

velocities = np.zeros(num_vehicles, dtype=int)

traffic_history = []
average_speeds = []
traffic_flows = []


def parallel_update(positions, velocities):

    # Calculate gaps between vehicles
    gaps = (
        np.roll(positions, -1) - positions - 1
    ) % road_length

    # Rule 1: Acceleration
    new_velocities = np.minimum(
        velocities + 1, max_speed
    )

    # Rule 2: Collision avoidance
    new_velocities = np.minimum(
        new_velocities, gaps
    )

    # Rule 3: Random braking
    braking = (
        np.random.random(num_vehicles)
        < braking_probability
    )

    new_velocities = np.maximum(
        new_velocities - braking, 0
    )

    # Rule 4: Parallel movement
    new_positions = (
        positions + new_velocities
    ) % road_length

    # Maintain vehicle ordering
    order = np.argsort(new_positions)

    return (
        new_positions[order],
        new_velocities[order]
    )


# Run traffic simulation
for iteration in range(iterations):

    positions, velocities = parallel_update(
        positions, velocities
    )

    road = np.zeros(road_length)
    road[positions] = 1

    traffic_history.append(road)

    average_speeds.append(
        np.mean(velocities)
    )

    traffic_flows.append(
        np.sum(velocities) / road_length
    )


# Display results
density = num_vehicles / road_length

print("TRAFFIC SIMULATION RESULTS")
print(f"Total Vehicles: {num_vehicles}")
print(f"Road Density: {density:.2%}")
print(f"Average Speed: {np.mean(average_speeds):.2f}")
print(f"Average Flow: {np.mean(traffic_flows):.2f}")
print(f"Stopped Vehicles: {np.sum(velocities == 0)}")

# Traffic space-time diagram
plt.figure(figsize=(12, 6))
plt.imshow(
    traffic_history,
    cmap="binary",
    aspect="auto"
)
plt.xlabel("Road Position")
plt.ylabel("Time Step")
plt.title("Parallel Cellular Automata Traffic Simulation")
plt.show()

# Average vehicle speed
plt.figure(figsize=(10, 5))
plt.plot(average_speeds)
plt.xlabel("Time Step")
plt.ylabel("Average Speed")
plt.title("Traffic Speed Analysis")
plt.grid(True)
plt.show()

# Traffic flow
plt.figure(figsize=(10, 5))
plt.plot(traffic_flows)
plt.xlabel("Time Step")
plt.ylabel("Traffic Flow")
plt.title("Traffic Flow Analysis")
plt.grid(True)
plt.show()
