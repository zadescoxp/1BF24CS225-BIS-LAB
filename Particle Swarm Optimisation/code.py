
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Generator configuration (simulated)
a = np.array([0.004, 0.006, 0.009, 0.005, 0.007])
b = np.array([5.3, 5.5, 5.8, 5.2, 5.6])
c = np.array([500, 400, 200, 450, 300])

p_min = np.array([50, 50, 30, 50, 30])
p_max = np.array([300, 250, 150, 300, 200])

demand = 850
num_generators = len(a)

# PSO parameters
num_particles = 40
num_iterations = 200

w = 0.7
c1 = 1.5
c2 = 1.5


# Objective function
def fitness(power):
    return np.sum(a * power**2 + b * power + c)


# Satisfy generation constraints
def repair(power):
    power = np.clip(power, p_min, p_max)

    for _ in range(100):
        difference = demand - np.sum(power)

        if abs(difference) < 1e-8:
            break

        if difference > 0:
            available = p_max - power
        else:
            available = power - p_min

        power += difference * available / available.sum()
        power = np.clip(power, p_min, p_max)

    return power


# Initialize particles
particles = np.random.uniform(
    p_min, p_max,
    (num_particles, num_generators)
)

particles = np.array([repair(p) for p in particles])
velocities = np.zeros_like(particles)

# Personal best positions
pbest = particles.copy()
pbest_scores = np.array([fitness(p) for p in particles])

# Global best position
gbest = pbest[np.argmin(pbest_scores)].copy()
gbest_score = fitness(gbest)

convergence = []

# Particle Swarm Optimization
for iteration in range(num_iterations):

    for i in range(num_particles):

        r1 = np.random.rand(num_generators)
        r2 = np.random.rand(num_generators)

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - particles[i])
            + c2 * r2 * (gbest - particles[i])
        )

        # Update position
        particles[i] += velocities[i]
        particles[i] = repair(particles[i])

        score = fitness(particles[i])

        # Update personal best
        if score < pbest_scores[i]:
            pbest[i] = particles[i].copy()
            pbest_scores[i] = score

        # Update global best
        if score < gbest_score:
            gbest = particles[i].copy()
            gbest_score = score

    convergence.append(gbest_score)


# Display results
print("OPTIMIZED POWER GENERATION\n")

for i, power in enumerate(gbest):
    print(f"Generator {i+1}: {power:.2f} MW")

print(f"\nTotal Generation: {gbest.sum():.2f} MW")
print(f"Total Demand: {demand} MW")
print(f"Minimum Generation Cost: {gbest_score:.2f}")

# Generation distribution
plt.figure(figsize=(8, 5))
plt.bar(
    [f"G{i+1}" for i in range(num_generators)],
    gbest
)
plt.xlabel("Generators")
plt.ylabel("Power Generation (MW)")
plt.title("Optimized Power Distribution")
plt.show()

# Convergence graph
plt.figure(figsize=(8, 5))
plt.plot(convergence)
plt.xlabel("Iteration")
plt.ylabel("Generation Cost")
plt.title("PSO Convergence")
plt.grid(True)
plt.show()
