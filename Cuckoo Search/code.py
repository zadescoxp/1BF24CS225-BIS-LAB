
import numpy as np
import matplotlib.pyplot as plt
from math import gamma, sin, pi

np.random.seed(42)

# Configuration
num_servers = 5
num_tasks = 50
num_nests = 30
num_iterations = 200
pa = 0.25

# Simulated task workloads and server capacities
tasks = np.random.randint(10, 100, num_tasks)
capacities = np.array([100, 150, 120, 200, 180])


# Calculate execution time of each server
def server_loads(solution):
    loads = np.zeros(num_servers)

    for i, server in enumerate(solution):
        loads[server] += tasks[i]

    return loads / capacities


# Objective function: Minimize makespan
def fitness(solution):
    return np.max(server_loads(solution))


# Levy flight using Mantegna's algorithm
def levy_flight(size, beta=1.5):
    sigma = (
        gamma(1 + beta) * sin(pi * beta / 2)
        / (
            gamma((1 + beta) / 2)
            * beta * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma, size)
    v = np.random.normal(0, 1, size)

    return u / (np.abs(v) + 1e-10) ** (1 / beta)


# Cuckoo Search Optimization
def cuckoo_search():

    # Initialize random task assignments
    nests = np.random.randint(
        0, num_servers,
        (num_nests, num_tasks)
    )

    scores = np.array([fitness(n) for n in nests])

    best_nest = nests[np.argmin(scores)].copy()
    best_score = fitness(best_nest)

    convergence = []

    for iteration in range(num_iterations):

        for i in range(num_nests):

            # Generate new solution using Levy flight
            steps = levy_flight(num_tasks)

            new_nest = nests[i] + 0.5 * steps

            # Convert to valid discrete server assignments
            new_nest = (
                np.round(new_nest).astype(int)
                % num_servers
            )

            new_score = fitness(new_nest)

            # Select a random nest
            j = np.random.randint(num_nests)

            if new_score < scores[j]:
                nests[j] = new_nest
                scores[j] = new_score

        # Abandon worst nests
        num_abandoned = int(pa * num_nests)
        worst = np.argsort(scores)[-num_abandoned:]

        for i in worst:
            nests[i] = np.random.randint(
                0, num_servers, num_tasks
            )

            scores[i] = fitness(nests[i])

        # Update global best solution
        best_index = np.argmin(scores)

        if scores[best_index] < best_score:
            best_nest = nests[best_index].copy()
            best_score = scores[best_index]

        # Preserve the best solution
        worst_index = np.argmax(scores)
        nests[worst_index] = best_nest.copy()
        scores[worst_index] = best_score

        convergence.append(best_score)

    return best_nest, best_score, convergence


# Baseline: Round-robin allocation
initial = np.arange(num_tasks) % num_servers
initial_loads = server_loads(initial)

# Run optimization
solution, best_score, convergence = cuckoo_search()

optimized_loads = server_loads(solution)

# Display results
print("OPTIMIZED TASK ALLOCATION\n")

for server in range(num_servers):
    assigned = np.where(solution == server)[0]

    print(f"Server {server + 1}")
    print(f"Tasks: {assigned + 1}")
    print(f"Execution Time: {optimized_loads[server]:.2f}")
    print()

before = fitness(initial)
after = best_score

improvement = (before - after) / before * 100

print(f"Before Optimization: {before:.4f}")
print(f"After Optimization: {after:.4f}")
print(f"Improvement: {improvement:.2f}%")

# Compare server loads
x = np.arange(num_servers)

plt.figure(figsize=(9, 5))
plt.bar(x - 0.2, initial_loads, 0.4, label="Before")
plt.bar(x + 0.2, optimized_loads, 0.4, label="After")
plt.xticks(x, [f"Server {i+1}" for i in x])
plt.ylabel("Execution Time")
plt.title("Server Load Balancing using Cuckoo Search")
plt.legend()
plt.show()

# Convergence graph
plt.figure(figsize=(9, 5))
plt.plot(convergence)
plt.xlabel("Iteration")
plt.ylabel("Makespan")
plt.title("Cuckoo Search Convergence")
plt.grid(True)
plt.show()
