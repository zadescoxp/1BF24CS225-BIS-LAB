
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Configuration
num_cities = 15
num_ants = 30
num_iterations = 200

alpha = 1
beta = 2
rho = 0.5
Q = 100

# Generate random city coordinates
cities = np.random.rand(num_cities, 2) * 100

# Calculate distance matrix
distances = np.linalg.norm(
    cities[:, None] - cities[None, :], axis=2
)

np.fill_diagonal(distances, np.inf)

# Initialize pheromone matrix
pheromones = np.ones((num_cities, num_cities))

best_route = None
best_distance = np.inf
convergence = []


# Calculate total route distance
def route_distance(route):
    return sum(
        distances[route[i], route[i + 1]]
        for i in range(len(route) - 1)
    )


# Construct a route for each ant
def construct_route():

    start = np.random.randint(num_cities)
    route = [start]

    unvisited = set(range(num_cities))
    unvisited.remove(start)

    while unvisited:

        current = route[-1]
        candidates = sorted(unvisited)

        probabilities = (
            pheromones[current, candidates] ** alpha
            * (1 / distances[current, candidates]) ** beta
        )

        probabilities /= probabilities.sum()

        next_city = np.random.choice(
            candidates, p=probabilities
        )

        route.append(next_city)
        unvisited.remove(next_city)

    # Return to starting city
    route.append(start)

    return route


# Ant Colony Optimization
for iteration in range(num_iterations):

    routes = []
    route_lengths = []

    # Generate solutions
    for ant in range(num_ants):

        route = construct_route()
        length = route_distance(route)

        routes.append(route)
        route_lengths.append(length)

        # Update global best solution
        if length < best_distance:
            best_distance = length
            best_route = route.copy()

    # Pheromone evaporation
    pheromones *= (1 - rho)

    # Deposit pheromones
    for route, length in zip(routes, route_lengths):

        deposit = Q / length

        for i in range(len(route) - 1):

            a = route[i]
            b = route[i + 1]

            pheromones[a, b] += deposit
            pheromones[b, a] += deposit

    # Prevent pheromone values from reaching zero
    pheromones = np.maximum(pheromones, 1e-10)

    convergence.append(best_distance)


# Display results
print("ANT COLONY OPTIMIZATION RESULTS")

print("Best Route:")
print(" -> ".join(str(city + 1) for city in best_route))

print(f"Shortest Distance Found: {best_distance:.2f}")


# Plot optimized route
route_coordinates = cities[best_route]

plt.figure(figsize=(8, 6))

plt.scatter(cities[:, 0], cities[:, 1])

plt.plot(
    route_coordinates[:, 0],
    route_coordinates[:, 1],
    marker="o"
)

for i, city in enumerate(cities):
    plt.annotate(str(i + 1), city)

plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.title("Optimized TSP Route using ACO")
plt.grid(True)
plt.show()


# Convergence graph
plt.figure(figsize=(8, 5))
plt.plot(convergence)
plt.xlabel("Iteration")
plt.ylabel("Best Distance")
plt.title("Ant Colony Optimization Convergence")
plt.grid(True)
plt.show()
