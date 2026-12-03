
import random
import math

# Step 1: Define start and goal points
START = (1.0, 1.0)
GOAL = (9.0, 9.0)

# Step 2: Define obstacles
# Format: (xmin, xmax, ymin, ymax)
obstacles = [
    (3.0, 4.5, 2.5, 5.0),
    (5.5, 7.0, 5.0, 7.0)
]

# Step 3: Initialize PSO parameters
NUM_PARTICLES = 30
NUM_WAYPOINTS = 5
MAX_ITERATIONS = 100

W = 0.7
C1 = 1.5
C2 = 1.5

random.seed(42)

DIMENSIONS = NUM_WAYPOINTS * 2


# Step 4: Calculate distance
def distance(p1, p2):
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


# Step 5: Define fitness function
def fitness(position):

    path = [START]

    for i in range(0, DIMENSIONS, 2):
        path.append((position[i], position[i + 1]))

    path.append(GOAL)

    cost = 0

    # Calculate total path length
    for i in range(len(path) - 1):

        a = path[i]
        b = path[i + 1]

        cost += distance(a, b)

        # Check for obstacle collision
        for t in range(31):

            ratio = t / 30

            x = a[0] + ratio * (b[0] - a[0])
            y = a[1] + ratio * (b[1] - a[1])

            for obs in obstacles:

                xmin, xmax, ymin, ymax = obs

                if (xmin <= x <= xmax and
                    ymin <= y <= ymax):

                    cost += 100

    return cost


# Step 6: Initialize particle positions and velocities
positions = []
velocities = []

for i in range(NUM_PARTICLES):

    pos = [
        random.uniform(1, 9)
        for j in range(DIMENSIONS)
    ]

    vel = [
        random.uniform(-1, 1)
        for j in range(DIMENSIONS)
    ]

    positions.append(pos)
    velocities.append(vel)


# Step 7: Initialize personal best and global best
pbest = [p[:] for p in positions]

pbest_scores = [
    fitness(p) for p in positions
]

best_index = pbest_scores.index(min(pbest_scores))

gbest = pbest[best_index][:]

gbest_score = pbest_scores[best_index]


# Step 8: PSO optimization
for iteration in range(MAX_ITERATIONS):

    for i in range(NUM_PARTICLES):

        current_score = fitness(positions[i])

        # Update personal best
        if current_score < pbest_scores[i]:

            pbest[i] = positions[i][:]

            pbest_scores[i] = current_score

        # Update global best
        if pbest_scores[i] < gbest_score:

            gbest = pbest[i][:]

            gbest_score = pbest_scores[i]

        # Update velocity and position
        for j in range(DIMENSIONS):

            r1 = random.random()
            r2 = random.random()

            velocities[i][j] = (
                W * velocities[i][j]
                + C1 * r1 * (pbest[i][j] - positions[i][j])
                + C2 * r2 * (gbest[j] - positions[i][j])
            )

            # Update position
            positions[i][j] += velocities[i][j]

            # Keep position within boundaries
            positions[i][j] = max(
                0, min(10, positions[i][j])
            )


# Step 9: Construct optimized path
best_path = [START]

for i in range(0, DIMENSIONS, 2):

    best_path.append(
        (gbest[i], gbest[i + 1])
    )

best_path.append(GOAL)


# Step 10: Display output
print("\n========== PARTICLE SWARM OPTIMIZATION ==========")

print("Best Path Cost:", round(gbest_score, 2))

print("\nPath Waypoints:")

for point in best_path:

    print("[{:.2f}, {:.2f}]".format(
        point[0], point[1]
    ))

print("\nOutput:")

print(
    "The PSO algorithm finds an optimized path "
    "from start point (1,1) to goal point (9,9)."
)

print(
    "The algorithm attempts to avoid obstacles "
    "while minimizing the total path cost."
)

print("=================================================")
