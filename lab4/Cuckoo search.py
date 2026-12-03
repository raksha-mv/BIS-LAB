
import random
import math
import tkinter as tk

# Step 1: Generate mixed numeric and categorical data
random.seed(42)

DATA_POINTS = 60
NUM_CLUSTERS = 3

data = []

# Three groups with 20 points each
group_centers = [
    (15, 20),
    (50, 75),
    (85, 25)
]

categories = ["A", "B", "C"]

for group in range(3):

    for i in range(20):

        x = random.gauss(group_centers[group][0], 5)
        y = random.gauss(group_centers[group][1], 5)

        category = categories[group]

        data.append((x, y, category))


# Step 2: Define Cuckoo Search parameters
NESTS = 15
ITERATIONS = 100
PA = 0.25
STEP_SIZE = 5.0

# Step 3: Define mixed data distance
def distance(point, center):

    numeric_distance = (
        (point[0] - center[0]) ** 2 +
        (point[1] - center[1]) ** 2
    )

    categorical_distance = (
        0 if point[2] == center[2] else 25
    )

    return numeric_distance + categorical_distance


# Step 4: Calculate fitness
def fitness(nest):

    cost = 0

    for point in data:

        nearest_center = min(
            nest,
            key=lambda center: distance(point, center)
        )

        cost += distance(point, nearest_center)

    return cost


# Step 5: Initialize nests randomly
def create_nest():

    selected = random.sample(data, NUM_CLUSTERS)

    return [
        [p[0], p[1], p[2]]
        for p in selected
    ]


nests = [
    create_nest()
    for i in range(NESTS)
]

best_nest = min(nests, key=fitness)

best_cost = fitness(best_nest)


# Step 6: Cuckoo Search optimization
for iteration in range(ITERATIONS):

    for i in range(NESTS):

        new_nest = [
            center[:]
            for center in nests[i]
        ]

        # Levy-flight-inspired random movement
        for center in new_nest:

            center[0] += random.gauss(0, STEP_SIZE)
            center[1] += random.gauss(0, STEP_SIZE)

            center[0] = max(0, min(100, center[0]))
            center[1] = max(0, min(100, center[1]))

            # Random categorical change
            if random.random() < 0.05:
                center[2] = random.choice(categories)

        # Evaluate new solution
        new_cost = fitness(new_nest)

        # Replace poorer nest
        if new_cost < fitness(nests[i]):

            nests[i] = new_nest

        # Update global best
        if fitness(nests[i]) < best_cost:

            best_nest = [
                center[:] for center in nests[i]
            ]

            best_cost = fitness(best_nest)

    # Abandon some nests and generate new ones
    for i in range(NESTS):

        if random.random() < PA:

            new_nest = create_nest()

            if fitness(new_nest) < fitness(nests[i]):

                nests[i] = new_nest

    # Update global best
    current_best = min(nests, key=fitness)

    if fitness(current_best) < best_cost:

        best_nest = [
            center[:] for center in current_best
        ]

        best_cost = fitness(best_nest)

    print(
        "Iteration:", iteration + 1,
        "Best Fitness:", round(best_cost, 2)
    )


# Step 7: Assign data points to clusters
clusters = [[] for i in range(NUM_CLUSTERS)]

for point in data:

    distances = [
        distance(point, center)
        for center in best_nest
    ]

    cluster_index = distances.index(min(distances))

    clusters[cluster_index].append(point)


# Step 8: Display output
print("\n========== CUCKOO SEARCH ALGORITHM ==========")

print("Data Points:", DATA_POINTS)

print("No. of Clusters:", NUM_CLUSTERS)

print("Best Clustering Cost:", round(best_cost, 2))

for i in range(NUM_CLUSTERS):

    print(
        "Cluster", i + 1, ":",
        len(clusters[i]), "points"
    )

print("\nCluster Centers:")

for i, center in enumerate(best_nest):

    print(
        "Cluster", i + 1,
        ":",
        "(", round(center[0], 2),
        ",", round(center[1], 2),
        "), Category:", center[2]
    )

print("=============================================")


# Step 9: Draw clustering graph
root = tk.Tk()

root.title("Cuckoo Search - Data Clustering")

root.geometry("800x650")

canvas = tk.Canvas(
    root,
    width=750,
    height=570,
    bg="white"
)

canvas.pack(padx=20, pady=20)

# Coordinate conversion
def convert(x, y):

    px = 70 + x * 6
    py = 510 - y * 5

    return px, py


# Draw axes
canvas.create_line(70, 510, 680, 510, width=2)
canvas.create_line(70, 510, 70, 40, width=2)

canvas.create_text(
    380, 545,
    text="X - Coordinate",
    font=("Arial", 11)
)

canvas.create_text(
    20, 270,
    text="Y - Coordinate",
    angle=90,
    font=("Arial", 11)
)

# Axis markings
for i in range(0, 101, 20):

    x = 70 + i * 6
    y = 510 - i * 5

    canvas.create_text(x, 525, text=str(i))
    canvas.create_text(50, y, text=str(i))

    canvas.create_line(x, 505, x, 515)
    canvas.create_line(65, y, 75, y)


# Different colours for clusters
colors = ["red", "blue", "green"]

# Plot cluster points
for i in range(NUM_CLUSTERS):

    for point in clusters[i]:

        px, py = convert(point[0], point[1])

        canvas.create_oval(
            px - 4, py - 4,
            px + 4, py + 4,
            fill=colors[i],
            outline=colors[i]
        )


# Plot cluster centers as black markers
for i, center in enumerate(best_nest):

    px, py = convert(center[0], center[1])

    canvas.create_line(
        px - 9, py - 9,
        px + 9, py + 9,
        fill="black",
        width=3
    )

    canvas.create_line(
        px - 9, py + 9,
        px + 9, py - 9,
        fill="black",
        width=3
    )

    canvas.create_text(
        px + 15, py - 15,
        text="C" + str(i + 1),
        font=("Arial", 10, "bold")
    )


# Graph title
canvas.create_text(
    375, 15,
    text="Cuckoo Search - Three Cluster Visualization",
    font=("Arial", 14, "bold")
)

# Legend
for i in range(NUM_CLUSTERS):

    x = 120 + i * 160

    canvas.create_oval(
        x, 565, x + 10, 575,
        fill=colors[i]
    )

    canvas.create_text(
        x + 45, 570,
        text="Cluster " + str(i + 1)
    )

canvas.create_line(
    580, 570, 595, 570,
    fill="black", width=3
)

canvas.create_text(
    650, 570,
    text="Center"
)

root.mainloop()
