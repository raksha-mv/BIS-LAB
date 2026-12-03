
import random
import math

# Step 1: Define depot and customer locations
# Node 0 represents the central depot

nodes = {
    0: (50, 50),
    1: (30, 40),
    2: (60, 20),
    3: (80, 60),
    4: (20, 70),
    5: (40, 90)
}

# Step 2: Define customer demands
demands = {
    0: 0,
    1: 15,
    2: 10,
    3: 10,
    4: 25,
    5: 12
}

# Step 3: Define vehicle and ACO parameters
VEHICLE_CAPACITY = 35

NUM_ANTS = 20
NUM_ITERATIONS = 100

ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 100

# Cost parameters (assumed for demonstration)
FUEL_COST = 0.8
REFRIGERATION_COST = 0.15
CARBON_COST = 0.10
FIXED_COST = 25

random.seed(42)


# Step 4: Calculate distance between nodes
def distance(i, j):

    x1, y1 = nodes[i]
    x2, y2 = nodes[j]

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# Step 5: Calculate combined edge cost
def compute_edge_cost(i, j):

    d = distance(i, j)

    fuel = d * FUEL_COST
    refrigeration = d * REFRIGERATION_COST
    carbon = d * CARBON_COST

    return fuel + refrigeration + carbon


# Step 6: Initialize pheromone values
pheromone = {}

for i in nodes:
    for j in nodes:

        if i != j:
            pheromone[(i, j)] = 1.0


# Step 7: Construct route using ACO
def construct_route():

    unvisited = set(demands.keys()) - {0}

    route = [0]
    current = 0
    load = 0
    total_cost = 0

    while unvisited:

        # Select customers within vehicle capacity
        allowed = [
            j for j in unvisited
            if load + demands[j] <= VEHICLE_CAPACITY
        ]

        # Return to depot when capacity is insufficient
        if not allowed:

            total_cost += compute_edge_cost(current, 0)
            route.append(0)

            current = 0
            load = 0
            continue

        # Calculate selection probabilities
        probabilities = []

        for j in allowed:

            tau = pheromone[(current, j)]

            cost = compute_edge_cost(current, j)

            eta = 1.0 / (cost + 0.00001)

            probability = (
                (tau ** ALPHA) *
                (eta ** BETA)
            )

            probabilities.append(probability)

        # Normalize probabilities
        total = sum(probabilities)

        probabilities = [
            p / total for p in probabilities
        ]

        # Select next customer
        next_customer = random.choices(
            allowed,
            weights=probabilities,
            k=1
        )[0]

        # Update route and vehicle load
        total_cost += compute_edge_cost(
            current, next_customer
        )

        route.append(next_customer)

        load += demands[next_customer]

        unvisited.remove(next_customer)

        current = next_customer

    # Return to depot
    total_cost += compute_edge_cost(current, 0)
    route.append(0)

    # Add fixed cost for each vehicle trip
    trips = route.count(0) - 1

    total_cost += trips * FIXED_COST

    return route, total_cost


# Step 8: Initialize best solution
best_route = None
best_cost = float("inf")


# Step 9: Ant Colony Optimization
for iteration in range(NUM_ITERATIONS):

    ant_solutions = []

    for ant in range(NUM_ANTS):

        route, cost = construct_route()

        ant_solutions.append((route, cost))

        # Update best solution
        if cost < best_cost:

            best_cost = cost
            best_route = route[:]

    # Step 10: Evaporate pheromones
    for edge in pheromone:

        pheromone[edge] *= (1 - EVAPORATION)

    # Step 11: Deposit pheromones
    for route, cost in ant_solutions:

        deposit = Q / cost

        for i in range(len(route) - 1):

            edge = (route[i], route[i + 1])

            pheromone[edge] += deposit


# Step 12: Calculate cost breakdown
transport_cost = 0
refrigeration_total = 0
carbon_total = 0

for i in range(len(best_route) - 1):

    a = best_route[i]
    b = best_route[i + 1]

    d = distance(a, b)

    transport_cost += d * FUEL_COST
    refrigeration_total += d * REFRIGERATION_COST
    carbon_total += d * CARBON_COST

number_of_trips = best_route.count(0) - 1

fixed_total = number_of_trips * FIXED_COST

combined_cost = (
    transport_cost +
    refrigeration_total +
    carbon_total +
    fixed_total
)


# Step 13: Display final output
print("\n========== ANT COLONY OPTIMIZATION ==========")

print("Optimized route sequence:", best_route)

print(
    "Total Combined Cost "
    "(Transport + Refrigeration + Fixed): $",
    round(combined_cost, 2),
    sep=""
)

print("\nCost Breakdown:")

print("Transportation Cost: $", round(transport_cost, 2), sep="")
print("Refrigeration Cost: $", round(refrigeration_total, 2), sep="")
print("Carbon Emission Cost: $", round(carbon_total, 2), sep="")
print("Fixed Vehicle Cost: $", round(fixed_total, 2), sep="")

print("\nNumber of Vehicle Trips:", number_of_trips)

print("=============================================")

# Step 14: Display Graph using Tkinter

import tkinter as tk

root = tk.Tk()
root.title("Ant Colony Optimization - Cold Chain Logistics")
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
    px = 80 + x * 6
    py = 500 - y * 5
    return px, py

# Draw X and Y axes
canvas.create_line(80, 500, 680, 500, width=2)
canvas.create_line(80, 500, 80, 40, width=2)

canvas.create_text(380, 540, text="X - Coordinate (km)",
                   font=("Arial", 11))

canvas.create_text(25, 270, text="Y - Coordinate (km)",
                   angle=90, font=("Arial", 11))

# Draw axis markings
for i in range(0, 101, 20):
    x = 80 + i * 6
    y = 500 - i * 5

    canvas.create_line(x, 495, x, 505)
    canvas.create_text(x, 515, text=str(i))

    canvas.create_line(75, y, 85, y)
    canvas.create_text(60, y, text=str(i))

# Draw all customer locations and depot
for node, (x, y) in nodes.items():

    px, py = convert(x, y)

    if node == 0:
        color = "red"
        label = "Depot"
        radius = 9
    else:
        color = "blue"
        label = "Cust " + str(node)
        radius = 7

    canvas.create_oval(
        px-radius, py-radius,
        px+radius, py+radius,
        fill=color
    )

    canvas.create_text(
        px, py-20,
        text=label,
        font=("Arial", 10, "bold")
    )

    if node != 0:
        canvas.create_text(
            px, py+18,
            text="Demand: " + str(demands[node]),
            font=("Arial", 8)
        )

# Draw optimized route
for i in range(len(best_route)-1):

    a = nodes[best_route[i]]
    b = nodes[best_route[i+1]]

    x1, y1 = convert(a[0], a[1])
    x2, y2 = convert(b[0], b[1])

    canvas.create_line(
        x1, y1, x2, y2,
        fill="green",
        width=3,
        arrow=tk.LAST
    )

# Graph title
canvas.create_text(
    380, 15,
    text="ACO Optimized Cold Chain Delivery Route",
    font=("Arial", 14, "bold")
)

# Legend
canvas.create_oval(100, 560, 112, 572, fill="red")
canvas.create_text(155, 566, text="Depot")

canvas.create_oval(240, 560, 252, 572, fill="blue")
canvas.create_text(300, 566, text="Customer")

canvas.create_line(390, 566, 430, 566,
                   fill="green", width=3,
                   arrow=tk.LAST)
canvas.create_text(500, 566, text="Optimized Route")

root.mainloop()
