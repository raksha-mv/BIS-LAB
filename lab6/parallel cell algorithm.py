
import random
import time
import tkinter as tk

# ==========================================
# PARALLEL CELLULAR ALGORITHM (PCA)
# ==========================================

# STEP 1: Initialize parameters

random.seed(42)

N = 100
P = 4
MAX_ITER = 100

# Number of cells assigned to each processor
M = N // P

# Objective function
def objective_func(x):
    return x * x


# STEP 2: Initialize cells

cells = [
    random.uniform(-10, 10)
    for i in range(N)
]

# Initialize global best
best_cell = min(cells, key=objective_func)
best_fitness = objective_func(best_cell)


# STEP 3: Parallel cellular processing

start_time = time.perf_counter()

for iteration in range(MAX_ITER):

    # Divide cells among processors
    for processor in range(P):

        start = processor * M
        end = start + M

        # Process assigned cells
        for j in range(start, end):

            current = cells[j]

            # Find neighboring cells
            left = cells[(j - 1) % N]
            right = cells[(j + 1) % N]

            # Select the best neighbor
            neighbor = min(
                [left, current, right],
                key=objective_func
            )

            # Calculate cell update
            delta = 0.5 * (neighbor - current)

            new_cell = current + delta

            # Evaluate new fitness
            if objective_func(new_cell) < objective_func(current):
                cells[j] = new_cell

    # Synchronize all processors
    current_best = min(cells, key=objective_func)
    current_fitness = objective_func(current_best)

    # Update global best
    if current_fitness < best_fitness:
        best_cell = current_best
        best_fitness = current_fitness

cpu_algorithm_time = time.perf_counter() - start_time


# STEP 4: Display optimization output

print("\n======= PARALLEL CELLULAR ALGORITHM =======")

print("Number of Cells:", N)
print("Number of Processors:", P)
print("Cells Assigned per Processor:", M)
print("Maximum Iterations:", MAX_ITER)

print("Best Cell:", round(best_cell, 6))
print("Best Fitness:", round(best_fitness, 8))

print("===========================================")


# ==========================================
# STEP 5: CPU VS GPU PERFORMANCE COMPARISON
# ==========================================

# Reference timings from observation book
radii = [1, 2, 3, 4, 5]

cpu_times = [
    0.0180,
    0.0520,
    0.0932,
    0.1610,
    0.2028
]

gpu_times = [
    0.0120,
    0.0123,
    0.0150,
    0.1047,
    0.1443
]

print("\n======= CPU VS GPU PERFORMANCE =======")

for i in range(len(radii)):

    print(
        "Radius", radii[i],
        ": CPU =", cpu_times[i],
        "s, GPU =", gpu_times[i], "s"
    )

print("=======================================")


# ==========================================
# STEP 6: DRAW GRAPH AS IN OBSERVATION BOOK
# ==========================================

root = tk.Tk()

root.title("CPU vs GPU Cellular Automata Performance")

root.geometry("850x650")

canvas = tk.Canvas(
    root,
    width=820,
    height=620,
    bg="white"
)

canvas.pack(padx=10, pady=10)


# Graph dimensions
left = 110
right = 750
top = 65
bottom = 490

# Coordinate conversion
def get_x(radius):

    return left + (radius - 1) * 160


def get_y(value):

    return bottom - (value / 0.225) * (bottom - top)


# Graph title
canvas.create_text(
    430, 25,
    text="CPU vs GPU Cellular Automata Performance",
    font=("Arial", 15, "bold")
)


# Draw X and Y axes
canvas.create_line(
    left, top,
    left, bottom,
    width=2
)

canvas.create_line(
    left, bottom,
    right, bottom,
    width=2
)


# Draw Y-axis markings
for i in range(10):

    value = i * 0.025

    y = get_y(value)

    canvas.create_line(
        left, y,
        right, y,
        fill="lightgray"
    )

    canvas.create_text(
        left - 40, y,
        text="{:.3f}".format(value),
        font=("Arial", 9)
    )


# Draw X-axis markings
for radius in radii:

    x = get_x(radius)

    canvas.create_line(
        x, bottom,
        x, bottom + 5
    )

    canvas.create_text(
        x, bottom + 18,
        text=str(radius),
        font=("Arial", 10)
    )


# Axis labels
canvas.create_text(
    430, 540,
    text="Neighborhood Radius",
    font=("Arial", 12, "bold")
)

canvas.create_text(
    25, 275,
    text="Execution Time (seconds)",
    angle=90,
    font=("Arial", 11, "bold")
)


# Draw CPU line
for i in range(len(radii) - 1):

    canvas.create_line(
        get_x(radii[i]),
        get_y(cpu_times[i]),
        get_x(radii[i + 1]),
        get_y(cpu_times[i + 1]),
        fill="blue",
        width=2
    )


# CPU circular markers
for i in range(len(radii)):

    x = get_x(radii[i])
    y = get_y(cpu_times[i])

    canvas.create_oval(
        x - 5, y - 5,
        x + 5, y + 5,
        fill="blue",
        outline="blue"
    )


# Draw GPU line
for i in range(len(radii) - 1):

    canvas.create_line(
        get_x(radii[i]),
        get_y(gpu_times[i]),
        get_x(radii[i + 1]),
        get_y(gpu_times[i + 1]),
        fill="red",
        width=2
    )


# GPU square markers
for i in range(len(radii)):

    x = get_x(radii[i])
    y = get_y(gpu_times[i])

    canvas.create_rectangle(
        x - 5, y - 5,
        x + 5, y + 5,
        fill="red",
        outline="red"
    )


# Draw legend - CPU
canvas.create_line(
    300, 585,
    330, 585,
    fill="blue",
    width=2
)

canvas.create_oval(
    310, 580,
    320, 590,
    fill="blue"
)

canvas.create_text(
    350, 585,
    text="CPU",
    font=("Arial", 10)
)


# Draw legend - GPU
canvas.create_line(
    430, 585,
    460, 585,
    fill="red",
    width=2
)

canvas.create_rectangle(
    440, 580,
    450, 590,
    fill="red"
)

canvas.create_text(
    480, 585,
    text="GPU",
    font=("Arial", 10)
)


# Display graph
root.mainloop()
