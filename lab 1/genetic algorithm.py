
import random

# Step 1: Generate dataset
random.seed(42)

TOTAL_FEATURES = 30
TOTAL_SAMPLES = 100

feature_names = [
    "Feature_" + str(i + 1)
    for i in range(TOTAL_FEATURES)
]

X = []
y = []

for i in range(TOTAL_SAMPLES):
    row = [random.uniform(0, 10) for j in range(30)]

    score = row[0] + row[1] + row[2] - row[3]

    X.append(row)
    y.append(1 if score > 12 else 0)

# Step 2: Split dataset
indices = list(range(TOTAL_SAMPLES))
random.shuffle(indices)

train = indices[:80]
test = indices[80:]

# Step 3: Define GA parameters
POPULATION_SIZE = 20
MUTATION_RATE = 0.01
CROSSOVER_RATE = 0.8
GENERATIONS = 30

# Step 4: Generate initial population
def create_chromosome():
    chromosome = [
        random.randint(0, 1) for i in range(30)
    ]

    if sum(chromosome) == 0:
        chromosome[random.randint(0, 29)] = 1

    return chromosome


# Step 5: Fitness function
def fitness(chromosome):

    selected = [
        i for i in range(30) if chromosome[i] == 1
    ]

    if not selected:
        return 0

    correct = 0

    for test_index in test:

        best_distance = float("inf")
        predicted = 0

        for train_index in train:

            distance = sum(
                (X[test_index][j] - X[train_index][j]) ** 2
                for j in selected
            )

            if distance < best_distance:
                best_distance = distance
                predicted = y[train_index]

        if predicted == y[test_index]:
            correct += 1

    return correct / len(test)


# Step 6: Selection
def selection(population, scores):

    candidates = random.sample(
        range(len(population)), 3
    )

    best = max(candidates, key=lambda i: scores[i])

    return population[best][:]


# Step 7: Crossover
def crossover(parent1, parent2):

    if random.random() < CROSSOVER_RATE:

        point = random.randint(1, 29)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

        return child1, child2

    return parent1[:], parent2[:]


# Step 8: Mutation
def mutation(chromosome):

    for i in range(30):

        if random.random() < MUTATION_RATE:
            chromosome[i] = 1 - chromosome[i]

    if sum(chromosome) == 0:
        chromosome[random.randint(0, 29)] = 1

    return chromosome


# Step 9: Initialize population
population = [
    create_chromosome()
    for i in range(POPULATION_SIZE)
]

best_chromosome = None
best_accuracy = -1

# Step 10: Genetic Algorithm
for generation in range(GENERATIONS):

    scores = [fitness(c) for c in population]

    best_index = scores.index(max(scores))

    if scores[best_index] > best_accuracy:

        best_accuracy = scores[best_index]
        best_chromosome = population[best_index][:]

    new_population = [best_chromosome[:]]

    while len(new_population) < POPULATION_SIZE:

        parent1 = selection(population, scores)
        parent2 = selection(population, scores)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    population = new_population

    print("Generation", generation + 1,
          "Best Accuracy:", round(best_accuracy * 100, 2), "%")


# Step 11: Find best features
selected_features = [
    i for i in range(30)
    if best_chromosome[i] == 1
]

selected_names = [
    feature_names[i] for i in selected_features
]


# Step 12: Display final output
print("\n========== GENETIC ALGORITHM ==========")

print("Total Features:", TOTAL_FEATURES)

print("Selected Features:", selected_features)

print("Feature Names:", selected_names)

print("Accuracy: {:.2f}%".format(best_accuracy * 100))

print("=======================================")
