
import random
import math

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load Breast Cancer dataset
data = load_breast_cancer()

X = data.data
y = data.target
feature_names = data.feature_names

TOTAL_FEATURES = X.shape[1]
TOTAL_SAMPLES = X.shape[0]

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 3: Normalize dataset
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Initialize GWO parameters
NUM_WOLVES = 20
MAX_ITERATIONS = 30

random.seed(42)

DIMENSIONS = TOTAL_FEATURES

# Adaptive weight parameters
W_MAX = 0.9
W_MIN = 0.4

# Velocity parameters
V_MAX = 2.0

# Laplace mutation probability
LAPLACE_RATE = 0.10

# Feature selection penalty
FEATURE_PENALTY = 0.01


# Step 5: Sigmoid function
def sigmoid(x):

    if x >= 0:
        return 1 / (1 + math.exp(-x))

    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


# Step 6: Convert wolf position into binary features
def select_features(position):

    selected = [
        1 if sigmoid(value) >= 0.5 else 0
        for value in position
    ]

    # Ensure at least one feature is selected
    if sum(selected) == 0:
        index = position.index(max(position))
        selected[index] = 1

    return selected


# Step 7: Fitness function using KNN
def fitness(position):

    chromosome = select_features(position)

    selected_indices = [
        i for i in range(DIMENSIONS)
        if chromosome[i] == 1
    ]

    Xtr = X_train[:, selected_indices]
    Xte = X_test[:, selected_indices]

    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(Xtr, y_train)

    predictions = model.predict(Xte)

    accuracy = accuracy_score(y_test, predictions)

    # Minimize classification error and feature count
    cost = (
        (1 - accuracy) +
        FEATURE_PENALTY *
        (len(selected_indices) / TOTAL_FEATURES)
    )

    return cost


# Step 8: Initialize wolf positions and velocities
wolves = [
    [random.uniform(-2, 2) for j in range(DIMENSIONS)]
    for i in range(NUM_WOLVES)
]

velocities = [
    [random.uniform(-0.5, 0.5) for j in range(DIMENSIONS)]
    for i in range(NUM_WOLVES)
]


# Step 9: Identify alpha, beta and delta wolves
def update_leaders(wolves):

    sorted_wolves = sorted(
        wolves,
        key=fitness
    )

    alpha = sorted_wolves[0][:]
    beta = sorted_wolves[1][:]
    delta = sorted_wolves[2][:]

    return alpha, beta, delta


alpha, beta, delta = update_leaders(wolves)

best_position = alpha[:]
best_fitness = fitness(alpha)


# Step 10: Grey Wolf Optimization
for iteration in range(MAX_ITERATIONS):

    # Adaptive parameter a
    a = 2 - (2 * iteration / MAX_ITERATIONS)

    # Adaptive weight
    w = (
        W_MAX -
        (W_MAX - W_MIN) *
        iteration / MAX_ITERATIONS
    )

    for i in range(NUM_WOLVES):

        new_position = []

        for j in range(DIMENSIONS):

            # Generate random coefficients
            r1 = random.random()
            r2 = random.random()

            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            r1 = random.random()
            r2 = random.random()

            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            r1 = random.random()
            r2 = random.random()

            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            # Calculate distances from leaders
            D_alpha = abs(
                C1 * alpha[j] - wolves[i][j]
            )

            D_beta = abs(
                C2 * beta[j] - wolves[i][j]
            )

            D_delta = abs(
                C3 * delta[j] - wolves[i][j]
            )

            # Calculate new positions
            X1 = alpha[j] - A1 * D_alpha
            X2 = beta[j] - A2 * D_beta
            X3 = delta[j] - A3 * D_delta

            gwo_position = (X1 + X2 + X3) / 3

            # Velocity-guided updating
            velocities[i][j] = (
                w * velocities[i][j] +
                0.5 * (
                    gwo_position - wolves[i][j]
                )
            )

            # Velocity boundary
            velocities[i][j] = max(
                -V_MAX,
                min(V_MAX, velocities[i][j])
            )

            position = (
                wolves[i][j] +
                velocities[i][j]
            )

            # Laplace mutation
            if random.random() < LAPLACE_RATE:

                u = random.random() - 0.5

                laplace_value = (
                    -math.copysign(1, u) *
                    math.log(1 - 2 * abs(u))
                )

                position += 0.1 * laplace_value

            # Boundary constraints
            position = max(-6, min(6, position))

            new_position.append(position)

        wolves[i] = new_position

    # Step 11: Update alpha, beta and delta
    alpha, beta, delta = update_leaders(wolves)

    current_fitness = fitness(alpha)

    if current_fitness < best_fitness:

        best_fitness = current_fitness
        best_position = alpha[:]

    print(
        "Iteration:", iteration + 1,
        "Best Fitness:", round(best_fitness, 4)
    )


# Step 12: Final feature selection
best_features = select_features(best_position)

selected_indices = [
    i for i in range(TOTAL_FEATURES)
    if best_features[i] == 1
]

selected_names = [
    feature_names[i]
    for i in selected_indices
]

# Step 13: Evaluate final KNN classifier
final_model = KNeighborsClassifier(n_neighbors=5)

final_model.fit(
    X_train[:, selected_indices],
    y_train
)

final_predictions = final_model.predict(
    X_test[:, selected_indices]
)

final_accuracy = accuracy_score(
    y_test,
    final_predictions
) * 100

# Step 14: Display final output
print("\n========== GREY WOLF OPTIMIZATION ==========")

print("Dataset: Breast Cancer")

print("Classifier: KNN")

print("Total Samples:", TOTAL_SAMPLES)

print("Total Features:", TOTAL_FEATURES)

print("Selected Features:", len(selected_indices))

print("Removed Features:",
      TOTAL_FEATURES - len(selected_indices))

print("Feature Names:", selected_names)

print("Accuracy: {:.2f}%".format(final_accuracy))

print("Best Fitness: {:.4f}".format(best_fitness))

print("Feature Selection: Complete")

print("============================================")
