import torch
import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("cooling_dataset.csv")

# Normalize objectives
df["Heat_Transfer_norm"] = -df["Heat_Transfer_W"] / df["Heat_Transfer_W"].max()  # Negate to maximize
df["Pressure_Drop_norm"] = df["Pressure_Drop_Pa"] / df["Pressure_Drop_Pa"].max()
df["Weight_norm"] = df["Weight_kg"] / df["Weight_kg"].max()

# Decision variables: H, T, N (in same order)
X = torch.tensor(df[["Fin_Height_m", "Fin_Thickness_m", "Num_Fins"]].values, dtype=torch.float32)
Y = torch.tensor(df[["Heat_Transfer_norm", "Pressure_Drop_norm", "Weight_norm"]].values, dtype=torch.float32)

# --- NSGA-II Components ---
def fast_non_dominated_sort(objectives):
    S = [[] for _ in range(len(objectives))]
    front = [[]]
    n = [0] * len(objectives)
    rank = [0] * len(objectives)

    for p in range(len(objectives)):
        S[p] = []
        n[p] = 0
        for q in range(len(objectives)):
            if dominates(objectives[p], objectives[q]):
                S[p].append(q)
            elif dominates(objectives[q], objectives[p]):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            front[0].append(p)

    i = 0
    while front[i]:
        Q = []
        for p in front[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    Q.append(q)
        i += 1
        front.append(Q)

    return front[:-1]

def dominates(ind1, ind2):
    return torch.all(ind1 <= ind2) and torch.any(ind1 < ind2)

def crowding_distance(front_objs):
    size = front_objs.shape[0]
    distances = torch.zeros(size)
    num_obj = front_objs.shape[1]

    for i in range(num_obj):
        sorted_idx = torch.argsort(front_objs[:, i])
        distances[sorted_idx[0]] = float('inf')
        distances[sorted_idx[-1]] = float('inf')

        min_val = front_objs[sorted_idx[0], i]
        max_val = front_objs[sorted_idx[-1], i]

        if max_val - min_val == 0:
            continue

        for j in range(1, size - 1):
            distances[sorted_idx[j]] += (front_objs[sorted_idx[j + 1], i] - front_objs[sorted_idx[j - 1], i]) / (max_val - min_val)

    return distances

# --- NSGA-II Loop ---
population_size = 50
generations = 30

# Random initial population indices
population_idx = torch.randperm(len(X))[:population_size]

for gen in range(generations):
    parents_X = X[population_idx]
    parents_Y = Y[population_idx]

    # Crossover (simple uniform)
    children_idx = torch.randint(0, population_size, (population_size,))
    children_X = parents_X.clone()
    for i in range(0, population_size, 2):
        if i + 1 >= population_size:
            break
        mask = torch.rand(3) > 0.5
        children_X[i, mask] = parents_X[i+1, mask]
        children_X[i+1, mask] = parents_X[i, mask]

    # Mutation
    noise = torch.normal(0, 0.01, size=children_X.shape)
    children_X += noise

    # Clamp to bounds (based on min/max in dataset)
    children_X[:, 0] = torch.clamp(children_X[:, 0], X[:, 0].min(), X[:, 0].max())
    children_X[:, 1] = torch.clamp(children_X[:, 1], X[:, 1].min(), X[:, 1].max())
    children_X[:, 2] = torch.clamp(children_X[:, 2], X[:, 2].min(), X[:, 2].max())

    # Evaluate children using nearest neighbor from dataset
    distances = torch.cdist(children_X, X)
    nearest_idx = distances.argmin(dim=1)
    children_Y = Y[nearest_idx]

    # Combine parent + children
    combined_X = torch.cat([parents_X, children_X], dim=0)
    combined_Y = torch.cat([parents_Y, children_Y], dim=0)

    # NSGA-II Selection
    fronts = fast_non_dominated_sort(combined_Y)
    new_population = []

    for front in fronts:
        if len(new_population) + len(front) > population_size:
            dists = crowding_distance(combined_Y[front])
            sorted_front = [x for _, x in sorted(zip(dists.tolist(), front), reverse=True)]
            new_population += sorted_front[:population_size - len(new_population)]
            break
        else:
            new_population += front

    population_idx = torch.tensor(new_population)

# Final non-dominated solutions
final_solutions = X[population_idx]
final_objectives = Y[population_idx]

# Convert back for interpretability
final_results = pd.DataFrame(final_solutions.numpy(), columns=["Fin_Height_m", "Fin_Thickness_m", "Num_Fins"])
final_results["Heat_Transfer_W"] = -final_objectives[:, 0].numpy() * df["Heat_Transfer_W"].max()
final_results["Pressure_Drop_Pa"] = final_objectives[:, 1].numpy() * df["Pressure_Drop_Pa"].max()
final_results["Weight_kg"] = final_objectives[:, 2].numpy() * df["Weight_kg"].max()

print(final_results.head())
final_results.to_csv("final_results.csv", index=False)
print("Saved final_results.csv")
