import streamlit as st
import torch
import pandas as pd
import numpy as np

# Title
st.set_page_config(page_title="Cooling Fin Optimizer", layout="centered")
st.title("🌬️ Cooling Fin Design Optimizer using NSGA-II")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("cooling_dataset.csv")
    df["Heat_Transfer_norm"] = -df["Heat_Transfer_W"] / df["Heat_Transfer_W"].max()
    df["Pressure_Drop_norm"] = df["Pressure_Drop_Pa"] / df["Pressure_Drop_Pa"].max()
    df["Weight_norm"] = df["Weight_kg"] / df["Weight_kg"].max()

    X = torch.tensor(df[["Fin_Height_m", "Fin_Thickness_m", "Num_Fins"]].values, dtype=torch.float32)
    Y = torch.tensor(df[["Heat_Transfer_norm", "Pressure_Drop_norm", "Weight_norm"]].values, dtype=torch.float32)
    return df, X, Y

df, X, Y = load_data()

# --- NSGA-II Helpers ---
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

# Run NSGA-II only once
@st.cache_data
def run_nsga2(_X, _Y, population_size=50, generations=30):
    population_idx = torch.randperm(len(X))[:population_size]
    for gen in range(generations):
        parents_X = X[population_idx]
        parents_Y = Y[population_idx]
        children_X = parents_X.clone()

        for i in range(0, population_size, 2):
            if i + 1 >= population_size:
                break
            mask = torch.rand(3) > 0.5
            children_X[i, mask] = parents_X[i + 1, mask]
            children_X[i + 1, mask] = parents_X[i, mask]

        noise = torch.normal(0, 0.01, size=children_X.shape)
        children_X += noise
        for i in range(3):
            children_X[:, i] = torch.clamp(children_X[:, i], X[:, i].min(), X[:, i].max())

        distances = torch.cdist(children_X, X)
        nearest_idx = distances.argmin(dim=1)
        children_Y = Y[nearest_idx]

        combined_X = torch.cat([parents_X, children_X], dim=0)
        combined_Y = torch.cat([parents_Y, children_Y], dim=0)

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

    final_solutions = X[population_idx]
    final_objectives = Y[population_idx]
    return final_solutions, final_objectives

solutions, objectives = run_nsga2(X, Y)

# Denormalize & prepare table
results_df = pd.DataFrame(solutions.numpy(), columns=["Fin_Height_m", "Fin_Thickness_m", "Num_Fins"])
results_df["Heat_Transfer_W"] = -objectives[:, 0].numpy() * df["Heat_Transfer_W"].max()
results_df["Pressure_Drop_Pa"] = objectives[:, 1].numpy() * df["Pressure_Drop_Pa"].max()
results_df["Weight_kg"] = objectives[:, 2].numpy() * df["Weight_kg"].max()

# Show top optimized solutions
st.subheader("📈 Optimized Cooling Fin Designs")
st.dataframe(results_df.head(10), use_container_width=True)

# --- Custom Input Form ---
st.subheader("🧪 Test Custom Fin Design")

with st.form("custom_form"):
    fin_height = st.number_input("Fin Height (m)", min_value=0.0, max_value=0.1, value=0.025, step=0.001)
    fin_thickness = st.number_input("Fin Thickness (m)", min_value=0.0001, max_value=0.01, value=0.001, step=0.0001)
    num_fins = st.number_input("Number of Fins", min_value=1, max_value=100, value=30, step=1)
    submitted = st.form_submit_button("Evaluate")

if submitted:
    custom_input = torch.tensor([[fin_height, fin_thickness, num_fins]], dtype=torch.float32)
    for i in range(3):
        custom_input[:, i] = torch.clamp(custom_input[:, i], X[:, i].min(), X[:, i].max())
    distances = torch.cdist(custom_input, X)
    nearest_idx = distances.argmin(dim=1)
    nearest_solution = Y[nearest_idx].squeeze()

    heat_transfer = -nearest_solution[0].item() * df["Heat_Transfer_W"].max()
    pressure_drop = nearest_solution[1].item() * df["Pressure_Drop_Pa"].max()
    weight = nearest_solution[2].item() * df["Weight_kg"].max()

    st.markdown("### 🔍 Custom Design Performance")
    st.metric("Estimated Heat Transfer (W)", f"{heat_transfer:.2f}")
    st.metric("Estimated Pressure Drop (Pa)", f"{pressure_drop:.2f}")
    st.metric("Estimated Weight (kg)", f"{weight:.4f}")
