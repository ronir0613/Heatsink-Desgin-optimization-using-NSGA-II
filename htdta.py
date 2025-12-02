import numpy as np
import pandas as pd

# Constants
h = 50             # W/m2K
rho = 2700         # kg/m3 (Aluminum)
T_base = 80        # Celsius
T_air = 25         # Celsius
delta_T = T_base - T_air
C = 2              # Pressure drop constant
L = 0.1            # fin length (m)

# Variables
heights = np.linspace(0.02, 0.06, 5)        # 2cm to 6cm
thicknesses = np.linspace(0.001, 0.005, 5)  # 1mm to 5mm
fin_counts = np.arange(10, 51, 10)          # 10 to 50 fins

data = []

for H in heights:
    for T in thicknesses:
        for N in fin_counts:
            A_fin = 2 * H * L * N
            Q = h * A_fin * delta_T

            delta_P = C * N * (H / T)
            volume = N * H * T * L
            weight = rho * volume

            data.append([H, T, N, Q, delta_P, weight])

df = pd.DataFrame(data, columns=[
    'Fin_Height_m', 'Fin_Thickness_m', 'Num_Fins',
    'Heat_Transfer_W', 'Pressure_Drop_Pa', 'Weight_kg'
])

# Save to CSV
df.to_csv("cooling_dataset.csv", index=False)
print("Dataset saved to cooling_dataset.csv")
df.head()
