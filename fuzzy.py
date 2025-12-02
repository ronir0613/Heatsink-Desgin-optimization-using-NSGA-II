# fuzzy_postprocess.py
# Requires: pip install scikit-fuzzy pandas numpy
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import os

# 1) Path to your NSGA-II outputs
# Option A: if nsga2.py already saved 'final_results.csv', just load it:
pareto_csv = "final_results.csv"

# Option B fallback: if not present, try to import nsga2.py final_results variable by running it
if not os.path.exists(pareto_csv):
    print("final_results.csv not found — attempting to run nsga2.py to regenerate results.")
    # If your nsga2.py prints or saves final_results, ensure it writes to final_results.csv
    # Simple call (assumes nsga2.py saves final_results.csv at end)
    os.system("python /mnt/data/nsga2.py")

if not os.path.exists(pareto_csv):
    raise FileNotFoundError("Please make sure nsga2.py saves final_results.csv or put result CSV in the folder.")

df = pd.read_csv(pareto_csv)
print(f"Loaded {len(df)} Pareto solutions from {pareto_csv}")

# 2) Setup fuzzy variables with dynamic ranges from df
# Use objective names: Heat_Transfer_W (higher is better), Pressure_Drop_Pa (lower better), Weight_kg (lower better)
ht_min, ht_max = df["Heat_Transfer_W"].min(), df["Heat_Transfer_W"].max()
pd_min, pd_max = df["Pressure_Drop_Pa"].min(), df["Pressure_Drop_Pa"].max()
w_min, w_max   = df["Weight_kg"].min(), df["Weight_kg"].max()

# Extend ranges a bit for robust MF tails
pad = 0.05
ht_low, ht_high = ht_min - pad*(ht_max-ht_min), ht_max + pad*(ht_max-ht_min)
pd_low, pd_high = pd_min - pad*(pd_max-pd_min), pd_max + pad*(pd_max-pd_min)
w_low, w_high   = w_min - pad*(w_max-w_min), w_max + pad*(w_max-w_min)

# Define scikit-fuzzy Antecedents/Consequent
heat = ctrl.Antecedent(np.linspace(ht_low, ht_high, 201), 'heat')
pres = ctrl.Antecedent(np.linspace(pd_low, pd_high, 201), 'pressure')
weight = ctrl.Antecedent(np.linspace(w_low, w_high, 201), 'weight')
quality = ctrl.Consequent(np.linspace(0,100,201), 'quality')

# 3) Membership functions (triangular/trapezoid)
# Heat (higher better): low, medium, high
heat['low']    = fuzz.trimf(heat.universe, [ht_low, ht_low, (ht_min+ht_max)/2])
heat['medium'] = fuzz.trimf(heat.universe, [ht_min, (ht_min+ht_max)/2, ht_max])
heat['high']   = fuzz.trimf(heat.universe, [(ht_min+ht_max)/2, ht_max, ht_high])

# Pressure (lower better): low (good), medium, high (bad)
pres['low']    = fuzz.trimf(pres.universe, [pd_low, pd_low, (pd_min+pd_max)/2])
pres['medium'] = fuzz.trimf(pres.universe, [pd_min, (pd_min+pd_max)/2, pd_max])
pres['high']   = fuzz.trimf(pres.universe, [(pd_min+pd_max)/2, pd_max, pd_high])

# Weight (lower better): low (good), medium, high (bad)
weight['low']    = fuzz.trimf(weight.universe, [w_low, w_low, (w_min+w_max)/2])
weight['medium'] = fuzz.trimf(weight.universe, [w_min, (w_min+w_max)/2, w_max])
weight['high']   = fuzz.trimf(weight.universe, [(w_min+w_max)/2, w_max, w_high])

# Quality (output): poor, average, good
quality['poor']    = fuzz.trimf(quality.universe, [0, 0, 45])
quality['average'] = fuzz.trimf(quality.universe, [30, 50, 70])
quality['good']    = fuzz.trimf(quality.universe, [55, 100, 100])

# 4) Rule base (logical, human-like). Adjust weights if desired.
rules = []
# if heat is high AND pressure is low AND weight is low -> quality is good
rules.append(ctrl.Rule(heat['high'] & pres['low'] & weight['low'], quality['good']))
# if heat is medium and pressure low and weight low -> average
rules.append(ctrl.Rule(heat['medium'] & pres['low'] & weight['low'], quality['average']))
# if heat high but pressure high -> average
rules.append(ctrl.Rule(heat['high'] & pres['high'], quality['average']))
# if pressure high AND weight high -> poor
rules.append(ctrl.Rule(pres['high'] & weight['high'], quality['poor']))
# if heat low -> poor (unless pressure extremely low)
rules.append(ctrl.Rule(heat['low'] & pres['low'], quality['average']))
rules.append(ctrl.Rule(heat['low'] & pres['high'], quality['poor']))
# moderate rules to reflect tradeoffs
rules.append(ctrl.Rule(heat['medium'] & pres['medium'] & weight['medium'], quality['average']))
rules.append(ctrl.Rule(heat['high'] & weight['medium'] & pres['medium'], quality['average']))
rules.append(ctrl.Rule(heat['high'] & pres['low'] & weight['medium'], quality['good']))

# Build controller
quality_ctrl = ctrl.ControlSystem(rules)
quality_sim = ctrl.ControlSystemSimulation(quality_ctrl)

# 5) Evaluate each Pareto row and compute quality score
scores = []
for _, r in df.iterrows():
    quality_sim.input['heat'] = r['Heat_Transfer_W']
    quality_sim.input['pressure'] = r['Pressure_Drop_Pa']
    quality_sim.input['weight'] = r['Weight_kg']
    try:
        quality_sim.compute()
        scores.append(float(quality_sim.output['quality']))
    except Exception as e:
        # Fallback in case of numerical issue
        print("FIS compute error:", e)
        scores.append(0.0)

df['fuzzy_quality_score'] = scores
df = df.sort_values(by='fuzzy_quality_score', ascending=False).reset_index(drop=True)

# 6) Save ranked results
out_csv = "pareto_ranked_by_fuzzy.csv"
df.to_csv(out_csv, index=False)
print(f"Saved ranked Pareto solutions to {out_csv}")
print("Top 5 designs by fuzzy quality score:")
print(df.head(5))
