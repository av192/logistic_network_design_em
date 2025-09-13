import numpy as np
import pandas as pd
from generate_data import generate_random_data
from DemandPredictorANN import DemandPredictorMLP
from cluster_secondary_facility import reduce_secondary_warehouses, total_demand_secondary_warehouse
from EM import optimize_primary_locations
from generate_iteration_data import update_customer_adjustments
import argparse
import os
import pickle

np.random.seed(42)

parser = argparse.ArgumentParser(description="E-logistics EM-based simulation")

parser.add_argument("--n_cities", type=int, default=5, help="Number of cities")
parser.add_argument("--n_customers", type=int, default=100, help="Number of customers")
parser.add_argument("--n_secondary_cand", type=int, default=30, help="Number of secondary warehouse candidates")
parser.add_argument("--n_primary_cand", type=int, default=10, help="Number of primary warehouse candidates")
parser.add_argument("--n_suppliers", type=int, default=3, help="Number of suppliers")
parser.add_argument("--num_primary", type=int, default=3, help="Number of primary warehouses to choose")
parser.add_argument("--ns", type=int, default=9, help="Target number of secondary warehouses")

parser.add_argument("--sigma", type=float, default=100.0, help="Clustering parameter sigma")
parser.add_argument("--cs", type=float, default=0.024, help="Supplier to primary cost factor")
parser.add_argument("--cp", type=float, default=0.06, help="Primary to secondary cost factor")

parser.add_argument("--max_iterations", type=int, default=25, help="Maximum EM iterations")
parser.add_argument("--tol", type=float, default=1e-4, help="Convergence tolerance")

parser.add_argument("--hidden_layers", type=int, nargs="+", default=[16,16], help="Hidden layers for ANN predictor")

args = parser.parse_args()


rs = args.ns  # Target number of secondary warehouses


result = generate_random_data(args.n_cities, args.n_customers, args.n_secondary_cand, args.n_primary_cand, args.n_suppliers, args.num_primary, args.ns)

# Access the DataFrames
city_df = result["City Data"]
customer_df = result["Customer Data"]
secondary_loc_df = result["Secondary Warehouse Data"]
primary_loc_df = result["Primary Warehouse Data"]
supplier_df = result["Supplier Data"]
warehouse_data_df = result["Warehouse Data"]  #Randomly chosen primary-secondary warehouses


os.makedirs("./data", exist_ok=True)

# Save DataFrames to CSV
city_df.to_csv("./data/city_data.csv", index=False)
customer_df.to_csv("./data/customer_data.csv", index=False)
secondary_loc_df.to_csv("./data/secondary_warehouse_data.csv", index=False)
primary_loc_df.to_csv("./data/primary_warehouse_data.csv", index=False)
supplier_df.to_csv("./data/supplier_data.csv", index=False)
warehouse_data_df.to_csv("./data/warehouse_data.csv", index=False)

print("All data saved in ./data directory.")

predictor = DemandPredictorMLP(args.hidden_layers)
predictor.fit(customer_df)

os.makedirs("./model", exist_ok=True)
with open("./model/predictor.pkl", "wb") as f:
    pickle.dump(predictor, f)

print("Model saved at ./model/predictor.pkl")

prev_demand = None

converged_primary_df = None

for iteration in range(args.max_iterations):
    print(f"\n--- Iteration {iteration+1} ---")
    
    # Step 1: Predict demand
    customer_df['Demand'] = predictor.predict(customer_df)
    
    # Step 2: Reduce secondaries
    print("Clustering to get secondary facility co-ords")
    secondary_warehouses = reduce_secondary_warehouses(customer_df, rs, args.sigma)
    
    # Step 3: Update secondary demand totals
    secondary_warehouses = total_demand_secondary_warehouse(customer_df, secondary_warehouses)
    
    # Step 4: Continuous EM for primaries
    print("EM Step")
    if converged_primary_df is None:
        out = optimize_primary_locations(primary_loc_df.sample(args.num_primary),supplier_df,secondary_warehouses)
    else:
        out = optimize_primary_locations(converged_primary_df, supplier_df,secondary_warehouses)
    
    converged_primary_df = out[2]
    # Step 5: Update customer adjustments
    customer_df = update_customer_adjustments(customer_df, out, secondary_warehouses)
    
    # Step 6: Convergence check (compare demand distribution)
    if prev_demand is not None:
        diff = np.linalg.norm(customer_df['Demand'].values - prev_demand)
        current_demand = customer_df['Demand'].values
        min_demand = current_demand.min()
        max_demand = current_demand.max()
        mean_demand = current_demand.mean()
        std_demand = current_demand.std()

        print(f"Demand change L2 norm = {diff:.6f}")
        print(f"Demand stats: min={min_demand:.2f}, max={max_demand:.2f}, mean={mean_demand:.2f}, std={std_demand:.2f}")

        if diff < args.tol:
            print("Converged: demand distribution stable.")
            break
    
    prev_demand = customer_df['Demand'].values.copy()


    os.makedirs("./data/output", exist_ok=True)
    converged_primary_df.to_csv(fr'./data/output/converged_primary_coords_{iteration}.csv',index=False)
    secondary_warehouses.to_csv(rf'./data/output/converged_secondary_coords_{iteration}.csv',index=False)
    print("Outputs saved in ./data/output directory.")
