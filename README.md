# E-Logistics EM-based Simulation

This project implements an Expectation-Maximization (EM) based approach for optimizing a logistics distribution network.  
It uses a neural demand predictor (ANN) along with iterative updates for primary and secondary warehouses until the demand distribution stabilizes.

---

## Installation

1. Clone or download this repository.
2. Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
cd working_directory
pip install -r requirements.txt
python main.py --n_cities 10 --n_customers 200 --num_primary 4 --max_iterations 50 --hidden_layers 32 16
```

## File Descriptions

- **`main.py`** → Entry point of the project. Runs the full EM-based logistics simulation loop with. Saves model, generated data and outputs in cwd.
- **`generate_data.py`** → Generates synthetic city, customer, supplier datasets.  
- **`DemandPredictorANN.py`** → Implements a neural network (MLP) to predict customer demand.  
- **`cluster_secondary_facility.py`** → Clusters customer demand into secondary warehouse locations and computes total demand per secondary.  
- **`EM.py`** → Performs the EM optimization step to update primary warehouse locations.  
- **`generate_iteration_data.py`** → Updates customer assignments/adjustments after each EM step.  


## `main.py` Arguments

| Argument            | Type    | Default | Description |
|---------------------|---------|---------|-------------|
| `--n_cities`        | int     | 5       | Number of cities |
| `--n_customers`     | int     | 100     | Number of customers |
| `--n_secondary_cand`| int     | 30      | Number of secondary warehouse candidates |
| `--n_primary_cand`  | int     | 10      | Number of primary warehouse candidates |
| `--n_suppliers`     | int     | 3       | Number of suppliers |
| `--num_primary`     | int     | 3       | Number of primary warehouses to choose |
| `--ns`              | int     | 9       | Target number of secondary warehouses |
| `--sigma`           | float   | 100.0   | Clustering parameter sigma |
| `--cs`              | float   | 0.024   | Supplier → Primary cost factor |
| `--cp`              | float   | 0.06    | Primary → Secondary cost factor |
| `--max_iterations`  | int     | 25      | Maximum EM iterations |
| `--tol`             | float   | 1e-4    | Convergence tolerance |
| `--hidden_layers`   | list[int] | [16,16] | Hidden layers for ANN predictor |

## Example Log:

```bash
--- Iteration 1 ---
Clustering to get secondary facility co-ords
EM Step
Demand change L2 norm = 12.345678
Demand stats: min=0.50, max=12.30, mean=5.67, std=2.10
```
