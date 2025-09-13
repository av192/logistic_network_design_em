import numpy as np
import pandas as pd
import random
from geopy.distance import geodesic

np.random.seed(42)


def generate_random_coordinates(center_lat, center_lon, range_lat=0.1, range_lon=0.1):
    lat = center_lat + random.uniform(-range_lat, range_lat)
    lon = center_lon + random.uniform(-range_lon, range_lon)
    return lat, lon


def calculate_distance(lat1, lon1, lat2, lon2):
    return geodesic((lat1, lon1), (lat2, lon2)).km  


def generate_random_data(n_cities, n_customers, n_secondary_cand, n_primary_cand, n_suppliers, num_primary, ns):
    #City Coordinates
    cities = []
    for i in range(n_cities):
        lat = random.uniform(-90, 90)  # Random latitude between -90 and 90
        lon = random.uniform(-180, 180)  # Random longitude between -180 and 180
        city_name = f"City_{i+1}"
        employment_rate = random.uniform(0.5, 1.0)  # Random employment rate between 50% to 100%
        avg_wage = random.uniform(30000, 80000)  # Random average wage between 30k to 80k USD
        population = random.randint(100000, 10000000)  # Random population between 100k and 10M
        cities.append([city_name, lat, lon, employment_rate, avg_wage, population])

    city_df = pd.DataFrame(cities, columns=["City", "Latitude", "Longitude", "Employment_Rate", "Avg_Wage", "Population"])

    #Customer Data from cities 
    customers = []
    for i in range(n_customers):
        city_idx = random.randint(0, n_cities - 1)  # Randomly assign a city to customer
        city_name = city_df.iloc[city_idx]["City"]
        city_lat = city_df.iloc[city_idx]["Latitude"]
        city_lon = city_df.iloc[city_idx]["Longitude"]
        
        customer_lat, customer_lon = generate_random_coordinates(city_lat, city_lon, 0.02, 0.02)
        
        demand = random.randint(1, 100)  #  1 and 100 units
        
        customers.append([f"Customer_{i+1}", city_name, customer_lat, customer_lon, demand])

    customer_df = pd.DataFrame(customers, columns=["Customer", "City", "Latitude", "Longitude", "Demand"])

    secondary_warehouses = []
    for i in range(n_secondary_cand):
        city_idx = random.randint(0, n_cities - 1)
        city_lat = city_df.iloc[city_idx]["Latitude"]
        city_lon = city_df.iloc[city_idx]["Longitude"]
        lat, lon = generate_random_coordinates(city_lat, city_lon, 0.05, 0.05)
        secondary_warehouses.append([f"Secondary_Warehouse_{i+1}", lat, lon])

    secondary_loc_df = pd.DataFrame(secondary_warehouses, columns=["Warehouse", "Latitude", "Longitude"])

    primary_warehouses = []
    for i in range(n_primary_cand):
        city_idx = random.randint(0, n_cities - 1)
        city_lat = city_df.iloc[city_idx]["Latitude"]
        city_lon = city_df.iloc[city_idx]["Longitude"]
        lat, lon = generate_random_coordinates(city_lat, city_lon, 0.1, 0.1)  # Larger range
        primary_warehouses.append([f"Primary_Warehouse_{i+1}", lat, lon])

    primary_loc_df = pd.DataFrame(primary_warehouses, columns=["Warehouse", "Latitude", "Longitude"])

    suppliers = []
    for i in range(n_suppliers):
        lat = random.uniform(-90, 90)  # Random latitudes far from cities
        lon = random.uniform(-180, 180)  # Random longitudes far from cities
        suppliers.append([f"Supplier_{i+1}", lat, lon])

    supplier_df = pd.DataFrame(suppliers, columns=["Supplier", "Latitude", "Longitude"])

    primary_loc_df_sampled = primary_loc_df.sample(num_primary)  # Randomly select num_primary primary warehouses
    secondary_loc_df_sampled = secondary_loc_df.sample(ns)  # Randomly select ns secondary warehouses

    # For each customer, find the closest primary and secondary warehouses
    customer_warehouse_data = []
    for _, customer in customer_df.iterrows():
        customer_lat, customer_lon = customer["Latitude"], customer["Longitude"]
        
        # Find closest primary warehouse from the sampled ones
        closest_primary = min(primary_loc_df_sampled.iterrows(), key=lambda row: calculate_distance(customer_lat, customer_lon, row[1]["Latitude"], row[1]["Longitude"]))
        primary_warehouse = closest_primary[1]["Warehouse"]
        primary_distance = calculate_distance(customer_lat, customer_lon, closest_primary[1]["Latitude"], closest_primary[1]["Longitude"])
        
        # Find closest secondary warehouse from the sampled ones
        closest_secondary = min(secondary_loc_df_sampled.iterrows(), key=lambda row: calculate_distance(customer_lat, customer_lon, row[1]["Latitude"], row[1]["Longitude"]))
        secondary_warehouse = closest_secondary[1]["Warehouse"]
        secondary_distance = calculate_distance(customer_lat, customer_lon, closest_secondary[1]["Latitude"], closest_secondary[1]["Longitude"])
        
        # Adjust delivery, shipping, and damage ratios based on distance
        shipping_time_adjustment = primary_distance / 100  # Rough estimate based on distance
        delivery_time_adjustment = secondary_distance / 100
        damage_ratio_adjustment = min(primary_distance / 1000, 0.1)  # Damage ratio based on distance

        customer_warehouse_data.append([customer["Customer"], primary_warehouse, secondary_warehouse, shipping_time_adjustment, delivery_time_adjustment, damage_ratio_adjustment])

    warehouse_data_df = pd.DataFrame(customer_warehouse_data, columns=["Customer", "Primary_Warehouse", "Secondary_Warehouse", "Shipping_Time_Adjustment", "Delivery_Time_Adjustment", "Damage_Ratio_Adjustment"])

    customer_df = customer_df.merge(city_df.drop(columns={"Latitude","Longitude"}), left_on="City", right_on="City", how="left")

    customer_df = customer_df.merge(warehouse_data_df, on="Customer", how="left")

    result = {
        "City Data": city_df,
        "Customer Data": customer_df.drop(columns={'Primary_Warehouse','Secondary_Warehouse',}),
        "Secondary Warehouse Data": secondary_loc_df,
        "Primary Warehouse Data": primary_loc_df,
        "Supplier Data": supplier_df,
        "Warehouse Data": warehouse_data_df
    }

    return result