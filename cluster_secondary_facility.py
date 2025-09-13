import numpy as np
import pandas as pd
def calculate_pairwise_distances(customer_df):
    """
    pairwise Haversine distances (in kilometers)
    """
    R = 6371.0  
    
    latitudes = np.radians(customer_df['Latitude'].values)
    longitudes = np.radians(customer_df['Longitude'].values)
    
    lat1 = latitudes[:, np.newaxis]
    lon1 = longitudes[:, np.newaxis]
    lat2 = latitudes[np.newaxis, :]
    lon2 = longitudes[np.newaxis, :]
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    # Haversine formula
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    distance_matrix = R * c
    
    return distance_matrix


def find_closest_customer_vectorized(customer_df, sigma):
    """
    For each customer, find the closest customer based on the formula:
    (demand1 + demand2) / 2 * exp(-distance^2 / sigma^2)
    """
    demands = customer_df['Demand'].values
    
    #pairwise distances between all customers
    distance_matrix = calculate_pairwise_distances(customer_df)
    
    # Exp(-distance^2 / sigma^2)
    distance_squared = distance_matrix**2
    exp_term = np.exp(-distance_squared / sigma**2)
    
    demand_matrix = (demands[:, np.newaxis] + demands) / 2
    formula_values = demand_matrix * exp_term
    
    np.fill_diagonal(formula_values, -np.inf)  # Ignore diagonal (self-pairing)
    
    max_values = np.max(formula_values, axis=1)
    closest_customer_indices = np.argmax(formula_values, axis=1)
    
    closest_customers = customer_df.iloc[closest_customer_indices]['Customer'].values
    
    result_df = pd.DataFrame({
        'Customer1': customer_df['Customer'].values,
        'Customer2': closest_customers,
        'Similarity_Score': max_values
    })
    
    return result_df





def merge_customers(customer_df, similarity_df, merge_index):
    """
    Merge two customers with the highest similarity score.
    """
    # customers with the highest similarity score
    max_similarity_row = similarity_df.loc[similarity_df['Similarity_Score'].idxmax()]
    
    customer1 = customer_df[customer_df['Customer'] == max_similarity_row['Customer1']].iloc[0]
    customer2 = customer_df[customer_df['Customer'] == max_similarity_row['Customer2']].iloc[0]
    
    # Merge the customers
    new_customer_demand = (customer1['Demand'] + customer2['Demand']) / 2
    new_customer_latitude = (customer1['Latitude'] + customer2['Latitude']) / 2
    new_customer_longitude = (customer1['Longitude'] + customer2['Longitude']) / 2
    
    new_customer = {
        'Customer': f"Cluster_{merge_index}", 
        'Latitude': new_customer_latitude,
        'Longitude': new_customer_longitude,
        'Demand': new_customer_demand,
    }
    
    customer_df = customer_df[customer_df['Customer'] != customer1['Customer']]
    customer_df = customer_df[customer_df['Customer'] != customer2['Customer']]
    
    new_customer_df = pd.DataFrame([new_customer])
    
    customer_df = pd.concat([customer_df, new_customer_df], ignore_index=True)
    
    return customer_df




def reduce_secondary_warehouses(customer_df, rs, sigma):
    """
    Reduce the number of secondary warehouses to the target number `rs` by merging customers with the highest similarity.
    """
    current_secondary_warehouses = len(customer_df)
    merge_index = 0  
    secondary_warehouse = customer_df[['Customer', 'Latitude', 'Longitude','Demand']].copy()

    # Keep reducing the number of secondary warehouses until we reach the target
    while current_secondary_warehouses > rs:
        similarity_df = find_closest_customer_vectorized(secondary_warehouse, sigma)
        
        secondary_warehouse = merge_customers(secondary_warehouse, similarity_df, merge_index)
        
        # Update #secondary warehouses
        current_secondary_warehouses = len(secondary_warehouse)
        merge_index += 1  
    
    secondary_warehouse = secondary_warehouse.rename(columns={"Customer":"Secondary_warehouse"})
    
    return secondary_warehouse



def find_nearest_secondary_warehouse_vectorized(customer_df, secondary_warehouses):
    """
    For each customer, find the nearest secondary warehouse.
    """

    customer_coords = customer_df[['Latitude', 'Longitude']].to_numpy()
    warehouse_coords = secondary_warehouses[['Latitude', 'Longitude']].to_numpy()

    distances = np.linalg.norm(customer_coords[:, np.newaxis, :] - warehouse_coords[np.newaxis, :, :], axis=2)
    
    nearest_warehouse_indices = np.argmin(distances, axis=1)
    
    # Get the nearest warehouse for each customer
    nearest_warehouse_info = secondary_warehouses.iloc[nearest_warehouse_indices]
    
    customer_df['Nearest_Secondary_Warehouse'] = nearest_warehouse_info['Secondary_warehouse'].values
    customer_df['Warehouse_Latitude'] = nearest_warehouse_info['Latitude'].values
    customer_df['Warehouse_Longitude'] = nearest_warehouse_info['Longitude'].values
    customer_df['Warehouse_Demand'] = nearest_warehouse_info['Demand'].values
    customer_df['Distance_to_Warehouse'] = np.min(distances, axis=1)
    
    return customer_df


def total_demand_secondary_warehouse(customer_df, secondary_warehouses):
    '''
    Get total demand for each secondary facility.
    '''
    customer_with_warehouses = find_nearest_secondary_warehouse_vectorized(customer_df, secondary_warehouses)
    secondary_warehouses = secondary_warehouses.merge(customer_with_warehouses.groupby(by='Nearest_Secondary_Warehouse').agg(
    total_demand=('Demand','sum')
    ).reset_index(),left_on='Secondary_warehouse',right_on='Nearest_Secondary_Warehouse').drop(columns={
        'Demand','Nearest_Secondary_Warehouse'
    })
    return secondary_warehouses