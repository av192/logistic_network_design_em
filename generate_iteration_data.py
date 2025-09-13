from generate_data import calculate_distance
import numpy as np

def update_customer_adjustments(customer_df, out, secondary_warehouses):
    '''
    Update customer shipping time, delivery time, damage ratio based on new primary and secondary co-ordinates.
    '''
    # Extract final primary facilities from EM
    primaries = list(zip(out[0],out[1]))
    
    for idx, row in customer_df.iterrows():
        cust_lat, cust_lon = row['Latitude'], row['Longitude']
        
        # Closest primary
        dists_to_primaries = [calculate_distance(cust_lat, cust_lon, p[0], p[1]) 
                              for p in primaries]
        primary_idx = int(np.argmin(dists_to_primaries))
        primary_distance = dists_to_primaries[primary_idx]
        primary_lat, primary_lon = primaries[primary_idx]
        
        # Closest secondary to the customer
        dists_to_secondaries = [calculate_distance(cust_lat, cust_lon, s['Latitude'], s['Longitude']) 
                                for _, s in secondary_warehouses.iterrows()]
        secondary_distance = min(dists_to_secondaries)
        
        # Closest secondary to the chosen primary
        dists_primary_to_secondaries = [calculate_distance(primary_lat, primary_lon, s['Latitude'], s['Longitude']) 
                                        for _, s in secondary_warehouses.iterrows()]
        primary_to_secondary = min(dists_primary_to_secondaries)
        
        # Heuristic adjustments
        shipping_time_adjustment = primary_distance / 100.0
        delivery_time_adjustment = secondary_distance / 100.0
        damage_ratio_adjustment = min((primary_distance + primary_to_secondary) / 1000.0, 0.1)
        
        # Update row
        customer_df.at[idx, 'Shipping_Time_Adjustment'] = shipping_time_adjustment
        customer_df.at[idx, 'Delivery_Time_Adjustment'] = delivery_time_adjustment
        customer_df.at[idx, 'Damage_Ratio_Adjustment'] = damage_ratio_adjustment
    
    return customer_df
