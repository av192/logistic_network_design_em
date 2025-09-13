import numpy as np
import networkx as nx
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def update_primary_coordinates(sample_primary, supplier_df, secondary_warehouses, cs=0.024, cp=0.06):
    '''
    EM Algo for updating primary co-ordinates.
    '''

    num_suppliers = supplier_df.shape[0]
    num_primaries = sample_primary.shape[0]
    num_secondaries = secondary_warehouses.shape[0]

    # E Step

    # Build graph for dijsktra
    G = nx.DiGraph()
    for idx, row in supplier_df.iterrows():
        G.add_node(row['Supplier'], pos=(row['Latitude'], row['Longitude']), type='supplier')
    for idx, row in sample_primary.iterrows():
        G.add_node(row['Warehouse'], pos=(row['Latitude'], row['Longitude']), type='primary')
    for idx, row in secondary_warehouses.iterrows():
        G.add_node(row['Secondary_warehouse'], pos=(row['Latitude'], row['Longitude']), type='secondary')

    # Edges: supplier->primary
    for s_idx, s_row in supplier_df.iterrows():
        for p_idx, p_row in sample_primary.iterrows():
            dist = haversine(s_row['Latitude'], s_row['Longitude'], p_row['Latitude'], p_row['Longitude'])
            G.add_edge(s_row['Supplier'], p_row['Warehouse'], weight=cs*dist) # weighted - cs

    # Edges: primary->secondary
    for p_idx, p_row in sample_primary.iterrows():
        for sec_idx, sec_row in secondary_warehouses.iterrows():
            dist = haversine(p_row['Latitude'], p_row['Longitude'], sec_row['Latitude'], sec_row['Longitude'])
            G.add_edge(p_row['Warehouse'], sec_row['Secondary_warehouse'], weight=cp*dist) # weighted - cp

    # Compute flows
    PS_flow = np.zeros((num_primaries, num_secondaries))
    dist_PS_matrix = np.zeros((num_primaries, num_secondaries))
    for i, p_name in enumerate(sample_primary['Warehouse']):
        for j, sec_name in enumerate(secondary_warehouses['Secondary_warehouse']):
            try:
                dist = nx.dijkstra_path_length(G, source=p_name, target=sec_name, weight='weight')
            except nx.NetworkXNoPath:
                dist = np.inf
            dist_PS_matrix[i, j] = dist #Primary to secondary flow.

    for j in range(num_secondaries):
        inv_dist = np.array([1/d if d>0 and d!=np.inf else 0 for d in dist_PS_matrix[:, j]])
        total_weight = inv_dist.sum()
        if total_weight > 0:
            PS_flow[:, j] = secondary_warehouses['total_demand'].iloc[j] * (inv_dist / total_weight)

    PP_flow = np.zeros((num_primaries, num_primaries))
    primary_coords = sample_primary[['Latitude', 'Longitude']].values
    for i in range(num_primaries):
        total_outflow = PS_flow[i, :].sum()
        pp_amount = 0.05 * total_outflow
        dists = np.linalg.norm(primary_coords - primary_coords[i], axis=1)
        dists[i] = np.inf
        closest_idx_i = np.argmin(dists) # Primary to primary flow.
        PP_flow[closest_idx_i, i] = pp_amount

    SP_flow = np.zeros((num_suppliers, num_primaries))
    dist_SP_matrix = np.zeros((num_suppliers, num_primaries))
    for i, s_name in enumerate(supplier_df['Supplier']):
        for j, p_name in enumerate(sample_primary['Warehouse']):
            try:
                dist = nx.dijkstra_path_length(G, source=s_name, target=p_name, weight='weight')
            except nx.NetworkXNoPath:
                dist = np.inf
            dist_SP_matrix[i, j] = dist
    for j in range(num_primaries):
        total_needed = PS_flow[j, :].sum() + PP_flow[:, j].sum()
        inv_dist = np.array([1/d if d>0 and d!=np.inf else 0 for d in dist_SP_matrix[:, j]])
        total_weight = inv_dist.sum()
        if total_weight > 0:
            SP_flow[:, j] = total_needed * (inv_dist / total_weight) #supplier to primary flow.

    # Tau matrix
    tau = np.zeros((num_primaries, num_primaries))
    dists = np.linalg.norm(primary_coords[:, None, :] - primary_coords[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    closest_idx = np.argmin(dists, axis=1)
    for i in range(num_primaries):
        for j in range(num_primaries):
            if i != j:
                tau[i,j] = -cp * (PP_flow[i,j] + PP_flow[j,i])
    for i in range(num_primaries):
        tau[i,i] = cs*SP_flow[:,i].sum() + cp*(PP_flow[i, closest_idx[i]] + PP_flow[closest_idx[i],i]) + cp*PS_flow[i,:].sum()

    # Matrices A and B
    supplier_lat = supplier_df['Latitude'].values
    secondary_lat = secondary_warehouses['Latitude'].values
    supplier_lon = supplier_df['Longitude'].values
    secondary_lon = secondary_warehouses['Longitude'].values

    A = cs * (SP_flow.T @ supplier_lat) + cp * (PS_flow @ secondary_lat)
    A = A.reshape(-1,1)
    B = cs * (SP_flow.T @ supplier_lon) + cp * (PS_flow @ secondary_lon)
    B = B.reshape(-1,1)

    # Updated coordinates
    tau_inv = np.linalg.inv(tau)
    updated_lat = tau_inv @ A
    updated_lon = tau_inv @ B

    return updated_lat, updated_lon


def optimize_primary_locations(sample_primary, supplier_df, secondary_warehouses, cs=0.024, cp=0.06, tol=1e-4, max_iter=50):
    # Initialize primary coordinates
    primary_coords = sample_primary[['Latitude', 'Longitude']].values.copy()
    prev_lat = primary_coords[:, 0].reshape(-1,1)
    prev_lon = primary_coords[:, 1].reshape(-1,1)

    for iteration in range(max_iter):
        # Update coordinates till max_iter
        updated_lat, updated_lon = update_primary_coordinates(
            sample_primary.assign(Latitude=prev_lat.flatten(), Longitude=prev_lon.flatten()),
            supplier_df,
            secondary_warehouses,
            cs=cs,
            cp=cp
        )
        
        # Compute maximum change
        max_change = max(np.max(np.abs(updated_lat - prev_lat)), np.max(np.abs(updated_lon - prev_lon)))
        
        # Update previous values
        prev_lat, prev_lon = updated_lat, updated_lon
        
        # Check for convergence
        if max_change < tol:
            break
    warehouse_names = [f"Primary_Warehouse_{i+1}" for i in range(sample_primary.shape[0])]
    return updated_lat, updated_lon, pd.DataFrame({
        'Warehouse': warehouse_names,
        'Latitude': updated_lat.flatten(),
        'Longitude': updated_lon.flatten()
    })
