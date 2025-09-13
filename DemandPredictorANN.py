import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

class DemandPredictorMLP:
    def __init__(self, hidden_layers):
        """
        Initializes the MLP Regressor model with given hidden layers.
        """
        self.hidden_layers = tuple(hidden_layers)
        self.model = MLPRegressor(hidden_layer_sizes=self.hidden_layers, max_iter=1000, random_state=42)
        self.scaler = StandardScaler()
        
    def fit(self, customer_df):
        """
        Fit the MLP model to customer data.
        """

        customer_data = customer_df.copy()

        X = customer_data.drop(columns=['Customer', 'City', 'Latitude', 'Longitude', 'Demand'])
        y = customer_data['Demand']

        #Normalize
        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        print(f"Training complete.\nMean Absolute Error: {mae}\nMean Squared Error: {mse}")

    def predict(self, customer_df):
        """
        Predict demand for new customer data.
        """
        customer_data = customer_df.copy()

        X = customer_data[['Employment_Rate', 'Avg_Wage', 'Population', 'Shipping_Time_Adjustment',
       'Delivery_Time_Adjustment', 'Damage_Ratio_Adjustment']]

        X_scaled = self.scaler.transform(X)

        y_pred = self.model.predict(X_scaled)

        return y_pred
