import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from keras.models import Sequential
from keras.layers import Dense
import matplotlib.pyplot as plt

import tkinter as tk
from tkinter import messagebox

# Load the dataset
data = pd.read_csv('world_population.csv')

# Preprocessing the data (Feature engineering)
X = data[['Year', 'GDP', 'LifeExpectancy']]  # Features (Year, GDP, Life Expectancy)
y = data['Population']  # Target (Population)


# Train Linear Regression Model
def train_linear_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model


# Train Deep Learning Model (Neural Network)
def train_deep_learning_model(X, y):
    model = Sequential()
    model.add(Dense(64, input_dim=X.shape[1], activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(X, y, epochs=100, batch_size=10, verbose=0)
    return model


# Function to predict future population
def predict_future_population(model, future_years, gdp_data, life_expectancy_data):
    future_data = pd.DataFrame({
        'Year': future_years,
        'GDP': gdp_data,
        'LifeExpectancy': life_expectancy_data
    })

    future_population = model.predict(future_data)
    return future_population


# Function to predict population for a country and year
def predict_population_for_country(country, year, growth_rate):
    country_data = data[data['Country'] == country]
    if country_data.empty:
        return None

    # Train model for the given country
    X_country = country_data[['Year', 'GDP', 'LifeExpectancy']]
    y_country = country_data['Population']
    linear_model = train_linear_model(X_country, y_country)

    # Predict the population for the given year using the model
    predicted_population = linear_model.predict(np.array([[year, 15.0, 75.0]]))[0]  # Example GDP and life expectancy

    # Apply growth rate
    predicted_population *= (1 + growth_rate / 100)

    return predicted_population


# Generate future years for prediction (for plotting)
future_years = np.arange(2025, 2031)  # Predict for years 2025 to 2030

# Sample GDP and Life Expectancy predictions for future years (this can be improved with proper forecasting)
future_gdp = np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0])  # Sample future GDP values (in trillion USD)
future_life_expectancy = np.array(
    [71.0, 72.0, 73.0, 74.0, 75.0, 76.0])  # Sample future life expectancy values (in years)

# Train models
linear_model = train_linear_model(X, y)
deep_model = train_deep_learning_model(X, y)

# Predict future population using both models
linear_predictions = predict_future_population(linear_model, future_years, future_gdp, future_life_expectancy)
deep_predictions = predict_future_population(deep_model, future_years, future_gdp, future_life_expectancy)

# Visualizing the results
plt.figure(figsize=(10, 6))
plt.plot(data['Year'], y, label='Historical Population', color='blue')
plt.plot(future_years, linear_predictions, label='Linear Regression Prediction', color='red', marker='o')
plt.plot(future_years, deep_predictions, label='Deep Learning Prediction', color='green', marker='o')
plt.xlabel('Year')
plt.ylabel('Population')
plt.title('World Population Prediction (Future Forecasting)')
plt.legend()
plt.show()

# Print predicted population values for future years
print("Linear Regression Predictions (Future Population):")
for year, pop in zip(future_years, linear_predictions):
    print(f"Year {year}: {pop:,.0f}")

print("\nDeep Learning Predictions (Future Population):")
for year, pop in zip(future_years, deep_predictions):
    print(f"Year {year}: {pop[0]:,.0f}")


# GUI function for user input
def run_gui():
    def on_predict(df=None):
        try:
            # Get user input
            country = country_entry.get()
            year = int(year_entry.get())
            growth_rate = float(growth_rate_entry.get())

            # Validate country input
            if country not in data['Country'].unique():
                print(df.columns.tolist())
                messagebox.showerror("Input Error", f"No data available for {country}. Please enter a valid country.")
                return

            # Predict population using the trained model
            predicted_population = predict_population_for_country(country, year, growth_rate)

            if predicted_population is None:
                messagebox.showerror("Error", f"No data available for {country}.")
            else:
                result_label.config(text=f"Predicted Population in {year} for {country}: {predicted_population:,.0f}")

        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid year and growth rate values.")

    # GUI Setup
    root = tk.Tk()
    root.title('Population Prediction')

    # Country Input
    tk.Label(root, text="Enter Country (e.g., USA, India, China):").pack(pady=10)
    country_entry = tk.Entry(root)
    country_entry.pack(pady=5)

    # Year Input
    tk.Label(root, text="Enter Year for Prediction:").pack(pady=10)
    year_entry = tk.Entry(root)
    year_entry.pack(pady=5)

    # Growth Rate Input
    tk.Label(root, text="Enter Estimated Growth Rate (% per year):").pack(pady=10)
    growth_rate_entry = tk.Entry(root)
    growth_rate_entry.pack(pady=5)

    # Predict Button
    predict_button = tk.Button(root, text="Predict Population", command=on_predict)
    predict_button.pack(pady=10)

    # Result Label
    result_label = tk.Label(root, text="Predicted Population will be shown here.", font=("Helvetica", 12))
    result_label.pack(pady=20)

    root.mainloop()


# Run the GUI
if __name__ == "__main__":
    run_gui()
