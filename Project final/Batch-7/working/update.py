import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Load the dataset (example: dataset.csv should have 'Year' and 'Population' columns)
def load_data():
    data = pd.read_csv('world_population.csv')
    return data

# Preprocess data
def preprocess_data(data):
    data = data.dropna()  # Handle missing values
    X = data[['Year']]  # Features (year)
    y = data['Population']  # Target (population)
    return X, y

# Train machine learning model
def train_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model

# Predict population for a given year
def predict_population(year, model):
    return model.predict(np.array([[year]]))[0]

# Show graph for analysis
def show_graph(data, model):
    plt.figure(figsize=(10, 6))
    plt.scatter(data['Year'], data['Population'], color='blue', label='Data')
    plt.plot(data['Year'], model.predict(data[['Year']]), color='red', label='Regression Line')
    plt.title('World Population Prediction')
    plt.xlabel('Year')
    plt.ylabel('Population')
    plt.legend()
    plt.show()

# GUI function
def run_gui():
    def on_predict():
        try:
            year = int(year_entry.get())
            population = predict_population(year, model)
            result_label.config(text=f"Predicted Population in {year}: {population:,.0f}")
        except ValueError:
            messagebox.showerror("Input Error", "Please enter a valid year.")

    # Load and prepare data
    data = load_data()
    X, y = preprocess_data(data)
    model = train_model(X, y)  # Train the model here

    # GUI setup
    root = tk.Tk()
    root.title('World Population Prediction')

    # Year Input
    tk.Label(root, text="Enter Year for Prediction:").pack(pady=10)
    year_entry = tk.Entry(root)
    year_entry.pack(pady=5)

    # Predict Button
    predict_button = tk.Button(root, text="Predict Population", command=on_predict)
    predict_button.pack(pady=10)

    # Result Label
    result_label = tk.Label(root, text="Predicted Population will be shown here.", font=("Helvetica", 12))
    result_label.pack(pady=20)

    # Show Graph Button
    show_graph_button = tk.Button(root, text="Show Population Growth Graph", command=lambda: show_graph(data, model))
    show_graph_button.pack(pady=10)

    root.mainloop()

# Run the GUI
if __name__ == "__main__":
    run_gui()
