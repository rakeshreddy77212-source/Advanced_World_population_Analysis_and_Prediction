import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from keras.models import Sequential
from keras.layers import Dense
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import mplcursors
import time

# Load the original dataset and the expanded dataset with 20 countries
original_data = pd.read_csv('world_population.csv')  # The original dataset
expanded_data = pd.read_csv('20_countries_population.csv')  # Dataset with 20 countries

# Append the expanded dataset to the original dataset
data = pd.concat([original_data, expanded_data]).drop_duplicates().reset_index(drop=True)

# Normalize country names to lower case for consistent matching
data['Country'] = data['Country'].str.lower()
data['Country'] = data['Country'].fillna('unknown')  # Replace NaN values with 'unknown'

# Get the top 20 countries by population (from the most recent year available)
top_countries = [
    "China", "India", "USA", "Indonesia", "Brazil", "Russia", "Mexico",
    "Japan", "Germany", "France", "Italy", "UK", "Spain", "South Korea",
    "Turkey", "Australia", "Canada", "Saudi Arabia", "South Africa", "Egypt"
]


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


# Function to plot world population graph
def plot_world_population_graph(plot_frame, future_years=None, linear_predictions=None, deep_predictions=None):
    world_population_data = {
        'Year': [1955, 1960, 1965, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024],
        'World Population': [2.77, 3.03, 3.33, 3.70, 4.03, 4.43, 4.85, 5.32, 5.65, 6.12, 6.53, 6.93, 7.35, 7.79, 8.00]
    }

    df = pd.DataFrame(world_population_data)

    # Plotting the world population data
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df['Year'], df['World Population'], label="World Population", color='blue', marker='o')

    # If prediction data is provided, plot it
    if future_years is not None and linear_predictions is not None and deep_predictions is not None:
        ax.plot(future_years, linear_predictions, label='Linear Regression Prediction', color='red', linestyle='--')
        ax.plot(future_years, deep_predictions, label='Deep Learning Prediction', color='purple', linestyle='--')

    # Black theme for chart background and white text
    fig.patch.set_facecolor('black')  # Chart background
    ax.set_facecolor('black')  # Plot area background
    ax.tick_params(axis='both', colors='white')  # Tick color
    ax.set_xlabel('Year', color='white')  # X-axis label color
    ax.set_ylabel('World Population (Billions)', color='white')  # Y-axis label color
    ax.set_title('World Population (Real-Time Data)', color='white')  # Title color
    ax.legend(facecolor='black', edgecolor='white')  # Legend background and border color

    cursor = mplcursors.cursor(ax, hover=True)
    cursor.connect("add", lambda sel: sel.annotation.set_text(f"{sel.target[1]:,.2f} Billion"))

    for widget in plot_frame.winfo_children():
        widget.destroy()

    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.draw()
    canvas.get_tk_widget().pack()


# Function to predict population based on growth rate
def predict_population_for_country(country, year, growth_rate):
    # Get the most recent data for the country
    country_data = data[data['Country'] == country]

    if country_data.empty:
        return None

    # Get the most recent year and population for the country
    most_recent_data = country_data.iloc[-1]
    most_recent_year = most_recent_data['Year']
    most_recent_population = most_recent_data['Population']

    # Calculate the number of years between the most recent year and the predicted year
    years_diff = year - most_recent_year

    if years_diff <= 0:
        return most_recent_population  # If the year is the same or in the past, return the most recent population

    # Apply the compound growth formula
    predicted_population = most_recent_population * (1 + growth_rate / 100) ** years_diff

    return predicted_population
# Get the most recent world population data from the dataset
# Function to get the current population dynamically
def get_current_population():
    """Function to dynamically fetch the current world population."""
    world_population_data = {
        'Year': [1955, 1960, 1965, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024],
        'Population': [2.77, 3.03, 3.33, 3.70, 4.03, 4.43, 4.85, 5.32, 5.65, 6.12, 6.53, 6.93, 7.35, 7.79, 8.00]
    }
    df = pd.DataFrame(world_population_data)
    most_recent_population = df.iloc[-1]['Population']  # Get the latest population value
    return most_recent_population




# GUI function for user input
def run_gui():
    def on_predict():
        try:
            country = country_combobox.get().strip().lower()
            year = int(year_entry.get())
            growth_rate = float(growth_rate_entry.get())

            if country not in data['Country'].values:
                messagebox.showerror("Input Error", f"No data available for {country}.")
                return

            predicted_population = predict_population_for_country(country, year, growth_rate)
            if predicted_population is None:
                messagebox.showerror("Error", f"No data available for {country}.")
            else:
                predicted_population_in_crores = round(predicted_population / 10_000_000, 2)
                result_label.config(
                    text=f"Predicted Population in {year} for {country}: {predicted_population_in_crores} Crores")

            plot_graph(country, year)

        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid year and growth rate values.")

    def plot_graph(country, year):
        country_data = data[data['Country'] == country]
        if country_data.empty:
            return

        # Prepare data for interpolation and prediction
        X_country = country_data[['Year']].values
        y_country = country_data['Population'].values

        # Get the current year dynamically
        current_year = time.localtime().tm_year
        future_years = np.arange(current_year, year + 1)

        # Fit the linear regression model
        linear_model_country = train_linear_model(X_country, y_country)
        linear_predictions_country = linear_model_country.predict(X_country)

        # Deep Learning Model Predictions
        X_country_dl = country_data[['Year', 'GDP', 'LifeExpectancy']].values
        deep_model_country = train_deep_learning_model(X_country_dl, y_country)
        deep_predictions_country = deep_model_country.predict(X_country_dl)

        # Predict population for future years
        linear_future_population = linear_model_country.predict(future_years.reshape(-1, 1))
        deep_future_population = deep_model_country.predict(
            np.array([[future_year, 15.0, 75.0] for future_year in future_years])
        )

        # Create the plot
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot historical data (blue)
        ax.plot(country_data['Year'], y_country, label='Historical Data', color='blue', marker='o')

        # Plot predictions only for future years
        ax.plot(future_years, linear_future_population, label='Linear Regression Prediction', color='red',
                linestyle='--')
        ax.plot(future_years, deep_future_population, label='Deep Learning Prediction', color='purple', linestyle='--')

        # Black theme for chart background and white text
        fig.patch.set_facecolor('black')  # Chart background
        ax.set_facecolor('black')  # Plot area background
        ax.tick_params(axis='both', colors='white')  # Tick color
        ax.set_xlabel('Year', color='white')  # X-axis label color
        ax.set_ylabel('Population', color='white')  # Y-axis label color
        ax.set_title(f'Population Prediction for {country}', color='white')  # Title color
        ax.legend(facecolor='black', edgecolor='white')  # Legend background and border color

        cursor = mplcursors.cursor(ax, hover=True)
        cursor.connect("add", lambda sel: sel.annotation.set_text(f"{sel.target[1] / 10 ** 7:.2f} Crores"))

        for widget in plot_frame.winfo_children():
            widget.destroy()

        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack()

    def on_analyze_world_population():
        # Get current year and predict for the next 10 years
        current_year = time.localtime().tm_year
        future_years = np.arange(current_year, current_year + 11)

        # Train the world population models (linear and deep learning)
        world_population_data = {
            'Year': [1955, 1960, 1965, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024],
            'Population': [2.77, 3.03, 3.33, 3.70, 4.03, 4.43, 4.85, 5.32, 5.65, 6.12, 6.53, 6.93, 7.35, 7.79, 8.00]
        }
        df = pd.DataFrame(world_population_data)
        X_world = df[['Year']].values
        y_world = df['Population'].values

        # Linear Model for World Population
        linear_model_world = train_linear_model(X_world, y_world)
        linear_predictions_world = linear_model_world.predict(future_years.reshape(-1, 1))

        # Deep Learning Model for World Population
        X_world_dl = df[['Year']].values  # Simple model, year-based prediction
        deep_model_world = train_deep_learning_model(X_world_dl, y_world)
        deep_predictions_world = deep_model_world.predict(future_years.reshape(-1, 1))

        # Plot the world population graph with predictions
        plot_world_population_graph(plot_frame, future_years, linear_predictions_world, deep_predictions_world)

    def on_back():
        # Reset the main page to default view
        plot_world_population_graph(plot_frame)

    # Create the main window
    root = tk.Tk()
    root.title('Population Prediction')

    # Add background color to the main window
    root.config(bg='lightblue')
    # Get the dynamic current population

    # Add button to analyze world population
    analyze_button = tk.Button(root, text="Analyze World Population", command=on_analyze_world_population, bg='green',
                               fg='white', font=('Arial', 12))
    analyze_button.pack(pady=10)

    # Back button to reset to the default page
    back_button = tk.Button(root, text="Back", command=on_back, bg='orange', fg='white', font=('Arial', 12))
    back_button.pack(pady=10)

    tk.Label(root, text="Select Country (Top 20 by Population):", bg='lightblue', font=('Arial', 12)).pack(pady=10)
    country_combobox = ttk.Combobox(root, values=top_countries, width=50)
    country_combobox.pack(pady=5)

    tk.Label(root, text="Enter Year for Prediction:", bg='lightblue', font=('Arial', 12)).pack(pady=10)
    year_entry = tk.Entry(root, font=('Arial', 12))
    year_entry.pack(pady=5)

    tk.Label(root, text="Enter Estimated Growth Rate (% per year):", bg='lightblue', font=('Arial', 12)).pack(pady=10)
    growth_rate_entry = tk.Entry(root, font=('Arial', 12))
    growth_rate_entry.pack(pady=5)

    predict_button = tk.Button(root, text="Predict Population", command=on_predict, bg='blue', fg='white',
                               font=('Arial', 12))
    predict_button.pack(pady=10)

    result_label = tk.Label(root, text="Predicted Population will be shown here.", font=("Helvetica", 12))
    result_label.pack(pady=20)
    current_population = get_current_population()

    # Display the dynamic current world population
    current_population_label = tk.Label(root, text=f"Current World Population: {current_population:.2f} Billion",
                                        bg='lightblue', font=('Arial', 12))
    current_population_label.pack(pady=10)

    plot_frame = tk.Frame(root)
    plot_frame.pack(pady=20)

    # Default plot of world population
    plot_world_population_graph(plot_frame)

    root.mainloop()


# Run the GUI
if __name__ == "__main__":
    run_gui()
