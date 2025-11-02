import pandas as pd
import numpy as np


# Function to generate synthetic world population dataset
def generate_dataset():
    # Set a random seed for reproducibility
    np.random.seed(42)

    # Define the years for the dataset
    years = np.arange(1960, 2021, 5)  # Data from 1960 to 2020, every 5 years

    # Simulate GDP values (in trillions of USD)
    gdp = np.round(np.random.uniform(1.0, 15.0, len(years)), 1)

    # Simulate life expectancy values (in years)
    life_expectancy = np.round(np.random.uniform(50, 70, len(years)), 1)

    # Simulate population values (in billions)
    population = np.round(np.random.uniform(3.0, 8.0, len(years)) * 1e9)  # Population in billions

    # Create a DataFrame
    data = pd.DataFrame({
        'Year': years,
        'GDP': gdp,
        'LifeExpectancy': life_expectancy,
        'Population': population
    })

    # Save the dataset to a CSV file
    data.to_csv('world_population.csv', index=False)

    print("Dataset generated and saved as 'world_population.csv'")


# Run the function to generate the dataset
generate_dataset()
