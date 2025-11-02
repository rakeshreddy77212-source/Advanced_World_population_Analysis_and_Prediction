import pandas as pd
import numpy as np

# Define years range from 1950 to 2020
years = np.arange(1950, 2021, 10)  # Every 10 years from 1950 to 2020

# Generate population data based on a basic growth model (just for illustration)
# You can adjust the multiplier based on real-world growth data or patterns
population = [2536431, 3026848, 3691174, 4449043, 5368703, 6172374, 6931190, 7807996]

# Create the DataFrame
data = pd.DataFrame({
    'Year': years,
    'Population': population
})

# Save the dataset to a CSV file
data.to_csv('world_population.csv', index=False)

print("Dataset Created Successfully!")
print(data.head())
