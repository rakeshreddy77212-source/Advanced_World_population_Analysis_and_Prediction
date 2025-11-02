import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures

# Example data (replace this with your dataset)
data = {
    'Year': [1955, 1960, 1965, 1970, 1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024],
    'World Population': [2.77, 3.03, 3.33, 3.70, 4.03, 4.43, 4.85, 5.32, 5.65, 6.12, 6.53, 6.93, 7.35, 7.79, 8.00],
    'GDP (Trillions USD)': [6.15, 6.78, 7.25, 8.42, 9.56, 11.08, 13.12, 19.16, 22.52, 31.89, 42.15, 63.50, 74.82, 84.54, 95.00],
    'Life Expectancy': [48.0, 49.0, 50.0, 55.0, 59.0, 62.0, 64.0, 66.0, 68.0, 70.0, 71.0, 72.5, 73.5, 74.5, 75.0]
}

# Convert the data to a DataFrame
df = pd.DataFrame(data)

# Interpolate the population for each year (linear interpolation)
years_full = np.arange(df['Year'].min(), df['Year'].max() + 1)
population_full = np.interp(years_full, df['Year'], df['World Population'])

# Now we have population data for every year between 1955 and 2024
df_full = pd.DataFrame({
    'Year': years_full,
    'World Population': population_full
})

# Plotting the interpolated population data
plt.figure(figsize=(10, 6))
plt.plot(df_full['Year'], df_full['World Population'], label="Interpolated Population", color='blue', marker='o')
plt.xlabel('Year')
plt.ylabel('World Population (Billions)')
plt.title('World Population (Interpolated) from 1955 to 2024')
plt.grid(True)
plt.legend()
plt.show()

# Train a Linear Regression model (you can use a more complex model for higher accuracy)
X = df_full[['Year']].values  # Features (Year)
y = df_full['World Population'].values  # Target (Population)

# Fit the linear regression model
linear_model = LinearRegression()
linear_model.fit(X, y)

# Predict the population for a future year (e.g., 2030)
future_years = np.array([[2030]])
predicted_population = linear_model.predict(future_years)
print(f"Predicted world population in 2030: {predicted_population[0]:,.2f} billion")

# You can also use Polynomial Regression for better accuracy
poly = PolynomialFeatures(degree=3)  # Degree of polynomial (higher degree = more complexity)
X_poly = poly.fit_transform(X)
poly_model = LinearRegression()
poly_model.fit(X_poly, y)

# Predict population for future years using the polynomial model
predicted_poly_population = poly_model.predict(poly.transform(future_years))
print(f"Polynomial predicted world population in 2030: {predicted_poly_population[0]:,.2f} billion")
