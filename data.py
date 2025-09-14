import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

sns.set_style("whitegrid")

# Task 1: Load and Explore the Dataset
try:

    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    if df.isnull().sum().sum() == 0:
        print("\nNo missing values found. Dataset is clean.")
    else:
       
        df = df.fillna(df.mean(numeric_only=True))
        print("\nMissing values filled with column means.")

except FileNotFoundError:
    print("Error: Dataset could not be loaded. Please check the file path.")
except Exception as e:
    print(f"An unexpected error occurred: {str(e)}")

# Task 2: Basic Data Analysis
try:
    # Compute basic statistics
    print("\nStatistical Summary of Numerical Columns:")
    print(df.describe())
    
    # Group by species and compute mean for numerical columns
    print("\nMean Values by Species:")
    print(df.groupby('species').mean())
    
    # Observations
    print("\nObservations:")
    print("- Setosa species has the smallest average petal length and width.")
   

except Exception as e:
    print(f"Error during analysis: {str(e)}")

# Task 3: Data Visualization
try:
 
    plt.figure(figsize=(15, 10))

    # 1. Line Chart: Mean measurements across species
    plt.subplot(2, 2, 1)
    mean_by_species = df.groupby('species').mean()
    for column in mean_by_species.columns:
        plt.plot(mean_by_species.index, mean_by_species[column], marker='o', label=column)
    plt.title('Mean Measurements by Species')
    plt.xlabel('Species')
    plt.ylabel('Mean Value (cm)')
    plt.legend()
    plt.xticks(rotation=45)

    # 2. Bar Chart: Average petal length per species
    plt.subplot(2, 2, 2)
    sns.barplot(x='species', y='petal length (cm)', data=df)
    plt.title('Average Petal Length by Species')
  

    # 3. Histogram: Distribution of sepal length
    plt.subplot(2, 2, 3)
    sns.histplot(df['sepal length (cm)'], bins=20, kde=True)
    plt.title('Distribution of Sepal Length')
  

    # 4. Scatter Plot: Sepal length vs. Petal length
    plt.subplot(2, 2, 4)
    sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', size='species', data=df)
    plt.title('Sepal Length vs. Petal Length')
   
    
    plt.tight_layout()
    plt.show()

    # Additional Insights
    print("\nVisualization Insights:")
    print("- The line chart shows clear differences in measurements across species.")
   

except Exception as e:
    print(f"Error during visualization: {str(e)}")