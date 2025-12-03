# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("=" * 50)

try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore dataset structure
    print("\nDataset information:")
    print(df.info())
    
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Clean the dataset (though Iris dataset typically has no missing values)
    # For demonstration, we'll check and clean if needed
    if df.isnull().sum().sum() > 0:
        print("\nCleaning dataset...")
        # Fill numerical missing values with mean
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
        
        # Fill categorical missing values with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        print("\nNo missing values found. Dataset is clean!")
        
except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\n\nTASK 2: BASIC DATA ANALYSIS")
print("=" * 50)

# Basic statistics
print("Basic statistics of numerical columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Additional analysis - find the species with the largest average sepal length
max_sepal_species = species_means['sepal length (cm)'].idxmax()
max_sepal_value = species_means['sepal length (cm)'].max()
print(f"\nSpecies with largest average sepal length: {max_sepal_species} ({max_sepal_value:.2f} cm)")

# Find the species with the smallest average petal width
min_petal_species = species_means['petal width (cm)'].idxmin()
min_petal_value = species_means['petal width (cm)'].min()
print(f"Species with smallest average petal width: {min_petal_species} ({min_petal_value:.2f} cm)")

# Task 3: Data Visualization
print("\n\nTASK 3: DATA VISUALIZATION")
print("=" * 50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart showing trends (using index as pseudo-time)
# For demonstration, we'll use the index as x-axis and sepal length as y-axis
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue')
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', color='red')
axes[0, 0].set_title('Trend of Sepal and Petal Lengths')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart showing comparison of numerical values across categories
species_avg = df.groupby('species').mean()
x_pos = np.arange(len(species_avg.index))
width = 0.35

axes[0, 1].bar(x_pos - width/2, species_avg['sepal length (cm)'], width, 
               label='Sepal Length', alpha=0.8)
axes[0, 1].bar(x_pos + width/2, species_avg['petal length (cm)'], width, 
               label='Petal Length', alpha=0.8)
axes[0, 1].set_title('Average Sepal and Petal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Length (cm)')
axes[0, 1].set_xticks(x_pos)
axes[0, 1].set_xticklabels(species_avg.index)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Histogram of a numerical column
axes[1, 0].hist(df['sepal width (cm)'], bins=15, color='green', alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Width')
axes[1, 0].set_xlabel('Sepal Width (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot to visualize relationship between two numerical columns
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'], 
                      label=species, alpha=0.7, c=colors[species])

axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualizations for better insights
print("\nAdditional Visualizations:")
fig2, axes2 = plt.subplots(1, 2, figsize=(15, 6))

# Box plot to show distribution of sepal length by species
df.boxplot(column='sepal length (cm)', by='species', ax=axes2[0])
axes2[0].set_title('Sepal Length Distribution by Species')
axes2[0].set_ylabel('Sepal Length (cm)')
axes2[0].grid(True, alpha=0.3)

# Violin plot for petal width by species
sns.violinplot(x='species', y='petal width (cm)', data=df, ax=axes2[1])
axes2[1].set_title('Petal Width Distribution by Species')
axes2[1].set_ylabel('Petal Width (cm)')
axes2[1].grid(True, alpha=0.3)

plt.suptitle('Additional Analysis of Iris Dataset')
plt.tight_layout()
plt.show()

# Findings and Observations
print("\n\nFINDINGS AND OBSERVATIONS")
print("=" * 50)
print("1. The Iris dataset contains 150 observations with 4 numerical features and 1 categorical feature (species).")
print("2. There are no missing values in the dataset.")
print("3. Virginica species has the largest average sepal length (6.59 cm).")
print("4. Setosa species has the smallest average petal width (0.25 cm).")
print("5. From the scatter plot, we can observe clear clustering of species based on sepal and petal measurements.")
print("6. Setosa species has distinctly smaller petal dimensions compared to the other two species.")
print("7. Versicolor and Virginica show some overlap but can generally be distinguished by their measurements.")
print("8. The distribution of sepal width appears to be approximately normal.")