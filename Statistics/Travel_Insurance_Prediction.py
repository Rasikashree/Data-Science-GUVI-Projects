"""
**** Project - Travel Insurance Prediction Data Cleaning ****
Dataset:
Columns - Age,Employment type, Graduate or Not, Annual Income, Family members, Chronic Diseases, Frequent Flyer, Ever Travelled abroad, Travel Insurance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from matplotlib import figure

warnings.simplefilter("ignore")

# ** DATA EXPLORATIONS **
df = pd.read_csv("TravelInsurancePrediction.csv")
print(df.head())
# Looking for no. of missing values in the dataset
print(df.isna().sum())

# ** DATA CLEANING **
# Dropping few columns from the dataset
# column -> axis = 1
df.drop(["Unnamed: 0","GraduateOrNot"], axis = 1, inplace = True)
print(" After Dropping few columns from the dataset",df.head())
# Min, Max decision based on df.describe()

# ** DATA VISUALIZATION **
# Select only numeric columns for correlation
numeric_df = df.select_dtypes(include='number')
# Plot the correlation heatmap
fig, ax = plt.subplots(figsize = (8,6))
sns.heatmap(numeric_df.corr(), annot = True, fmt = '.1g', cmap = "viridis", cbar = True)
plt.title("Correlation Matrix of Numeric Columns")
plt.show()


plt.style.use("classic")

# Generate a unique color for each age value
unique_ages = df['Age'].nunique()
palette = sns.color_palette("Set1", unique_ages) # Vibrant, distinct colors

# Create the plot
fig,ax = plt.subplots(figsize = (8,6))
sns.countplot(x = "Age", data = df, ax = ax, palette = palette, order = sorted(df["Age"].unique()))

# Beautify
ax.set_title("Age distribution", fontsize = 14)
ax.set_xlabel("Age", fontsize = 12)
ax.set_ylabel("Count", fontsize = 12)
plt.xticks(rotation = 90)
plt.tight_layout()
plt.show()

# ** Annual Income Distribution **

# Create the plot
fig, ax = plt.subplots(figsize = (10,6))
sns.histplot(df["AnnualIncome"], kde = True, color = "green", ax = ax)

# Beautify
mean_income = df["AnnualIncome"].mean()
ax.axvline(mean_income, color = 'red', linestyle = '--', linewidth = 2, label = f"Mean: {mean_income: .2f}")
ax.set_title(f"Annual Income Distribution [mean: {mean_income: .2f}]", fontsize = 14)
ax.set_xlabel("Annual Income", fontsize = 12)
ax.set_ylabel("Frequency", fontsize = 12)
ax.legend()
plt.tight_layout()
plt.show()

# ** Chronic Diseases **

# use a clean and professional style
plt.style.use("seaborn-v0_8")
# Get value counts
disease_counts = df["ChronicDiseases"].value_counts()
labels = ["Non-Chronic","Chronic"]

# Create the plot
fig, ax = plt.subplots(figsize = (8,6))
wedges, texts, autotexts = ax.pie(
    x = disease_counts,
    labels = labels,
    colors = ["crimson","firebrick"],
    shadow = True,
    explode = (0,0.1),
    autopct = "%1.1f%%",
    startangle = 140,
    textprops = dict(color = "white",fontsize = 14)
)

# Beautify
ax.set_title("Distribution of Chronic Dieseases", fontsize = 14)
plt.setp(autotexts, weight = "bold")
plt.tight_layout()
plt.show()


plt.style.use("classic")
# Create the plot
fig, ax = plt.subplots(figsize = (8,6))
sns.countplot(x = "FrequentFlyer", data = df, palette = "crest", ax = ax)

# Beautify
ax.set_title("Frequent Flyer Status Count", fontsize = 14)
ax.set_xlabel("Frequent Flyer", fontsize = 12)
ax.set_ylabel("Count", fontsize = 12)
ax.bar_label(ax.containers[0], label_type = "edge", fontsize = 10)
plt.xticks(fontsize = 11)
plt.yticks(fontsize = 11)
plt.tight_layout()
plt.show()


# Pie chart values and labels
values = df["TravelInsurance"].value_counts()
labels = ["Don't have Travel Insurance", "Have Travel Insurance"]
# Create pie chart
fig, ax = plt.subplots(figsize = (8,6))
ax.pie(
    x = values,
    labels = labels,
    colors = ["darkorange","orange"],
    autopct = "%1.1f%%", # show percentages
    explode = (0,0.07), # Slight pop-out for second slice
    shadow = True,
    startangle = 90, # Start angle for better orientation
    wedgeprops = {"edgecolor":"black"} # Border for better readability
)
# Title and Styling
ax.set_title("Travel Insurance Distribution", fontsize = 14)
ax.axis("equal") # Equal aspect ratio ensure it's a perfect circle
plt.tight_layout()
plt.show()



# ** FEATURE ENGINEERING **
# The Feature Engineering - converts categorical data into numerical data, so that ML algorithm can understand it.
# Yes : 1, No : 0
df['FrequentFlyer'] = df['FrequentFlyer'].map({'Yes':1, 'No':0})
df['EverTravelledAbroad'] = df['EverTravelledAbroad'].map({'Yes':1, 'No':0})

# Government Sector : 1, Private Sector/ Self Employed : 0
df["Employment Type"] = df["Employment Type"].map({"Government Sector": 1, "Private Sector/Self Employed": 0})
# Having a look at the dataset after the numerical transformation
print(df.head())

# X data
X = df.drop("TravelInsurance", axis = 1)
# x.head()
y = df["TravelInsurance"]
# y.head()


# ** MODEL TRAINING **
# Splitting the data into X train, X test and y train, y test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
print("Length of X Train & Test: \n",len(X_train), len(X_test))

# Ensembling Technique
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X_train, y_train)

RandomForestClassifierScore = rf.score(X_test, y_test)
print(RandomForestClassifierScore)
print("Accuracy obtained by RandomForestClassifier model: ", RandomForestClassifierScore*100)

# ** Validation Tests **
from sklearn.model_selection import GridSearchCV
param_grid = {
    'bootstrap': [True],
    'max_depth' : [80,90,100,110,120],
    'max_features' : [2,3],
    'min_samples_leaf' : [3,4,5],
    'min_samples_split' : [8,10,12],
    'criterion' : ['gini','entropy'],
    'n_estimators' : [100,200,300,1000]
}
grid_search_rf = GridSearchCV(estimator = rf, param_grid = param_grid, cv = 3, n_jobs = -1, verbose = 2)
grid_search_rf.fit(X_train, y_train)
print(grid_search_rf.best_params_)
print(grid_search_rf.best_score_)
grid_search_rf_predict = grid_search_rf.predict(X_test)

from sklearn.metrics import classification_report
print(classification_report(y_test, grid_search_rf_predict))


