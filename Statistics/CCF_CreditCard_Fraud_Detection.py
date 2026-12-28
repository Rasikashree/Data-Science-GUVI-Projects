
"""
Project: MasterCard Credit Card Fraud Detection
"""
from turtledemo.chaos import line

import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Data Exploring & Cleaning
credit_card_data = pd.read_csv("credit_card.csv")
try:
    credit_card_data = pd.read_csv("../credit_card.csv")
    print("Data loaded successfully")
except FileNotFoundError:
    print("creditcard.csv not found. Please check the file path")

print("\n Dataset summary:")
print(credit_card_data.info())
print(credit_card_data.describe())

if credit_card_data.isnull().sum().sum()>0:
    print("Missing values found! Filling with forward fill.")
    credit_card_data.ffill(inplace = True)

# Visualize class imbalance
plt.figure(figsize = (6,4))
sns.countplot(x = "Class", data = credit_card_data, palette = "Set2")
plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Transaction Class (0 = Non-Fraud, 1 = Fraud)")
plt.ylabel("Count")
plt.grid(axis = "y")
plt.tight_layout()
plt.show()

plt.figure(figsize = (20,12))
corr = credit_card_data.drop(columns = ["id"]).corr()

# Sorted correlations with respect to 'Class'
sorted_corr = corr["Class"].abs().sort_values(ascending = False)
sns.heatmap(corr[sorted_corr.index], cmap = "coolwarm", annot = False, linewidths = 0.5)
plt.title("Top Correlation Heatmap with Class")
plt.tight_layout()
plt.show()

# ** Feature Engineering **
# Drop 'Time' feature
credit_card_data.drop(["id"], axis = 1, inplace = True)
# Log-transform 'Amount' to reduce skewness
credit_card_data["LogAmount"] = np.log1p(credit_card_data["Amount"])
# Optional: Drop original 'Amount' column (we've transformed it)
credit_card_data.drop(["Amount"], axis = 1, inplace = True)

# Visualize the transformed feature
plt.figure(figsize = (6,4))
sns.histplot(credit_card_data["LogAmount"], bins = 100, kde = True)
plt.title("Distribution of Log- Transformed Amount")
plt.show()

# ** Modelling - Logistic Regression **
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("First 5 row of the dataset: \n",credit_card_data.head())
print("Last 5 row of the dataset: \n", credit_card_data.tail())
print("Distribution of legit transaction & fraudulent transactions: \n", credit_card_data["Class"].value_counts())

"""
0 --> Normal Transaction
1 --> Fraudulent Transaction 
"""
# Separating the data for analysis
legit = credit_card_data[credit_card_data.Class == 0]
fraud = credit_card_data[credit_card_data.Class == 1]
print(legit.shape)
print(fraud.shape)
print("Statistical measure of the data (legit): \n", legit.LogAmount.describe())
print("Statistical measure of the data (legit): \n", fraud.LogAmount.describe())
# Compare the values for both transactions
print("Compare the values for both transactions: ",credit_card_data.groupby("Class").mean())

"""
Under-Sampling
Build a sample dataset containing similar distribution of normal distribution of normal transactions and fraudulent transactions
Number of Fraudulent Transactions --> 492
"""
legit_sample = legit.sample(n = 492)
new_dataset = pd.concat([legit_sample, fraud], axis = 0) # Concatenating two Dataframe
print(new_dataset.head())
print(new_dataset.tail())
print(new_dataset["Class"].value_counts())
print(new_dataset.groupby("Class").mean())
# Splitting the data into features and targets
X = new_dataset.drop(columns = "Class")
Y = new_dataset["Class"]
print("X Columns: \n",X)
print("Y Columns: \n",Y)
# Split the data into training data and testing data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 2)
print(X.shape, X_train.shape, X_test.shape)

# Model Training - Logistic Regression
model = LogisticRegression()
# Training the logistic regression model with training data
model.fit(X_train, Y_train)

# Model Evaluation - Accuracy Score
# Accuracy on training data
X_train_prediction = model.predict(X_train)
train_data_accuracy = accuracy_score(X_train_prediction, Y_train)
print("Accuracy on Training data : \n",train_data_accuracy)
# Accuracy on test data
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
print("Accuracy score on Test Data : ", test_data_accuracy)


# ** Modeling - Decision Tree **

# Train Test and Split
from sklearn.model_selection import train_test_split

X = credit_card_data.drop("Class", axis = 1)
y = credit_card_data["Class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30)

# Decision Trees - it does not study the proper real pattern, it is over fit
from sklearn.tree import DecisionTreeClassifier
dtree = DecisionTreeClassifier(criterion = "entropy", random_state = 0)
dtree.fit(X_train, y_train)
# Prediction and Evaluation
predictions = dtree.predict(X_test)
print("Predictions: \n",predictions)

from sklearn.metrics import classification_report, confusion_matrix
print("Classification Report: \n",classification_report(y_test, predictions))
print("Confusion matrix: \n",confusion_matrix(y_test, predictions))

from sklearn import tree
plt.figure(figsize = (20,25))
tree.plot_tree(dtree,
               feature_names = X.columns,
               class_names = ["Class-1","Class-0"],
               rounded = True, # Rounded node edges
               filled = True, # Adds color according to class
               proportion = True)
plt.show()

# ** Modeling - KNN **
print("Transpose: ", credit_card_data.describe().transpose()) # Transpose means row to column, column to row

# Checking the number of missing values in each column
print(credit_card_data.isnull().sum())

credit_card_data.hist(figsize = (20,20))
# Standardize the variables
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(credit_card_data.drop(["Class"], axis = 1)))
y = credit_card_data.Class
print(X.head())

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30)
# Using KNN
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors = 1)
knn.fit(X_train, y_train)
pred = knn.predict(X_test)
# Predictions and Evaluations
print("Confusion Matrix: ", confusion_matrix(y_test, pred))
print("Classification Report: ", classification_report(y_test, pred))

error_rate = []
# will take some time
for i in range(1,40):
    knn = KNeighborsClassifier(n_neighbors = i)
    knn.fit(X_train, y_train)
    pred_i = knn.predict(X_test)
    error_rate.append(np.mean(pred_i != y_test))

plt.figure(figsize = (10,6))
plt.plot(range(1,40),error_rate, color = "blue", linestyle = "dashed", marker = "o", markerfacecolor = "red", markersize = 10)
plt.title("Error Rate vs. K Value")
plt.xlabel("K Value")
plt.ylabel("Error Rate")

# original k = 1
knn = KNeighborsClassifier(n_neighbors = 1)
knn.fit(X_train, y_train)
pred = knn.predict(X_test)
print("WITH k=1\n")
print(confusion_matrix(y_test, pred),"\n")
print(classification_report(y_test, pred))

from sklearn.metrics import ConfusionMatrixDisplay
conf_matrix = confusion_matrix(y_test, pred)
vis = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[True, False])
vis.plot()
plt.grid(False)
plt.show()

# ** Model Comparsion **
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)
# Adjust path if needed
# Count Plot
sns.countplot(x = "Class", data = credit_card_data)
plt.title("Fraud Vs Non-Fraud Transactions")
plt.show()

# Heatmap
plt.figure(figsize = (15,10))
sns.heatmap(credit_card_data.corr(), cmap = "coolwarm", annot = False)
plt.title("Correlation Heatmap")
plt.show()

# Features and Target
X = credit_card_data.drop("Class", axis = 1)
y = credit_card_data["Class"]
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30, random_state = 42, stratify = y)
# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model1 = LogisticRegression()
model2 = KNeighborsClassifier()
model3 = DecisionTreeClassifier()
model1.fit(X_train, y_train)
model2.fit(X_train, y_train)
model3.fit(X_train, y_train)

y_pred1 = model1.predict(X_test)
y_pred2 = model2.predict(X_test)
y_pred3 = model3.predict(X_test)

acc1 = accuracy_score(y_test, y_pred1)
prec1 = precision_score(y_test, y_pred1)
rec1 = recall_score(y_test, y_pred1)
f1_1 = f1_score(y_test, y_pred1)

acc2 = accuracy_score(y_test, y_pred2)
prec2 = precision_score(y_test, y_pred2)
rec2 = recall_score(y_test, y_pred2)
f1_2 = f1_score(y_test, y_pred2)

acc3 = accuracy_score(y_test, y_pred3)
prec3 = precision_score(y_test, y_pred3)
rec3 = recall_score(y_test, y_pred3)
f1_3 = f1_score(y_test, y_pred3)

results = pd.DataFrame({
    "Model" : ["Logistic Regression", "KNN", "Decision Tree"],
    "Accuracy": [acc1, acc2, acc3],
    "Precision": [prec1, prec2, prec3],
    "Recall": [rec1, rec2, rec3],
    "F1 Score": [f1_1, f1_2, f1_3],
})
print("Model Comparison")
print(results.sort_values(by = "F1 Score", ascending = False))


# ** Model Deployment **
from sklearn.pipeline import Pipeline
import joblib
"""
step 1: Import libraries
step 2: Load the dataset
step 3: separate features and labels
"""
# Step 4: Create a pipeline and train model
model_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("log_reg", LogisticRegression(solver = "lbfgs")),
])
model_pipeline.fit(X_train, y_train)

# Step 5: Save the pipeline to file
joblib.dump(model_pipeline, "fraud_detection_model.pkl")
print("Model saved as 'fraud_detection_model.pkl'")

# Step 6: Load the Saved Model
loaded_model = joblib.load("fraud_detection_model.pkl")


# Step 7: Make Predictions on New Data (Fixed to avoid warning)
# Take one sample from test set
sample = X_test.iloc[0:1]  # Keep it as DataFrame, not NumPy array

# Predict using loaded model
prediction = loaded_model.predict(sample)
print("Prediction (0 = Not Fraud, 1 = Fraud):", prediction[0])

# Step 8: Check Model Accuracy (Optional but good for confirmation)
accuracy = loaded_model.score(X_test, y_test)
print(f"Model accuracy on test data: {accuracy:.4f}")

# Prediction Widget
import ipywidgets as widgets
from IPython.display import display
# Refit the scaler on X_train
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

# Refit the model (on the scaled X_train)
model = LogisticRegression()
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "fraud_detection_model.pkl")

# Refit the scaler on X_train
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

# Refit the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "fraud_detection_model.pkl")

# Use only the selected 4 features
selected_features = ["Amount", "V14", "V10", "V12"]
X = credit_card_data[selected_features]
y = credit_card_data["Class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the logistic regression model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Save the model and the scaler
joblib.dump(model, "fraud_detection_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and Scaler saved for 4 features.")

from IPython.display import display
from IPython.display import clear_output

# Load model and scaler
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("scaler.pkl")

# Output widget to display results
output = widgets.Output()


# Prediction function
def predict_new_transaction(amount, v14, v10, v12):
    new_data = np.array([[amount, v14, v10, v12]])
    new_data_scaled = scaler.transform(new_data)
    prediction = model.predict(new_data_scaled)
    with output:
        clear_output()  # Clear previous output
        print("Prediction (0 = Not Fraud, 1 = Fraud):", prediction[0])


# Input widgets
amount_input = widgets.FloatText(description="Amount")
v14_input = widgets.FloatText(description="V14")
v10_input = widgets.FloatText(description="V10")
v12_input = widgets.FloatText(description="V12")

predict_button = widgets.Button(description="Predict")


def on_click(b):
    predict_new_transaction(
        amount_input.value, v14_input.value, v10_input.value, v12_input.value
    )
predict_button.on_click(on_click)

# Display everything
display(amount_input, v14_input, v10_input, v12_input, predict_button, output)


# ** Extra Model with Random Forest + SMOTE **
import matplotlib.gridspec as gridspec # to do grid of plots
# The data is stardarized, I will explore them later
#For now I will look the "normal" columns
credit_card_data[["Time","Amount","Class"]].describe()

#Lets start looking the difference by Normal and Fraud transactions
print("Distribuition of Normal(0) and Frauds(1): ")
print(credit_card_data["Class"].value_counts())

plt.figure(figsize=(7,5))
sns.countplot(credit_card_data['Class'])
plt.title("Class Count", fontsize=18)
plt.xlabel("Is fraud?", fontsize=15)
plt.ylabel("Count", fontsize=15)
plt.show()

# Time Features and Some feature engineering
timedelta = pd.to_timedelta(credit_card_data['Time'], unit='s')
credit_card_data['Time_min'] = (timedelta.dt.components.minutes).astype(int)
credit_card_data['Time_hour'] = (timedelta.dt.components.hours).astype(int)
#Exploring the distribuition by Class types throught hours and minutes
plt.figure(figsize=(12,5))
sns.histplot(credit_card_data[credit_card_data['Class'] == 0]["Time_hour"],
             color='g')
sns.histplot(credit_card_data[credit_card_data['Class'] == 1]["Time_hour"],
             color='r')
plt.title('Fraud x Normal Transactions by Hours', fontsize=17)
plt.xlim([-1,25])
plt.show()

#Exploring the distribuition by Class types throught hours and minutes
plt.figure(figsize=(12,5))
sns.histplot(credit_card_data[credit_card_data['Class'] == 0]["Time_min"], 
             color='g')
sns.histplot(credit_card_data[credit_card_data['Class'] == 1]["Time_min"], 
             color='r')
plt.title('Fraud x Normal Transactions by minutes', fontsize=17)
plt.xlim([-1,61])
plt.show()

# Looking the statistics of our Amount class frauds and normal transactions

#To clearly the data of frauds and no frauds
df_fraud = credit_card_data[credit_card_data['Class'] == 1]
df_normal = credit_card_data[credit_card_data['Class'] == 0]
print("Fraud transaction statistics")
print(df_fraud["Amount"].describe())
print("\nNormal transaction statistics")
print(df_normal["Amount"].describe())
"""

Interesting.
Using this informations I will filter the values to look for Amount by Class
I will filter the "normal" amounts by 3.000
"""
#Feature engineering to a better visualization of the values
credit_card_data['Amount_log'] = np.log(credit_card_data.Amount + 0.01)

plt.figure(figsize=(14,6))
#I will explore the Amount by Class and see the distribuition of Amount transactions
plt.subplot(121)
ax = sns.boxplot(x ="Class",y="Amount",data=credit_card_data)
ax.set_title("Class x Amount", fontsize=20)
ax.set_xlabel("Is Fraud?", fontsize=16)
ax.set_ylabel("Amount(US)", fontsize = 16)

plt.subplot(122)
ax1 = sns.boxplot(x ="Class",y="Amount_log", data=credit_card_data)
ax1.set_title("Class x Amount", fontsize=20)
ax1.set_xlabel("Is Fraud?", fontsize=16)
ax1.set_ylabel("Amount(Log)", fontsize = 16)

plt.subplots_adjust(hspace = 0.6, top = 0.8)
plt.show()

# Looking a scatter plot of the Time_min distribuition by Amount
#Looking the Amount and time distribuition of FRAUD transactions
ax = sns.lmplot(y="Amount", x="Time_min", fit_reg=False,aspect=1.8,
                data=credit_card_data, hue='Class')
plt.title("Amounts by Minutes of Frauds and Normal Transactions",fontsize=16)
plt.show()

# Looking a scatter plot of the Time_hour distribuition by Amount
ax = sns.lmplot(y="Amount", x="Time_hour", fit_reg=False,aspect=1.8,
                data=credit_card_data, hue='Class')
plt.title("Amounts by Hour of Frauds and Normal Transactions", fontsize=16)
plt.show()

# I will use boxplot to search differents distribuitions:
# - We are searching for features that diverges from normal distribuition

#Looking the V's features
columns = credit_card_data.iloc[:,1:29].columns
frauds = credit_card_data.Class == 1
normals = credit_card_data.Class == 0
grid = gridspec.GridSpec(14, 2)
plt.figure(figsize=(15,20*4))
for n, col in enumerate(credit_card_data[columns]):
    ax = plt.subplot(grid[n])
    sns.histplot(credit_card_data[col][frauds], bins = 50, color='g') #Will receive the "semi-salmon" violin
    sns.histplot(credit_card_data[col][normals], bins = 50, color='r') #Will receive the "ocean" color
    ax.set_ylabel('Density')
    ax.set_title(str(col))
    ax.set_xlabel('')
plt.show()

# Diference in time
# Feature selections
# I will select the variables where fraud class have a interesting behavior and might can help us predict
credit_card_data = credit_card_data[
    ["Time_hour", "Time_min", "V2", "V3", "V4", "V9", "V10", "V11", "V12", "V14", "V16", "V17", "V18", "V19", "V27",
     "Amount", "Class"]]

# Some Feature Engineering
credit_card_data.Amount = np.log(credit_card_data.Amount + 0.001)
#Looking the final df
credit_card_data.head()


colormap = plt.cm.Greens
plt.figure(figsize=(14,12))
sns.heatmap(credit_card_data.corr(),linewidths=0.1,vmax=1.0,
            square=True, cmap = colormap, linecolor='white', annot=True)
plt.show()

# Preprocessing
from imblearn.pipeline import make_pipeline as make_pipeline_imb # To do our transformation in a unique time
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import make_pipeline
from imblearn.metrics import classification_report_imbalanced
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, fbeta_score, confusion_matrix, precision_recall_curve, accuracy_score
X = credit_card_data.drop(["Class"], axis=1).values #Setting the X to do the split
y = credit_card_data["Class"].values # transforming the values in array
# the function that we will use to better evaluate the model
def print_results(headline, true_value, pred):
    print(headline)
    print("accuracy: {}".format(accuracy_score(true_value, pred)))
    print("precision: {}".format(precision_score(true_value, pred)))
    print("recall: {}".format(recall_score(true_value, pred)))
    print("f2: {}".format(fbeta_score(true_value, pred, beta=2)))

# splitting data into training and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=2, test_size=0.20)
classifier = RandomForestClassifier
# build model with SMOTE imblearn
smote_pipeline = make_pipeline_imb(SMOTE(random_state=4), \
                                   classifier(random_state=42))
smote_model = smote_pipeline.fit(X_train, y_train)
smote_prediction = smote_model.predict(X_test)

#Showing the diference before and after the transformation used
print("normal data distribution: {}".format(Counter(y)))
X_smote, y_smote = SMOTE().fit_sample(X, y)
print("SMOTE data distribution: {}".format(Counter(y_smote)))

# Evaluating the model SMOTE + Random Forest
print("Confusion Matrix: ")
print(confusion_matrix(y_test, smote_prediction))
print('\nSMOTE Pipeline Score {}'.format(smote_pipeline.score(X_test, y_test)))
print_results("\nSMOTE + RandomForest classification", y_test, smote_prediction)
# Compute predicted probabilities: y_pred_prob
y_pred_prob = smote_pipeline.predict_proba(X_test)[:,1]
# Generate precision recall curve values: precision, recall, thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)
# Plot ROC curve
plt.plot(precision, recall)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision Recall Curve')
plt.show()


# This ROC Curve is a overfitted curve, how can I fix this problem and get a correct
from sklearn.ensemble import RandomForestClassifier
from sklearn.cross_validation import KFold, cross_val_score
from sklearn.grid_search import GridSearchCV
#params of the model
param_grid = {"max_depth": [3,5, None],
              "n_estimators":[3,5,10],
              "max_features": [5,6,7,8]}

# Creating the classifier
model = RandomForestClassifier(max_features=3, max_depth=2 ,n_estimators=10, random_state=3, criterion='entropy', n_jobs=1, verbose=1 )
grid_search = GridSearchCV(model, param_grid=param_grid, cv=5, scoring='recall')
grid_search.fit(X_train, y_train)
print(grid_search.best_score_)
print(grid_search.best_params_)
# Running the fit
rf = RandomForestClassifier(max_depth=5, max_features = 7, n_estimators = 10)
rf.fit(X_train, y_train)
# Printing the Training Score
print("Training score data: ")
print(rf.score(X_train, y_train))
#Testing the model
#Predicting by X_test
y_pred = rf.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print_results("RF classification", y_test, y_pred)

# Feature importance plot
features = ["Time_min", 'Time_hours',"V2","V3","V4","V9","V10","V11","V12","V14","V16","V17","V18","V19","V27","Amount"]
# Credits to Gabriel Preda
# https://www.kaggle.com/gpreda/credit-card-fraud-detection-predictive-models
plt.figure(figsize = (9,5))
feat_import = pd.DataFrame({'Feature': features, 'Feature importance': rf.feature_importances_})
feat_import = feat_import.sort_values(by='Feature importance',ascending=False)

g = sns.barplot(x='Feature',y='Feature importance',data=feat_import)
g.set_xticklabels(g.get_xticklabels(),rotation=90)
g.set_title('Features importance - Random Forest',fontsize=20)
plt.show()


# ROC CURVE - Random Forest
#Predicting proba
y_pred_prob = rf.predict_proba(X_test)[:,1]

# Generate precision recall curve values: precision, recall, thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)

# Plot ROC curve
plt.plot(precision, recall)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision Recall Curve')
plt.show()
results = cross_val_score(rf,X_train, y_train, cv=10, scoring='recall')
print(results)

# Modelling Logistic Regression with Hyper Parameters
param_grid = {'C': [0.01, 0.1, 1, 10],
             'penalty':['l1', 'l2']}
logreg = LogisticRegression(random_state=2)
grid_search_lr = GridSearchCV(logreg, param_grid=param_grid, scoring='recall', cv=5)
grid_search_lr.fit(X_train, y_train)
# The best recall obtained
print(grid_search_lr.best_score_)
#Best parameter on trainning set
print(grid_search_lr.best_params_)

# The best recall obtained
print(grid_search_lr.best_score_)
#Best parameter on trainning set
print(grid_search_lr.best_params_)

# Setting the best parameters as parameters of our model
# Creating the model
logreg = LogisticRegression(C=10, penalty='l2', random_state=2)
# Fiting the model
logreg.fit(X_train, y_train)
# Printing the Training Score
print("Cross Validation of X and y Train: ")
print(cross_val_score(logreg, X_train, y_train, cv=5, scoring='recall'))
# Predicting with the best params
y_pred = logreg.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print("")
print_results("LogReg classification", y_test, y_pred)


# Precision Recall Curve of Logistic Regression

#Predicting proba
y_pred_prob = logreg.predict_proba(X_test)[:,1]
# Generate precision recall curve values: precision, recall, thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)
# Plot ROC curve
plt.plot(precision, recall)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision Recall Curve')
plt.show()
