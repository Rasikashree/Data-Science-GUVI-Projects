"""
Project: RFM Cohort Analysis
Means - To analysis trends, patterns and relationship

Cohort Analysis (Retention over User & Product Lifetime)
A cohort is a group of subjects who share a defining characteristic.
We can observe how a cohort behaves across time and compare it to other cohorts.
Cohorts are used in medicine, psychology. econometrics, ecology and many other
areas to perform a cross-section (compare difference across subjects) at intervals
through time.
**Types of cohorts: **
-> Time Cohorts are customers who signed up for a product or service during a particular
time frame. Analyzing these cohorts shows the customers' behavior depending on the time
they started using the company's products or services. The time may be monthly or quarterly even daily.
-> Behaovior cohorts are customers who purchased a product or subscribed to a service in the past.
It groups customers by the type of product or service they signed up. Customers who signed up for
basic level services might have different needs than those who signed up for advanced services.
Understaning the needs of the various cohorts can help a company design custom-made services or products for particular segments.
-> Size cohorts refer to the various sizes of customers who purchase company's products or services.
This categorization can be based on the amount of spending in some periodic time after acquisition or
the product type that the customer spent most of their order amount in some period of time.
"""

# ** Dataset Exploration **
"""
df.head(), df.tail(), df.shape and df.info()
"""

# ** Data Cleaning **
import numpy as np # linear algebra
import pandas as pd # data processing, csv file
import datetime as dt
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_excel('./Online Retail.xlsx')
print("First 5 rows: \n",df.head(5))
print("Dataset info: \n", df.info())
# Check and Clean Missing Data
print("Check and Clean Missing Data: \n", df.isnull().sum())

df = df.dropna(subset = ['CustomerID'])
# df.isnull().sum().sum()

# Check and Clean Duplicates Data
print("Check and Clean Duplicates Data: \n", df.duplicated().sum())
df = df.drop_duplicates()
# df.duplicated().sum()
print("Describe: \n",df.describe())

df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
print("Describe: \n",df.describe())
# print("Shape: \n",df.shape())

"""
Let's make cohort analysis:

For cohort analysis, there are a few labels that we have to create:
-> Invoice period: A string representation of the year and month of 
a single transaction/invoice.
-> Cohort group: A string representation of the the year and month of
a customer's first purchase. This label is common across all invoices for a particular customer.
-> Cohort period/Cohort Index: A integer representation a customer's 
stage in its "lifetime". The number represents the number of months passed since the first purchase.
"""

def get_month(x): return dt.datetime(x.year, x.month, 1)
df['InvoiceMonth'] = df['InvoiceDate'].apply(get_month)
grouping = df.groupby('CustomerID')['InvoiceMonth']
df['CohortMonth'] = grouping.transform('min')
print(df.tail())

def get_month_int(dframe, column):
    year = dframe[column].dt.year
    month = dframe[column].dt.month
    day = dframe[column].dt.day
    return year, month, day

invoice_year, invoice_month, _ = get_month_int(df, 'InvoiceMonth')

cohort_year, cohort_month, _ = get_month_int(df, 'CohortMonth')

year_diff = invoice_year - cohort_year
month_diff = invoice_month - cohort_month

df['CohortIndex'] = year_diff * 12 + month_diff + 1

print(df.tail())

# Count Monthly active customers from each cohort
grouping = df.groupby(['CohortMonth', 'CohortIndex'])
cohort_data = grouping['CustomerID'].apply(pd.Series.nunique)
cohort_data = cohort_data.reset_index()
cohort_counts = cohort_data.pivot(
    index='CohortMonth',
    columns='CohortIndex',
    values='CustomerID'
)

print(cohort_counts)

# Retention Table
cohort_size = cohort_counts.iloc[:, 0]
retention = cohort_counts.divide(cohort_size, axis=0)
print("Retention Percentage:\n", retention.round(3) * 100)

# Data Visualization
plt.figure(figsize=(15, 8))
plt.title('Retention Rates')
sns.heatmap(data=retention, annot=True, fmt='.0%', vmin=0.0, vmax=0.5, cmap="BuPu_r")
plt.show()

# Average quantity for each cohort
grouping = df.groupby(['CohortMonth','CohortIndex'])
cohort_data = grouping['Quantity'].mean()
cohort_data = cohort_data.reset_index()
average_quantity = cohort_data.pivot(index = 'CohortMonth', columns = 'CohortIndex', values = 'Quantity')
average_quantity.round(1)
average_quantity.index = average_quantity.index.date

# Build the heatmap
plt.figure(figsize=(15, 8))
plt.title('Average quantity for each cohort')
sns.heatmap(data = average_quantity, annot = True, vmin = 0.0, vmax = 20, cmap = "BuGn_r")
plt.show()
# ** Statistical Measurement **
# Recency, Frequency and Monetary Value Calculation
"""
The RFM values can be grouped in several ways:
1. Percentiles e.g. quantiles
2. Pareto 80/20 cut
3. Custom - based on business knowledge
We are going to implement percentile-based grouping.

Process of calculating percentiles:
1. Sort customers based on that metric
2. Break customers into a pre-defined number of groups of equal size
3. Assign a label to each group
"""

# New Total Sum Column
df['TotalSum'] = df['UnitPrice'] * df['Quantity']
# Data Preparation steps
print('Min Invoice Date:',df.InvoiceDate.dt.date.min(), 'max Invoice Date:', df.InvoiceDate.dt.date.max())
print(df.head(3))

# In the real world, we would be working with the most recent snapshot of the data of today or yesterday
snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days = 1)
print(snapshot_date)
"""
The last day of purchase in total is 09 Dec, 2011. To calculate the day periods,
Let's set one day after the last one, or
10 Dec as a snapshot_date. We will cound the diff days with snapshot_date.
"""
# Calculate RFM metrics
rfm = df.groupby(['CustomerID']).agg({'InvoiceDate': lambda x : (snapshot_date - x.max()).days, 'InvoiceNo':'count', 'TotalSum':'sum'})
# Function Lambda: it gives the number of days between hypothetical today and the last transaction
# Rename columns
rfm.rename(columns = {'InvoiceDate':'Recency','InvoiceNo':'Frequency', 'TotalSum':'MonetaryValue'}, inplace = True)
# Final RFM Values
print("Final RFM Values: \n",rfm.head())


"""
**Note That:
** > We will rate "Recency" customer who have been active more recently better than the less recent customer,
because each company wants its customers to be recent **
** > We will rate "Frequency" and "Monetary Value" higher label because we want Customer to spend more money
and visit more often (that is different order than recency). **
"""

#Building RFM segments
r_labels =range(4,0,-1)
f_labels = range(1,5)
m_labels = range(1,5)
r_quartiles = pd.qcut(rfm['Recency'], q=4, labels = r_labels)
f_quartiles = pd.qcut(rfm['Frequency'], q=4, labels = f_labels)
m_quartiles = pd.qcut(rfm['MonetaryValue'], q=4, labels = m_labels)
rfm = rfm.assign(R=r_quartiles,F=f_quartiles,M=m_quartiles)
# Build RFM Segment and RFM Score
def add_rfm(x): return str(x['R']) + str(x['F']) + str(x['M'])
rfm['RFM_Segment'] = rfm.apply(add_rfm, axis=1)
rfm['RFM_Score'] = rfm[['R', 'F', 'M']].sum(axis=1)
rfm.head()

# ** Analysing RFM Segments
# Largest RFM Segments
print("Largest RFM Segments: \n",rfm.groupby(['RFM_Segment']).size().sort_values(ascending = False)[:5])

# Summary Metrics per RFM Score
print("Summary Metrics per RFM Score: \n",rfm.groupby('RFM_Score').agg({'Recency':'mean','Frequency':'mean','MonetaryValue': ['mean','count']}).round(1))

# Use RFM Score to group customers into gold, silver and bronze segments:
def segments(df):
    if df['RFM_Score'] > 9:
        return 'Gold'
    elif (df['RFM_Score'] > 5) and (df['RFM_Score'] <= 9):
        return 'Silver'
    else:
        return 'Bronze'
rfm['General_Segment'] = rfm.apply(segments, axis = 1)
print(rfm.groupby('General_Segment').agg({'Recency':'mean','Frequency':'mean','MonetaryValue':['mean','count']}).round(1))

# ** Data Pre-Processing **
# K - Means Clustering
"""
We must check these Key k-means assumptions before we implement our Kmeans Clustering Mode
--> Symmetric distribution of variables (not skewed)
--> Variables with same average values
--> Variables with same variance
"""

rfm_rfm = rfm[['Recency','Frequency','MonetaryValue']]
print(rfm_rfm.describe())

"""
From this table, we find this problem: Mean and Variance are not Equal
Solution : Scaling variables by using a scaler from scikit-learn library
"""
# plot the distribution of RFM values
f,ax = plt.subplots (figsize=(10, 12))
plt.subplot(3, 1, 1); sns.histplot (rfm.Recency, label = 'Recency')
plt.subplot(3, 1, 2); sns.histplot(rfm.Frequency, label = 'Frequency')
plt.subplot(3, 1, 3); sns.histplot(rfm.MonetaryValue, label = 'Monetary Value')
plt.style.use('fivethirtyeight')
plt.tight_layout()
plt.show()

"""
Also, there is another Problem: UnSymmetric distribution of variables (data skewed)
Soluation:Logarithmic transformation (positive values only) will manage skewness
** We use these Sequence of structuring pre-processing steps:
1. Unskew the data - log transformation 
2. Standardize to the same average values
3. Scale to the same standard deviation
4. Store as a separate array to be used for clustering
Why the sequence matters?
Log transformation only works with positive data
Normalization forces data to have negative values and log will not work
"""
#Unskew the data with log transformation
rfm_log = rfm[['Recency', 'Frequency', 'MonetaryValue']].apply(np.log, axis = 1).round(3)
# or rfm log np.log(rfm_rfm)

# plot the distribution of RFM values
f,ax = plt.subplots (figsize=(10, 12))
plt.subplot(3, 1, 1); sns.histplot(rfm_log.Recency, label = 'Recency')
plt.subplot(3, 1, 2); sns.histplot(rfm_log.Frequency, label = 'Frequency')
plt.subplot(3, 1, 3); sns.histplot(rfm_log.MonetaryValue, label = 'Monetary Value')
plt.style.use('fivethirtyeight')
plt.tight_layout()
plt.show()


# ** K-Means Implementation **
"""
Implementation of K-Means Clustering
Key steps:
1. Data pre-processing
2. Choosing a number of clusters
3. Running k-means clustering on pre-processed data
4. Analyzing average RFM values of each cluster
"""
# 1. Data pre-processing #
# Normalizae the variables with StandardScaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(rfm_log)
# Store it separately for clustering
rfm_normalized = scaler.transform(rfm_log)

# 2. Choosing a Number of clusters
"""
Methods to define the number of clusters
--> Visual methods - elbow criterion
--> Mathematical method - silhouette coefficient
--> Experimental and interpretation

** Elbow criterion method **
--> Plot the number of clusters against within-cluster-sum-of-squared-errors (SSE) - sum of squared distances from every data points to their cluster center
--> Identify an "elbow" in the plot
--> Elbow - a point representing an "optimal" number of clusters
"""

from sklearn.cluster import KMeans
# First : Get the Best KMeans
ks = range(1,8)
inertias = []
for k in ks:
    # Create a KMeans clusters
    kc = KMeans(n_clusters = k, random_state = 1)
    kc.fit(rfm_normalized)
    inertias.append(kc.inertia_)
# Plot ks vs inertias
f, ax = plt.subplots (figsize=(15, 8))
plt.plot(ks, inertias,'-o')
plt.xlabel('Number of clusters,k')
plt.ylabel('Inertia')
plt.xticks(ks)
plt.style.use('ggplot')
plt.title('What is the Best Number for KMeans ?')
plt.show()

# Clustering
kc = KMeans(n_clusters = k, random_state = 1)
kc.fit(rfm_normalized)
# Create a cluster label column in the original DataFrame
cluster_labels = kc.labels_
# Calculate average RFM values and size for each cluster:
rfm_rfm_k3 = rfm_rfm.assign(K_Cluster = cluster_labels)
# Calculate average RFM values and size for each cluster:
rfm_rfm_k3.groupby('K_Cluster').agg({'Recency':'mean','Frequency':'mean','MonetaryValue':['mean','count']}).round(0)

"""
Snake plots to understand and compare segments
-> Market research technique to compare different segments
-> Visual representation of each segments attributes
-> Need to first normalize data (center & scale)
-> Plot each clusters average normalized values of each attribute
"""
rfm_normalized = pd.DataFrame(rfm_normalized, index = rfm_rfm.index, columns = rfm_rfm.columns)
rfm_normalized['K_Cluster'] = kc.labels_
rfm_normalized['General_Segment'] = rfm['General_Segment']
rfm_normalized.reset_index(inplace = True)
# Melt the data into a long format so RFM values and metrics names are stored in 1 column each
rfm_melt = pd.melt(rfm_normalized, id_vars = ['CustomerID','General_Segment','K_Cluster'], value_vars = ['Recency','Frequency','MonetaryValue'], var_name = 'Metric', value_name = 'Value')
print(rfm_melt.head())

"""
** Relative importance of segment attributes **
-> Useful technique to identify relative importance of each segment's attribute
-> Calculate average values of each cluster
-> Calculate average values of population
-> Calculate importance score by dividing them and subtracting 1 (ensures O is 
returned when cluster average equals population average)
** Let's try again with a heat map. Heat maps are a graphical representation of 
data where larger values were colored in darker scales and smaller values in 
lighter scales. We can compare the variance between the groups quite intuitively by colors. **
"""
# The further a ratio is from 0, the more important that attribute is for a segment relative to the total population
cluster_avg = rfm_rfm_k3.groupby(['K_Cluster']).mean()
population_avg = rfm_rfm.mean()
relative_imp = cluster_avg / population_avg - 1
print(relative_imp.round(2))

# The mean value in total
total_avg = rfm.iloc[:, 0:3].mean()
# Calculate the proportional gap with total mean
cluster_avg = rfm.groupby('General_Segment')[['Recency','Frequency','MonetaryValue']].mean().iloc[:, 0:3]
prop_rfm = cluster_avg/total_avg-1
print(prop_rfm.round(2))

# heatmap with RFM
f, (ax1, ax2) = plt.subplots (1,2, figsize=(15,5))
sns.heatmap(data=relative_imp, annot=True, fmt='.2f', cmap='Blues', ax=ax1)
ax1.set(title = "Heatmap of K-Means")
# a snake plot with K-Means
sns.heatmap(prop_rfm, cmap= 'Oranges', fmt= '.2f', annot = True, ax=ax2)
ax2.set(title = "Heatmap of RFM quantile")
plt.suptitle("Heat Map of RFM", fontsize=20) #make title fontsize subtitle
plt.show()
