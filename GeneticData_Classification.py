import pandas
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt



# ===================================
# First Part: Dataset Analysis
# ===================================
"""
Dataset URL: https://archive.ics.uci.edu/dataset/67/molecular+biology+promoter+gene+sequences
"""

# Load the dataset
# The dataset is in CSV format
columns = ["Class", "id", "Sequence"]
data = pandas.read_csv("Data/promoters.data", names = columns)


print("Description: ") 
print(data.describe())
print("______________________________________________________________________________")      

print("Data Shape")
print(data.shape)
print("______________________________________________________________________________")



# ==================================
# Second Part: Data Preprocessing   
# ==================================

# Save the classes in a variable from the csv file
classes = data.loc[:,"Class"]
print("Classes: ")
print(classes.unique())


# save the DNA sequesce in a list
sequences = list(data.loc[: , "Sequence"])
dataset = {}

    
# loop through sequences and split into individual nucleotides
# a, c, g, t
# a = adenine, c = cytosine, g = guanine, t = thymine
i = 0
for seq in sequences:

    # split into nucleotides
    nucleotides = list(seq)
    # print("nitr_bases: ", nucleotides)
    
    # remove tab characters
    nucleotides = [x for x in nucleotides if x != '\t']
    # print("nitr_bases: ", nucleotides)  
    # print()
    # append class assignment
    nucleotides.append(classes[i])

    # add to dataset
    dataset[i] = nucleotides 

    i += 1 # i = i+1


# turn dataset into pandas DataFrame
dframe = pandas.DataFrame(dataset)

# print the dataframe using tabulate packages in a tab-separated format
print("DataFrame: ")

dframe = dframe.transpose()

dframe.rename(columns = {57 : "Class"}, inplace = True)

print(dframe)

# We need to convert the DNA sequences into numerical values for classification
# with get_dummies function:
# Each variable is converted in as many 0/1 variables as there are different values. 
# Columns in the output are each named after a value; if the input is a DataFrame, the name of the original variable is prepended to the value.
# For example:  
# nitrogenous bases: 0_a, 0_c, 0_g, 0_t, ... 57_a, 57_c,  57_g,  57_t and Classes: Class_+, Class_-

numerical_dframe = pandas.get_dummies(dframe)
numerical_dframe = numerical_dframe.drop(columns=['Class_-']) # drop the class - column (not needed)
numerical_dframe = numerical_dframe.rename(columns = {'Class_+' : 'Class'}) # rename the class + column to Class for more clarity

print("Numerical DataFrame: ")
print(numerical_dframe)

# Prepare data for modeling
x = numerical_dframe.drop('Class', axis=1)
y = numerical_dframe['Class']
# Split the data into training and testing sets
# 70% training and 30% testing
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# Decision Tree Classifier
print("\n" + "="*50)
print("DECISION TREE CLASSIFIER")
print("="*50)
dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)
y_pred_dt = dt_classifier.predict(X_test)


# Evaluate the model
print("\nDecision Tree Performance:")
accuracy = accuracy_score(y_test, y_pred_dt)
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))






# k-NN Classifier
print("\n" + "-"*50)
print("k-NEAREST NEIGHBORS CLASSIFIER")
print("-"*50)

# Scale data for k-NN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Find optimal k
k_values = range(1, 20)
accuracies = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, y_pred))

print("k-NN Accuracies for different k values:")
print(accuracies)

best_k = k_values[np.argmax(accuracies)]
print(f"\nOptimal k value: {best_k}")

# Train with best k
best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(X_train_scaled, y_train)
y_pred_knn = best_knn.predict(X_test_scaled)

print("\nk-NN Performance (k={}):".format(best_k))
print(f"Accuracy: {accuracy_score(y_test, y_pred_knn):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))

# Cross-validation comparison
print("\n" + "-"*50)
print("CROSS-VALIDATION COMPARISON")
print("-"*50)
dt_scores = cross_val_score(dt_classifier, x, y, cv=5)
knn_scores = cross_val_score(best_knn, x, y, cv=5)

print("\nDecision Tree CV Scores:", dt_scores)
print(f"Mean Accuracy: {dt_scores.mean():.4f} (~{dt_scores.std():.4f})")

print("\nk-NN CV Scores:", knn_scores)
print(f"Mean Accuracy: {knn_scores.mean():.4f} (~{knn_scores.std():.4f})")

# k-Means Clustering
print("\n" + "="*50)
print("k-MEANS CLUSTERING")
print("="*50)


#needs testing
# Standardize the entire dataset (x) for Unsupervised Learning
scaler_full = StandardScaler()
X_scaled = scaler_full.fit_transform(x)

# 1. Elbow Method to find the optimal number of clusters
inertias = []
cluster_range = range(1, 11)

for i in cluster_range:
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot the Elbow graph (optional for visual confirmation)
plt.figure(figsize=(8, 5))
plt.plot(cluster_range, inertias, marker='o', linestyle='--', color='b')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia (Within-cluster Sum of Squares)')
plt.grid(True)
# plt.show() # Uncomment to display the graph when running the script

# 2. Apply k-Means
# Since we are looking for the presence or absence of a promoter (+ or -), the optimal k is 2.
optimal_k = 2
kmeans_optimal = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans_optimal.fit_predict(X_scaled)

# 3. Evaluation using Adjusted Rand Index (ARI)
ari_score = adjusted_rand_score(y, cluster_labels)
print(f"\nAdjusted Rand Index (ARI) for k={optimal_k}: {ari_score:.4f}")
print("Note: Values close to 1.0 indicate perfect alignment of clusters with true classes.")

