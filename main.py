import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

data = pd.read_csv("car.csv")
print(data.describe())
print(data.info())

le = LabelEncoder()
for column in data.columns:
    data[column] = le.fit_transform(data[column])

"""print(data.head())"""

X = data.iloc[:,:-1]
Y = data.iloc[:,-1]

"""print("shaped x")
print(X.shape)
print("\nshaped y")
print(Y.shape)"""

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state=42)

#decision tree classifier 
#dtree = DecisionTreeClassifier()
dtree = DecisionTreeClassifier(max_depth = 4)
dtree.fit(x_train, y_train)
prediction = dtree.predict(x_test)

metrics = confusion_matrix(y_test, prediction)
plt.figure(figsize = (6,4))
sns.heatmap(metrics, annot = True)
plt.title("Confusion matrix")
plt.xlabel("Prediction")
plt.ylabel("Actual value")
plt.show()

#visualising decision tree 
plt.figure(figsize = (22,10))
plot_tree(dtree, feature_names = X.columns, class_names = [str(n)for n in dtree.classes_], fontsize = 10, rounded = True, filled = True)
plt.title("Decision tree graph")
plt.show()