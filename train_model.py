import pickle
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
#load dataset
iris = load_iris()
x=iris.data
y=iris.target
#split dataset
x_train,X_test,y_train.y_test=train_test_split(
   X,y,test_size=0.2, random_state=42
)
#create and train model
model = LogisticRegression(max_iter=200)
model.fit(X_train,y_train)
#evaluate model
predictions=model.predict(X_test)
accuracy=accuracy_score(y_test,predictions)
print("Model Accuracy:",accuracy)
#save model
with open("iris_model.pkl","wb")as file;
 pickle.dump(model,file)
 print("Model saved successfully!")
