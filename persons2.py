import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder

dataset = pd.read_csv("persons.csv")

gender_le = LabelEncoder()
bodytype_le = LabelEncoder()

dataset["gender_encoded"] = gender_le.fit_transform(dataset["Gender"])
dataset["bodytype_encoded"] = bodytype_le.fit_transform(dataset["BodyType"])

x = dataset[["Age", "gender_encoded", "bodytype_encoded", "Height"]]
y = dataset["Weight"]

model = lm.LinearRegression()
model.fit(x, y)

age = int(input("Enter age: "))
gender = input("Enter gender (as in dataset): ")
bodytype = input("Enter body type (as in dataset): ")
height = float(input("Enter height: "))


gender_encoded = gender_le.transform([gender])[0]
bodytype_encoded = bodytype_le.transform([bodytype])[0]

predicted_weight = model.predict([[age, gender_encoded, bodytype_encoded, height]])
print(f"Predicted weight: {predicted_weight[0]:.2f} kg")
