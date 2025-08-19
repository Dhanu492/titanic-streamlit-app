import streamlit as st
import pandas as pd
import pickle

model = pickle.load(open('model.pkl', 'rb'))

st.title("🚢 Titanic Survival Prediction App")

# Input fields
Pclass = st.selectbox("Passenger Class", [1, 2, 3])
Age = st.slider("Age", 0, 80, 30)
SibSp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
Parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
Fare = st.number_input("Fare", 0.0, 500.0, 50.0)
Sex_male = st.radio("Gender", ["Male", "Female"]) == "Male"
Embarked_Q = st.checkbox("Embarked from Queenstown")
Embarked_S = st.checkbox("Embarked from Southampton")

# Prediction
input_data = pd.DataFrame({
    'Pclass': [Pclass],
    'Age': [Age],
    'SibSp': [SibSp],
    'Parch': [Parch],
    'Fare': [Fare],
    'Sex_male': [int(Sex_male)],
    'Embarked_Q': [int(Embarked_Q)],
    'Embarked_S': [int(Embarked_S)]
})

prediction = model.predict(input_data)[0]
st.write("Prediction:", "✅ Survived" if prediction == 1 else "❌ Did Not Survive")
