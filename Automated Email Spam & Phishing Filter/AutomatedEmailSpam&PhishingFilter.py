import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

data = pd.read_csv("C:/Users/Vrishabh/Downloads/spam.csv")

data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam','Spam'])

mess = data['Message']
cat = data['Category']

(mess_train,mess_test,cat_train,cat_test) = train_test_split(mess, cat, test_size=0.2)

cv =CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

#creating Model
 
model = MultinomialNB()
model.fit(features, cat_train)

# Test our model
features_test = cv.transform(mess_test)

# Prediction function
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result[0]

st.header('Spam Detection')

input_mess = st.text_input('Enter Message Here')

if st.button('Validate'):
    if input_mess.strip():
        output = predict(input_mess)
        st.write(output)
    else:
        st.warning("Please enter a message!")
