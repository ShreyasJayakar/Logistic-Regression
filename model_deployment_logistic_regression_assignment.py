#!/usr/bin/env python
# coding: utf-8

# In[13]:


import streamlit as st
import pandas as pd 
import numpy as np 
import pickle 
import warnings 
warnings.filterwarnings('ignore')


# In[14]:


model=pickle.load(open('log22.pkl','rb'))


# In[15]:


scale=pickle.load(open('std_sca1.pkl','rb'))


# In[16]:


model


# In[17]:


scale


# In[18]:


st.title('model deployment using logistic Regression')


# In[19]:


def user_input_parameters():
    Pregn=st.sidebar.number_input('enter pregnancy number')
    Glucose=st.sidebar.number_input('enter the Glucose level')
    BloodPre=st.sidebar.number_input('enter the BP')
    SkinThick=st.sidebar.number_input('enter skinthickness')
    Insulin=st.sidebar.number_input('enter the insulin numbers')
    BMI=st.sidebar.number_input('enter the BMI')
    DPF=st.sidebar.number_input('enter the DiabetesPedigreeFunction')
    Age=st.sidebar.slider('select age')

    data={'Pregnancies':Pregn,'Glucose':Glucose,'BloodPressure':BloodPre,'SkinThickness':SkinThick,'Insulin':Insulin,'BMI':BMI,'DiabetesPedigreeFunction':DPF,'Age':Age}
    features=pd.DataFrame(data,index=[0])
    features[['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']]=scale.transform( features[['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']])
    return features


# In[20]:


df=user_input_parameters()
pred=model.predict(df)
pred_prob=model.predict_proba(df)
button=st.button('predict')

if button is True:
    st.subheader('Prediction')
    st.write('No Diabetes' if pred_prob[0][1]>=0.5 else 'Diabetes')
    st.subheader('Pred_prob')
    st.write(pred_prob)


# In[21]:


df


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




