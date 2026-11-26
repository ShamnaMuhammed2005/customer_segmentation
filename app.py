import numpy as np
import pandas as pd
import streamlit as st 
import pickle

from sklearn.pipeline import Pipeline

with open ('standard_scaler.pkl','rb') as file:
  scaler=pickle.load(file)
with open('kmeans_model.pkl','rb') as file:
  kmeans=pickle.load(file)



features=["Annual Income (k$)" , "Spending Score (1-100)"]
def pred_cluster(Annual_income,Spending_score):
  customers=pd.DataFrame([[Annual_income,Spending_score]],columns=features)
  scaled=scaler.transform(customers)
  return int(kmeans.predict(scaled)[0])
st.title('Mall Customer Segmentation')

Annual_income= st.number_input("Annual Income (k$)",min_value=0.0,max_value=None,value=15.0,step=None,format=None,key=None,help=None,
                               on_change="rerun",args=None,kwargs=None,placeholder=None,disabled=False,required=False,label_visibility="visible"
                               ,icon=None, width="stretch", bind=None, persist_state=None)
Spending_score=st.number_input("Spending Score (1-100)",min_value=0.0,max_value=None,value=39.0,step=None,format=None,key=None,help=None,
                               on_change="rerun",args=None,kwargs=None,placeholder=None,disabled=False,required=False,label_visibility="visible"
                               ,icon=None, width="stretch", bind=None, persist_state=None)

if st.button("Predict Cluster"):
  cluster = pred_cluster(Annual_income, Spending_score)
  st.markdown(f"This customer belongs to **Cluster {cluster}**")