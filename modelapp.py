from __future__ import absolute_import, division, print_function, unicode_literals
from IPython.display import display, HTML
import numpy as np # numpy is a library for numerical analysis
import pandas as pd # pandas is a library for data processing
import matplotlib.pyplot as plt
import seaborn as sns # seaborn is a visualisation wrapper for matplotlib
import datetime # datetime enables us to handle date and time data numerically
import random
import functools
from multiprocessing import Pool
from multiprocessing.dummy import Pool as ThreadPool
sns.set_theme(style="darkgrid") # To make visualizations more unified
from sklearn.model_selection import train_test_split

plt.style.use('classic')

number = 1

from IPython.display import clear_output
from six.moves import urllib
import tensorflow as tf
import tensorflow.compat.v2.feature_column as fc
from keras.models import Sequential
from keras.layers import Dense, Activation
import plotly_express as px 
import streamlit as st
import statistics

st.set_page_config(page_title="Financial Model", page_icon=":bar_chart:",layout="wide")

@st.cache
def get_data_csv():
    df = pd.read_csv('prices-split-adjusted.csv')
    return df

df = get_data_csv()

#DataCruching
df = df.dropna()
df = df.sample(frac = 1)
df.pop('symbol');
df.pop('date');
inhigh = st.number_input('High', min_value=1, value=5,)
inlow = st.number_input('Insert low', min_value=1, value=5,)
inopen = st.number_input('Insert open', min_value=1, value=5,)
inclose = st.number_input('Insert close', min_value=1, value=5,)
df2 = {'open': inopen, 'close': inclose, 'low': inlow, 'high' : inhigh, 'volume' : 0}
df = df.append(df2, ignore_index = True)


tf.keras.utils.normalize(df)
#assert not np.any(np.isnan(df))
x = df
y = x.pop('volume')

x_train, x_test, y_train, y_test = train_test_split(x, y)
CATEGORICAL_COLUMNS = []
NUMERIC_COLUMNS = df.columns

feature_columns = []
for feature_name in CATEGORICAL_COLUMNS:
  vocabulary = x_train[feature_name].unique()  # gets a list of all unique values from given feature column
  feature_columns.append(tf.feature_column.categorical_column_with_vocabulary_list(feature_name, vocabulary))

for feature_name in NUMERIC_COLUMNS:
  feature_columns.append(tf.feature_column.numeric_column(feature_name, dtype=tf.float32))

def make_input_fn(data_df, label_df, num_epochs=25, shuffle=True, batch_size=64):
  def input_function():  # inner function, this will be returned
    ds = tf.data.Dataset.from_tensor_slices((dict(data_df), label_df))  # create tf.data.Dataset object with data and its label
    if shuffle:
      ds = ds.shuffle(1000)  # randomize order of data
    ds = ds.batch(batch_size).repeat(num_epochs)  # split dataset into batches of 32 and repeat process for number of epochs
    return ds  # return a batch of the dataset
  return input_function  # return a function object for use

train_input_fn = make_input_fn(x_train, y_train)  # here we will call the input_function that was returned to us to get a dataset object we can feed to the model
eval_input_fn = make_input_fn(x_test, y_test, num_epochs=1, shuffle=False)

linear_est = tf.estimator.LinearRegressor(feature_columns=feature_columns)

linear_est.train(train_input_fn)  # train
result = linear_est.evaluate(eval_input_fn)
evalresult = list(linear_est.predict(eval_input_fn))




# MAINPAGE
st.title(":bar_chart: Financial Model")
st.markdown("##")



st.markdown("""---""")
st.subheader('Exporling the Dataset')
number = st.number_input(label='Which Row do you want to explore?', value=0, min_value =0, max_value =851264)
#st.write('The actual Value is ' + y_true[number])
#ndf = df.iloc[number]
#st.dataframe(ndf)


