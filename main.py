import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split


# Data Exploration

#dataset loading
data = pd.read_csv("housing1.csv")
print(data)

#dataset exploration
print(data.info()) #total_bedrooms has null values

data.dropna(inplace=True) #drop nun values and saves the result in the data object
print(data.info()) #the same amount of non-null values in all different features

#make sure that all features are numerical values
data = pd.get_dummies(data, columns=['ocean_proximity'])
#split data into train and test data
#data frame without the target variabes
#median house value is the house price
x = data.drop(['median_house_value'], axis=1)
#is the target variables
y = data['median_house_value']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

#joining the train data
train_data=x_train.join(y_train)
print(train_data)

#train data histogram
print(train_data.hist(figsize=(15, 8)))

#heat map to visulize a correlation matrix
plt.figure(figsize=(15, 8))
sns.heatmap(train_data.corr(), annot=True, cmap='YlGnBu')
plt.show()

# Data Preprocessing

#log of the features to see the distribution
train_data['total_rooms']=np.log(train_data['total_rooms']+1)
train_data['total_bedrooms']=np.log(train_data['total_bedrooms']+1)
train_data['population']=np.log(train_data['population']+1)
train_data['households']=np.log(train_data['households']+1)

train_data.hist(figsize=(15, 8))

#visualize the coordinateto show how the proximity and the position influnces the pricing
plt.figure(figsize=(15, 8))
sns.scatterplot(x='longitude', y='latitude', hue='median_house_value', data=train_data, palette='coolwarm')
plt.show()

# Feature Engineering

#engineer two features that to be seem to be interesting and important
train_data['bedroom_ratio']= train_data['total_bedrooms']/ train_data['total_rooms']
train_data['household_rooms']= train_data['total_rooms']/ train_data['households']

plt.figure(figsize=(15, 8))
sns.heatmap(train_data.corr(), annot=True, cmap='YlGnBu')

# Linear Regression Model

from sklearn.linear_model import LinearRegression
x_train, y_train = train_data.drop('median_house_value', axis=1), train_data['median_house_value']
reg= LinearRegression()
reg.fit(x_train, y_train)

test_data= x_test.join(y_test)

test_data['total_rooms']=np.log(test_data['total_rooms']+1)
test_data['total_bedrooms']=np.log(test_data['total_bedrooms']+1)
test_data['population']=np.log(test_data['population']+1)
test_data['households']=np.log(test_data['households']+1)
test_data['bedroom_ratio']= test_data['total_bedrooms']/ test_data['total_rooms']
test_data['household_rooms']= test_data['total_rooms']/ test_data['households']

x_test, y_test = test_data.drop('median_house_value', axis=1), test_data['median_house_value']

reg.score(x_test, y_test)

#the accurecy of the linear regression model is 0.667 is not good, so we will try random forest regressor if it gives better accurecy
