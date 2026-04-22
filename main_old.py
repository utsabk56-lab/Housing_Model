import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
# 1. Load the data
housing = pd.read_csv("housing.csv")

# 2. Creating Stratifies test set
housing['income_cat'] = pd.cut(housing['median_income'], bins = [0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis = 1)
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)

# We will work on the copy of the training data 
housing = strat_train_set.copy()

# 3. Separate features and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis = 1)


print(housing, housing_labels)

# 4. Separate numericals and categorical columns
num_attributes = housing.drop('ocean_proximity', axis = 1).columns.tolist()
cat_attributes = ['ocean_proximity']

# 5. lets make the pipeline 

# for num columns
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical pipeline
cat_pipeline = Pipeline([
    # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Construct the full Pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes),
])
 
# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)
 
# housing_prepared is now a NumPy array ready for training
print(housing_prepared)
print(housing_prepared.shape)

# 7. Train the model

#Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_pred = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels, lin_pred)
print(f"the root mean square error for linerar regression is {lin_rmse}")

#Decison Tree
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_pred = dec_reg.predict(housing_prepared)
dec_rmse = root_mean_squared_error(housing_labels, dec_pred)
print(f"the root mean square error for decision tree regression is {dec_rmse}")

#Random Forest Regressor
random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepared, housing_labels)
random_forest_pred = random_forest_reg.predict(housing_prepared)
random_forest_rmse = root_mean_squared_error(housing_labels, random_forest_pred)
print(f"the root mean square error for Random Forest Regression is {random_forest_rmse}")






