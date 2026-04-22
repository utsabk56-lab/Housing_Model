import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"
INPUT_FILE = "input.csv"
OUTPUT_FILE = "output.csv"


def build_pipeline(num_attribs, cat_attribs):
    # Numerical pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ])

    return full_pipeline


if not os.path.exists(MODEL_FILE):

    # Load data
    housing = pd.read_csv("housing.csv")

    # Create income category for stratification
    housing['income_cat'] = pd.cut(
        housing['median_income'],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    # Stratified split
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        strat_train_set = housing.loc[train_index].drop('income_cat', axis=1)
        strat_test_set = housing.loc[test_index].drop('income_cat', axis=1)

    # Save test set for inference
    strat_test_set.to_csv(INPUT_FILE, index=False)

    # Separate features and labels
    housing_labels = strat_train_set['median_house_value'].copy()
    housing_features = strat_train_set.drop('median_house_value', axis=1)

    # Attribute lists
    num_attribs = housing_features.drop('ocean_proximity', axis=1).columns.tolist()
    cat_attribs = ['ocean_proximity']

    # Build pipeline
    pipeline = build_pipeline(num_attribs, cat_attribs)

    housing_prepared = pipeline.fit_transform(housing_features)

    # Train model
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Save model & pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("✅ MODEL TRAINED SUCCESSFULLY")

else:
    # Inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv(INPUT_FILE)

    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)

    input_data['median_house_value'] = predictions

    input_data.to_csv(OUTPUT_FILE, index=False)

    print("✅ INFERENCE COMPLETE")




