
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv("data/credit_risk_dataset.csv").drop_duplicates().dropna()
X=df.drop("Default",axis=1); y=df["Default"]
cat=X.select_dtypes("object").columns
num=X.columns.difference(cat)
prep=ColumnTransformer([("num",StandardScaler(),num),
("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
model=Pipeline([("prep",prep),("clf",RandomForestClassifier(n_estimators=200))])
model.fit(X,y)
joblib.dump(model,"model/loan_model.pkl")
print("Model saved")
