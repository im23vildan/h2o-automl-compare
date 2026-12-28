from sklearn.datasets import fetch_california_housing
import h2o
from h2o.automl import H2OAutoML
import pandas as pd

housing = fetch_california_housing()


df = pd.DataFrame(data=housing.data, columns=housing.feature_names)
df["target"] = housing.target   # MedHouseVal, sürekli sayısal değer

print(df.head())
print(f"Satır: {len(df)}, Sütun: {df.shape[1]}")


h2o.init()
h2o_df = h2o.H2OFrame(df)

target = "target"
X = [c for c in h2o_df.columns if c != target]

aml = H2OAutoML(max_runtime_secs=1800 ,sort_metric = "rmse",
                include_algos = ["GLM", "DeepLearning", "DRF","GBM",
                                 "StackedEnsemble"], seed=42,
                keep_cross_validation_predictions= True)

aml.train(x=X, y=target, training_frame=h2o_df)

lb = aml.get_leaderboard()
print(lb.as_data_frame().head(100))
for l in lb:
     print(l)
     
     
lb_df = lb.as_data_frame()

model_id = "GBM_grid_1_AutoML_3_20261003_190635_model_68"  # kendi id'ni yaz
mdl = h2o.get_model(model_id)
print(mdl.summary())
