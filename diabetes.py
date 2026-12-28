import pandas as pd
import numpy as np
import h2o
from h2o.automl import H2OAutoML

h2o.init()   # ihtiyacına göre artır/düşür

# ---------------------------------------------------------------
# 2) Veriyi yükle
# ---------------------------------------------------------------
hf = h2o.import_file(r"C:\Users\vilda\Downloads\dataset_37_diabetes.arff")
hf["class"] = hf["class"].asfactor()

target = "class"

# ---------------------------------------------------------------
# 3) Kolon adlarını belirle (son kolon label)
# ---------------------------------------------------------------
feature_cols = list(hf.columns[:-1])
label_col = hf.columns[-1]
print(f"\nHedef sütun: '{label_col}'")
print(f"Özellikler ({len(feature_cols)}): {feature_cols}")

# ---------------------------------------------------------------
# 4) Temizlik: 0 değerlerini eksiklik olarak işaretle
#    Glucose, BP, SkinThickness, Insulin, BMI alanlarında 0 = 'veri yok'
# ---------------------------------------------------------------
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for c in zero_as_missing:
    if c in feature_cols:
        n_zero = int((hf[c] == 0).sum())
        hf[c] = hf[c].transform(lambda x: np.where(x == 0, np.nan, x))
        print(f"{c}: {n_zero} adet 0 -> NaN")

# ---------------------------------------------------------------
# 5) Train/Test %80/%20
# ---------------------------------------------------------------
split = hf.split_frame(ratios=[0.8], seed=42)
train, test = split[0], split[1]
print(f"Eğitim: {len(train)}, Test: {len(test)}")

# ---------------------------------------------------------------
# 6) AutoML
#    İkili sınıflama + hafif dengesiz sınıf -> 'auc' metrik ile sırala
# ---------------------------------------------------------------
aml = H2OAutoML(
    max_runtime_secs=1800,      # ~30 dk; küçük veriyle erken biter
    sort_metric="auc",          # dengesiz sınıflarda accuracy yerine AUC daha dürüst
)
aml.train(x=feature_cols, y=label_col, training_frame=train)

# ---------------------------------------------------------------
# 7) Sonuçlar
# ---------------------------------------------------------------
lb=aml.get_leaderboard()
lb = lb.as_data_frame()

best_model = aml.get_best_model()



# Test setinde performans
perf = best_model.model_performance()
print("\nTest performansı:")
print(perf)

print("\nKarışıklık matrisi:")
print(perf.confusion_matrix())

# Tahmin örneği
preds = best_model.predict(test[feature_cols])
sample = test[feature_cols + [label_col]].cbind(preds["predict"]).head(10).as_data_frame()
print("\nTahmin örneği:")
print(sample)

# Modeli kaydetmek istersen:
# best_model.download_model_json(path="pima_best_model.json")

# **************************************************************************
model_id0 = "DeepLearning_grid_3_AutoML_2_20261006_152750_model_7" 
model_id1 = "StackedEnsemble_AllModels_2_AutoML_2_20261006_152750" 
model_id2 = "GLM_1_AutoML_2_20261006_152750" 
model_id3 = "GBM_3_AutoML_2_20261006_152750" 
model_id4 = "XRT_1_AutoML_2_20261006_152750" 
model_id5 = "DRF_1_AutoML_2_20261006_152750" 

mdl = h2o.get_model(model_id5)
perf = mdl.model_performance()

print("\nKarışıklık matrisi:")
print(perf.confusion_matrix())

print(" **************************************************************************")


import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

preds = best_model.predict(test[feature_cols]).as_data_frame()
prob_pos = preds["tested_positive"].values

# Factor -> 0/1
levels = test[label_col].levels()
pos_idx = levels.index("tested_positive")
y_true = (test[label_col].as_data_frame().values == levels[pos_idx]).astype(int).values

fpr, tpr, _ = roc_curve(y_true, prob_pos)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test Set)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.show()
