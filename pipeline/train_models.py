import numpy as np, pandas as pd, joblib, shap, matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

d = pd.read_csv('regression_dataset.csv')
drop = ['ilan_no', 'ilan_tarihi', 'mahalle', 'fiyat_tl', 'unit_tl_m2', 'kimden', 'latitude', 'longitude', 'x', 'y']
X = pd.get_dummies(d.drop(columns=drop), columns=['imar_durumu', 'tapu_durumu'], dtype=int).fillna(-1)
y = np.log(d.unit_tl_m2)                                   # train on log price
blocks = (d.x // 3000).astype(int).astype(str) + '_' + (d.y // 3000).astype(int).astype(str)  # 3 km blocks
outer = GroupKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Random Forest': (RandomForestRegressor(random_state=42, n_jobs=1),
        {'n_estimators': [300, 600], 'max_depth': [None, 8, 14], 'min_samples_leaf': [1, 2, 4], 'max_features': [.3, .5, .8]}),
    'XGBoost': (XGBRegressor(random_state=42, n_jobs=1),
        {'n_estimators': [200, 400, 700], 'max_depth': [2, 3, 4, 6], 'learning_rate': [.01, .03, .08],
         'subsample': [.7, .9], 'colsample_bytree': [.5, .8], 'min_child_weight': [1, 3, 6]}),
    'LightGBM': (LGBMRegressor(random_state=42, n_jobs=1, verbose=-1, subsample_freq=1),
        {'n_estimators': [200, 400, 700], 'num_leaves': [7, 15, 31], 'learning_rate': [.01, .03, .08],
         'min_child_samples': [5, 10, 20], 'subsample': [.7, .9], 'colsample_bytree': [.5, .8]}),
}

def search(model, grid):
    return RandomizedSearchCV(model, grid, n_iter=20, cv=GroupKFold(4), scoring='neg_mean_squared_error',
                              random_state=42, n_jobs=-1)

rows = []
for name, (model, grid) in models.items():       # nested spatial CV: tuning never sees the test block
    pred = np.zeros(len(y))
    for tr, te in outer.split(X, y, blocks):
        s = search(model, grid).fit(X.iloc[tr], y.iloc[tr], groups=blocks.iloc[tr])
        pred[te] = s.predict(X.iloc[te])
    p = np.exp(pred)
    rows.append({'model': name, 'R2': r2_score(d.unit_tl_m2, p),
                 'RMSE_TL_m2': mean_squared_error(d.unit_tl_m2, p) ** .5,
                 'R2_log': r2_score(y, pred),
                 'median_abs_pct_error': np.median(np.abs(p / d.unit_tl_m2 - 1)) * 100,
                 'within_15pct': np.mean(np.abs(p / d.unit_tl_m2 - 1) <= .15) * 100})
    print(rows[-1], flush=True)

table = pd.DataFrame(rows).sort_values('RMSE_TL_m2').round(3)
table.to_csv('model_comparison.csv', index=False)
best = table.model.iloc[0]
s = search(*models[best]).fit(X, y, groups=blocks)
joblib.dump({'model': s.best_estimator_, 'features': list(X.columns), 'name': best, 'log_target': True}, 'best_model.joblib')
print(table.to_string(index=False)); print('BEST', best, s.best_params_, 'blocks', blocks.nunique())

sv = shap.TreeExplainer(s.best_estimator_).shap_values(X)
shap.summary_plot(sv, X, show=False, max_display=15)
plt.tight_layout(); plt.savefig('shap_summary.png', dpi=200)
