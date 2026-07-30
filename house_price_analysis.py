"""
House Price Prediction - Major Project
Dataset: Kaggle House Prices - Advanced Regression Techniques
Author: [Your Name]

This script performs:
1. Data loading & exploration
2. Data cleaning (missing values)
3. Exploratory Data Analysis (EDA) with visualizations
4. Feature engineering
5. Model building (Linear, Ridge, Lasso, Random Forest, Gradient Boosting)
6. Model evaluation & comparison
7. Feature importance analysis
"""
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer

import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

PLOTS_DIR = 'plots/'

# ============================================================
# 1. DATA LOADING
# ============================================================
print("="*60)
print("1. DATA LOADING")
print("="*60)

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(f"Training set shape: {train.shape}")
print(f"Test set shape: {test.shape}")
print(f"\nTarget variable: SalePrice")
print(train['SalePrice'].describe())

# ============================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n" + "="*60)
print("2. EXPLORATORY DATA ANALYSIS")
print("="*60)

# --- Target distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(train['SalePrice'], kde=True, ax=axes[0], color='steelblue')
axes[0].set_title('SalePrice Distribution (Original)')
axes[0].set_xlabel('Sale Price ($)')

sns.histplot(np.log1p(train['SalePrice']), kde=True, ax=axes[1], color='darkorange')
axes[1].set_title('SalePrice Distribution (Log-Transformed)')
axes[1].set_xlabel('Log(1 + Sale Price)')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '01_saleprice_distribution.png', dpi=150)
plt.close()

skewness = train['SalePrice'].skew()
print(f"SalePrice skewness: {skewness:.3f} (log-transform recommended)")

# --- Correlation heatmap (top features) ---
numeric_cols = train.select_dtypes(include=[np.number]).columns
corr = train[numeric_cols].corr()
top_corr_features = corr['SalePrice'].abs().sort_values(ascending=False).head(15).index

plt.figure(figsize=(11, 9))
sns.heatmap(train[top_corr_features].corr(), annot=True, fmt='.2f',
            cmap='RdBu_r', center=0, square=True, linewidths=0.5)
plt.title('Correlation Heatmap - Top 15 Features vs SalePrice')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '02_correlation_heatmap.png', dpi=150)
plt.close()

print("\nTop 10 features correlated with SalePrice:")
print(corr['SalePrice'].abs().sort_values(ascending=False)[1:11])

# --- Key relationships ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.scatterplot(data=train, x='GrLivArea', y='SalePrice', ax=axes[0,0], alpha=0.6, color='teal')
axes[0,0].set_title('Living Area vs Sale Price')

sns.boxplot(data=train, x='OverallQual', y='SalePrice', ax=axes[0,1], color='lightcoral')
axes[0,1].set_title('Overall Quality vs Sale Price')

sns.scatterplot(data=train, x='TotalBsmtSF', y='SalePrice', ax=axes[1,0], alpha=0.6, color='purple')
axes[1,0].set_title('Basement Area vs Sale Price')

sns.boxplot(data=train, x='GarageCars', y='SalePrice', ax=axes[1,1], color='goldenrod')
axes[1,1].set_title('Garage Capacity vs Sale Price')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '03_key_relationships.png', dpi=150)
plt.close()

# --- Neighborhood vs price ---
plt.figure(figsize=(14, 6))
order = train.groupby('Neighborhood')['SalePrice'].median().sort_values(ascending=False).index
sns.boxplot(data=train, x='Neighborhood', y='SalePrice', order=order, palette='viridis')
plt.xticks(rotation=75)
plt.title('Sale Price by Neighborhood')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '04_neighborhood_price.png', dpi=150)
plt.close()

# --- Missing data ---
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_pct = (missing / len(train) * 100).round(1)
print(f"\nColumns with missing values: {len(missing)}")
print(missing_pct.head(20))

plt.figure(figsize=(10, 8))
missing_pct.head(20).plot(kind='barh', color='crimson')
plt.xlabel('% Missing')
plt.title('Top 20 Columns by Missing Data Percentage')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(PLOTS_DIR + '05_missing_data.png', dpi=150)
plt.close()

# ============================================================
# 3. DATA CLEANING & PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("3. DATA CLEANING & PREPROCESSING")
print("="*60)

# Combine train and test for consistent preprocessing (drop target from train)
train_ids = train['Id']
test_ids = test['Id']
y = train['SalePrice'].copy()
y_log = np.log1p(y)  # log-transform target to reduce skew

train_features = train.drop(['Id', 'SalePrice'], axis=1)
test_features = test.drop(['Id'], axis=1)
all_data = pd.concat([train_features, test_features], axis=0, ignore_index=True)

print(f"Combined dataset shape: {all_data.shape}")

# --- Handle missing values based on data dictionary logic ---
# Categorical columns where NA means "None"/absence of feature
none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
             'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
             'MasVnrType']
for col in none_cols:
    all_data[col] = all_data[col].fillna('None')

# Numeric columns where NA means 0 (no such feature)
zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'BsmtFinSF1', 'BsmtFinSF2',
             'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
for col in zero_cols:
    all_data[col] = all_data[col].fillna(0)

# LotFrontage: impute by median within neighborhood
all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median()))

# Remaining categorical: fill with mode
mode_fill_cols = ['MSZoning', 'Utilities', 'Exterior1st', 'Exterior2nd',
                   'Electrical', 'KitchenQual', 'Functional', 'SaleType']
for col in mode_fill_cols:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

remaining_missing = all_data.isnull().sum()
remaining_missing = remaining_missing[remaining_missing > 0]
print(f"\nRemaining missing values after cleaning: {len(remaining_missing)}")
if len(remaining_missing) > 0:
    print(remaining_missing)
    # fill any leftovers
    for col in remaining_missing.index:
        if all_data[col].dtype == 'object':
            all_data[col] = all_data[col].fillna(all_data[col].mode()[0])
        else:
            all_data[col] = all_data[col].fillna(all_data[col].median())



defaults = {}
for col in all_data.columns:
    if pd.api.types.is_numeric_dtype(all_data[col]):
        defaults[col] = float(all_data[col].median())
    else:
        defaults[col] = all_data[col].mode()[0]
joblib.dump(defaults, 'defaults.pkl')
print("Saved defaults.pkl")

# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================
print("\n" + "="*60)
print("4. FEATURE ENGINEERING")
print("="*60)

all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
all_data['TotalBathrooms'] = (all_data['FullBath'] + 0.5 * all_data['HalfBath'] +
                               all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath'])
all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + all_data['EnclosedPorch'] +
                             all_data['3SsnPorch'] + all_data['ScreenPorch'])
all_data['HasPool'] = (all_data['PoolArea'] > 0).astype(int)
all_data['Has2ndFloor'] = (all_data['2ndFlrSF'] > 0).astype(int)
all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)
all_data['HasBasement'] = (all_data['TotalBsmtSF'] > 0).astype(int)
all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)
all_data['IsRemodeled'] = (all_data['YearBuilt'] != all_data['YearRemodAdd']).astype(int)

print("New engineered features: TotalSF, HouseAge, RemodAge, TotalBathrooms, "
      "TotalPorchSF, HasPool, Has2ndFloor, HasGarage, HasBasement, HasFireplace, IsRemodeled")

# Reduce skew in numeric features via log1p
numeric_feats = all_data.select_dtypes(include=[np.number]).columns
skewed_feats = all_data[numeric_feats].apply(lambda x: x.skew()).sort_values(ascending=False)
high_skew = skewed_feats[abs(skewed_feats) > 0.75]

joblib.dump(high_skew.index.tolist(), 'skewed_features.pkl')
print("Saved skewed_features.pkl")

print(f"\nApplying log1p transform to {len(high_skew)} highly skewed numeric features")
for feat in high_skew.index:
    all_data[feat] = np.log1p(all_data[feat])

# One-hot encode categorical variables
all_data = pd.get_dummies(all_data, drop_first=True)
print(f"\nFinal feature matrix shape after encoding: {all_data.shape}")

# Split back into train/test
X = all_data.iloc[:len(train), :]
X_test_final = all_data.iloc[len(train):, :]

# ============================================================
# 5. MODEL BUILDING
# ============================================================
print("\n" + "="*60)
print("5. MODEL BUILDING & EVALUATION")
print("="*60)

X_train, X_val, y_train, y_val = train_test_split(X, y_log, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=10),
    'Lasso Regression': Lasso(alpha=0.001, max_iter=10000),
    'Random Forest': RandomForestRegressor(n_estimators=300, max_depth=15,
                                            min_samples_split=5, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                                     learning_rate=0.05, random_state=42)
}

results = []
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_val_scaled)
        # Use a Pipeline so the scaler is fit fresh on each CV fold's training
        # portion only, rather than on the full X before splitting (which would
        # leak validation-fold statistics into the training-fold scaling).
        cv_pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
        cv_scores = cross_val_score(cv_pipeline, X, y_log, cv=kf,
                                     scoring='neg_root_mean_squared_error')
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        cv_scores = cross_val_score(model, X, y_log, cv=kf,
                                     scoring='neg_root_mean_squared_error')

    rmse = np.sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)
    cv_rmse = -cv_scores.mean()

    # Convert back to actual dollar RMSE for interpretability
    actual_preds = np.expm1(preds)
    actual_val = np.expm1(y_val)
    dollar_rmse = np.sqrt(mean_squared_error(actual_val, actual_preds))

    results.append({
        'Model': name,
        'RMSE (log)': round(rmse, 4),
        'CV RMSE (log)': round(cv_rmse, 4),
        'MAE (log)': round(mae, 4),
        'R2 Score': round(r2, 4),
        'RMSE ($)': round(dollar_rmse, 0)
    })
    print(f"\n{name}:")
    print(f"  Validation RMSE (log scale): {rmse:.4f}")
    print(f"  5-Fold CV RMSE (log scale):  {cv_rmse:.4f}")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  RMSE (actual $): ${dollar_rmse:,.0f}")

results_df = pd.DataFrame(results).sort_values('CV RMSE (log)')
print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
print(results_df.to_string(index=False))
results_df.to_csv('plots/model_comparison.csv', index=False)

# --- Model comparison chart ---
plt.figure(figsize=(10, 6))
sns.barplot(data=results_df, x='Model', y='R2 Score', palette='crest')
plt.xticks(rotation=20)
plt.title('Model Comparison - R² Score (Validation Set)')
plt.ylim(0, 1)
for i, v in enumerate(results_df['R2 Score']):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '06_model_comparison.png', dpi=150)
plt.close()

# ============================================================
# 6. FEATURE IMPORTANCE (Best model - Gradient Boosting)
# ============================================================
print("\n" + "="*60)
print("6. FEATURE IMPORTANCE ANALYSIS")
print("="*60)

best_model = models['Gradient Boosting']
importances = pd.Series(best_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 8))
top_features.sort_values().plot(kind='barh', color='seagreen')
plt.title('Top 15 Feature Importances (Gradient Boosting)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(PLOTS_DIR + '07_feature_importance.png', dpi=150)
plt.close()

print("\nTop 15 most important features:")
print(top_features)

# --- Actual vs Predicted plot for best model ---
best_preds_log = best_model.predict(X_val)
best_preds = np.expm1(best_preds_log)
actual_val = np.expm1(y_val)

plt.figure(figsize=(8, 8))
plt.scatter(actual_val, best_preds, alpha=0.5, color='darkslateblue')
plt.plot([actual_val.min(), actual_val.max()], [actual_val.min(), actual_val.max()],
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Sale Price ($)')
plt.ylabel('Predicted Sale Price ($)')
plt.title('Actual vs Predicted Sale Price (Gradient Boosting)')
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR + '08_actual_vs_predicted.png', dpi=150)
plt.close()

# ============================================================
# 7. FINAL TEST SET PREDICTIONS (Kaggle submission)
# ============================================================
print("\n" + "="*60)
print("7. GENERATING TEST SET PREDICTIONS")
print("="*60)

# Refit the best model (Gradient Boosting) on ALL available training data
# (not just the 80% split) before predicting on the untouched test set.
final_model = GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                         learning_rate=0.05, random_state=42)
final_model.fit(X, y_log)
test_preds_log = final_model.predict(X_test_final)
test_preds = np.expm1(test_preds_log)

submission = pd.DataFrame({'Id': test_ids, 'SalePrice': test_preds})
submission.to_csv('plots/submission.csv', index=False)
print(f"Test set predictions saved to 'plots/submission.csv' ({len(submission)} rows)")
print(submission.head())

print("\n" + "="*60)
print("ANALYSIS COMPLETE - All plots saved to plots directory")
print("="*60)

# Save the trained model
joblib.dump(final_model, "model.pkl")

# Save the feature names
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("\n✅ Model saved successfully!")
print("📁 model.pkl created")
print("📁 feature_columns.pkl created")
