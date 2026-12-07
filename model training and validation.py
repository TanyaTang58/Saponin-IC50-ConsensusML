import pandas as pd 
import numpy as np
from sklearn.ensemble import RandomForestRegressor as RFR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split,KFold
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdFingerprintGenerator
import optuna
from catboost import Pool, CatBoostRegressor
from xgboost import XGBRegressor
import os
os.makedirs('./results', exist_ok=True)

csv_file = r"Data\SI-Dataset.csv"

df = pd.read_csv(csv_file, encoding='gb18030', header=None)
df.columns = df.iloc[0].astype(str).str.strip().str.replace('\ufeff', '', regex=False)
df = df.drop(0).reset_index(drop=True)
df['SMILE String'] = df['SMILE String'].str.replace(r'\r|\n', '', regex=True)
df['ln(IC50)'] = df['ln(IC50)'].astype(float)

def tranECFP(m, n, p):
    # Create the Morgan generator once with the specified parameters
    morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=m, fpSize=n)
    for i, smile in enumerate(df['SMILE String']):
        mol = Chem.MolFromSmiles(smile)
        # Generate the fingerprint using the Morgan generator
        ecfp = morgan_generator.GetFingerprint(mol)
        ecfp_binary = ecfp.ToBitString()
        df.at[i, p] = ecfp_binary
    return df

FP_CONFIGS = [
    # (radius, n_bits, column_name) -- anonymized names
    (2, 1024, 'FP_1'), (3, 1024, 'FP_2'),
    (4, 1024, 'FP_3'), (5, 1024, 'FP_4'),
    (2, 2048, 'FP_5'), (3, 2048, 'FP_6'),
    (4, 2048, 'FP_7'), (5, 2048, 'FP_8'),
]
for radius, n_bits, col in FP_CONFIGS:
    df[col] = ''
    tranECFP(radius, n_bits, col)


def splitXbinary(X,Xcol,length):
    nx=pd.DataFrame()
    for i in range(length):
        nx[f'Feature_{i+1}'] = [int(ecfp[i]) for ecfp in X[Xcol]]
    return nx

fingerprint_matrices = {}
for radius, n_bits, col in FP_CONFIGS:
    sub = df[[col]]
    fingerprint_matrices[col] = splitXbinary(sub, col, n_bits)
   
y=df["ln(IC50)"]
DEMO_SEEDS=[0, 1, 2]

def FIcalculate(DEMO_SEEDS,X,y):
    fi=[]
    for seed in DEMO_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                                random_state=seed)
        rf = RFR(random_state=seed)
        rf.fit(X_train, y_train)
        fi.append(rf.feature_importances_)
    return fi

def varmeancal(filist):
    filist = np.array(filist)
    fmean = np.mean(filist, axis=0)
    fvar = np.var(filist, axis=0)
    return fmean,fvar

#Sort by mean & var
def FIsort(fmean,fvar,length):
    ftem = np.column_stack((np.arange(length), fmean, fvar))
    fsortem = ftem[np.lexsort((fvar, -fmean))]
    for feature in fsortem[:10]:
        print("Feature Index: {}, mean: {:.6f}, var: {:.6f}".format(int(feature[0]), 
                                                                    feature[1], feature[2]))
    fsortem = fsortem[:, 0].astype(int)
    return fsortem


#Make the plot of mean & var
def pltmeanvar(var,mean,title):
    with sns.axes_style('whitegrid'):
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))
        axes[0].plot(var)
        axes[0].set_xlabel('Feature Index')
        axes[0].set_ylabel('Value')
        axes[0].set_title('Feature variance')
        axes[1].plot(mean)
        axes[1].set_xlabel('Feature Index')
        axes[1].set_ylabel('Value')
        axes[1].set_title('Feature mean')

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()


def selectfeature(fsort,X,n):
    temf= fsort[:n]
    column_names = ['Feature_' + str(feature_idx+1) for feature_idx in temf]
    fpd = X[column_names]
    return fpd

TOP_K=128
X = fingerprint_matrices['FP_1']
fi = FIcalculate(DEMO_SEEDS, X=X, y=y)
fmean, fvar = varmeancal(fi)
fsort = FIsort(fmean, fvar, X.shape[1])
X_top = selectfeature(fsort, X, TOP_K)
metrics_indicator = pd.DataFrame()

def objective_xgb(trial,X_train,y_train,seed): 

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    r2_scores = [] 
    params = {
    'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
    'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3),
    'max_depth': trial.suggest_int('max_depth', 2, 10),
    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
    'random_state': seed 
}
        
    for train_idx, cv_idx in cv.split(X_train, y_train):
        X_train_fold, X_cv_fold = X_train.iloc[train_idx, :], X_train.iloc[cv_idx, :]
        y_train_fold, y_cv_fold = y_train.values[train_idx], y_train.values[cv_idx]

        xg = XGBRegressor(**params)
        xgb_model = xg.fit(X_train_fold, y_train_fold)
        y_pred = xgb_model.predict(X_cv_fold)

        r2 = r2_score(y_cv_fold, y_pred)  
        r2_scores.append(r2)  
         
    r2_avg = np.mean(r2_scores)      
    return  r2_avg
 
for seed in DEMO_SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(X_top, y, test_size=0.2, random_state=seed)
    BEST_R2_LIST=[]
    FINAL_R2_LIST=[]
    RMSE_LIST=[]
    MAE_LIST=[]
    N_ESTIMATORS_LIST=[]
    MAX_DEPTH_LIST=[]
    LEARNING_RATE_LIST=[]
    MIN_CHILD_WEIGHT_LIST=[]
    SAMPLE_LIST=[]
    
    split = f"Split {seed+1}"
    study_xgb = optuna.create_study(direction='maximize') 
    study_xgb.optimize(lambda trial,s=seed,X_tr=X_train,y_tr=y_train: objective_xgb(trial, X_tr, y_tr, s), n_trials=1000)
    best_params=study_xgb.best_params
    BEST_R2_LIST.append(study_xgb.best_value)
    
    final_xgb = XGBRegressor(**best_params)
    final_xgb.fit(X_train,y_train)
    y_test_pred=final_xgb.predict(X_test)
    final_r2=r2_score(y_test, y_test_pred)
    rmse_list= np.sqrt(mean_squared_error(y_test, y_test_pred))
    RMSE_LIST.append(rmse_list)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    MAE_LIST.append(mae_test)
    FINAL_R2_LIST.append(final_r2)
    
    N_ESTIMATORS_LIST.append(study_xgb.best_params['n_estimators'])
    MAX_DEPTH_LIST.append(study_xgb.best_params['max_depth'])
    LEARNING_RATE_LIST.append(study_xgb.best_params['learning_rate'])
    MIN_CHILD_WEIGHT_LIST.append(study_xgb.best_params['min_child_weight'])
    SAMPLE_LIST.append(study_xgb.best_params['subsample'])
    df_params = pd.DataFrame({
    'split': [split],
    'best_r2': BEST_R2_LIST, 
    'final_r2':FINAL_R2_LIST,
    'rmse_list':RMSE_LIST,
    'mae_list':MAE_LIST,
    'n_estimators': N_ESTIMATORS_LIST,
    'max_depth': MAX_DEPTH_LIST,
    'learning_rate':LEARNING_RATE_LIST,
    'min_child_weight':MIN_CHILD_WEIGHT_LIST,
    'subsample': SAMPLE_LIST
})
    metrics_indicator = pd.concat([metrics_indicator,df_params], ignore_index=True)


def objective_rf(trial,X_train,y_train,seed):  
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    r2_scores = [] 
    params = {
    'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
    'max_depth': trial.suggest_int('max_depth', 3, 30),
    'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
    'random_state': seed  
}
        
    for train_idx, cv_idx in cv.split(X_train, y_train):
        X_train_fold, X_cv_fold = X_train.iloc[train_idx, :], X_train.iloc[cv_idx, :]
        y_train_fold, y_cv_fold = y_train.values[train_idx], y_train.values[cv_idx]

        rf = RFR(**params)
        model = rf.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_cv_fold)

        r2 = r2_score(y_cv_fold, y_pred)  
        r2_scores.append(r2)  
           
    r2_avg = np.mean(r2_scores)    
    return  r2_avg
    
for seed in DEMO_SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(X_top, y, test_size=0.2, random_state=seed)
    BEST_R2_LIST=[]
    FINAL_R2_LIST=[]
    RMSE_LIST=[]
    MAE_LIST=[]
    N_ESTIMATORS_LIST=[]
    MAX_DEPTH_LIST=[]
    MIN_SAMPLES_SPLIT_LIST=[]
    MIN_SAMPLES_LEAF_LIST=[]
    
    split = f"Split {seed+1}"
    study_rf = optuna.create_study(direction='maximize') 
    study_rf.optimize(lambda trial, s=seed, X_tr=X_train, y_tr=y_train: objective_rf(trial, X_tr, y_tr, s),n_trials=1000)
    best_params=study_rf.best_params
    BEST_R2_LIST.append(study_rf.best_value)
    
    final_rf=RFR(**best_params)
    final_rf.fit(X_train,y_train)
    y_test_pred=final_rf.predict(X_test)
    final_r2=r2_score(y_test, y_test_pred)
    rmse_list=np.sqrt(mean_squared_error(y_test, y_test_pred))
    RMSE_LIST.append(rmse_list)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    MAE_LIST.append(mae_test)
    FINAL_R2_LIST.append(final_r2)
    N_ESTIMATORS_LIST.append(study_rf.best_params['n_estimators'])
    MAX_DEPTH_LIST.append(study_rf.best_params['max_depth'])
    MIN_SAMPLES_SPLIT_LIST.append(study_rf.best_params['min_samples_split'])
    MIN_SAMPLES_LEAF_LIST.append(study_rf.best_params['min_samples_leaf'])
    df_params = pd.DataFrame({
    'split': [split],
    'best_r2': BEST_R2_LIST,  
    'final_r2':FINAL_R2_LIST,
    'rmse_list':RMSE_LIST,
    'mae_list':MAE_LIST,
    'n_estimators':N_ESTIMATORS_LIST,
    'max_depth':MAX_DEPTH_LIST,
    'min_samples_split': MIN_SAMPLES_SPLIT_LIST,
    'min_samples_leaf': MIN_SAMPLES_LEAF_LIST
})
    metrics_indicator = pd.concat([metrics_indicator,df_params], ignore_index=True)

def objective_catboost(trial,X_train,y_train,seed):
 
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    r2_scores = []  
    params = {'loss_function': 'RMSE',
              'verbose': False,
              'random_seed': seed,
              'learning_rate': trial.suggest_float("learning_rate", 1e-3, 0.3),
              'iterations': trial.suggest_int("iterations", 10, 1500),
              'depth': trial.suggest_int("depth", 2, 10),
              }
        
    for train_idx, cv_idx in cv.split(X_train, y_train):
        X_train_fold, X_cv_fold = X_train.iloc[train_idx, :], X_train.iloc[cv_idx, :]
        y_train_fold, y_cv_fold = y_train.values[train_idx], y_train.values[cv_idx]
        
        tpool = Pool(X_train_fold, y_train_fold)
        vpool = Pool(X_cv_fold, y_cv_fold)

        cat = CatBoostRegressor(**params)
        cat_model=cat.fit(tpool, eval_set=vpool)
        y_pred = cat_model.predict(X_cv_fold)

        r2 = r2_score(y_cv_fold, y_pred)  
        r2_scores.append(r2)  
        
    r2_avg = np.mean(r2_scores)     
    return  r2_avg

for seed in DEMO_SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(X_top, y, test_size=0.2, random_state=seed)
    BEST_R2_LIST=[]
    FINAL_R2_LIST=[]
    RMSE_LIST=[]
    MAE_LIST=[]
    LEARNING_RATE_LIST=[]
    ITERATIONS_LIST=[]
    DEPTH_LIST=[]
    
    split = f"Split {seed+1}"
    study_catboost = optuna.create_study(direction='maximize')
    study_catboost.optimize(
        lambda trial, s=seed, X_tr=X_train, y_tr=y_train: objective_catboost(trial, X_tr, y_tr, s),
        n_trials=1000)
    best_params=study_catboost.best_params
    BEST_R2_LIST.append(study_catboost.best_value)
    
    final_cat=CatBoostRegressor(**best_params)
    final_cat.fit(X_train,y_train)
    y_test_pred=final_cat.predict(X_test)
    final_r2=r2_score(y_test, y_test_pred)
    rmse_list=np.sqrt(mean_squared_error(y_test, y_test_pred))
    RMSE_LIST.append(rmse_list)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    MAE_LIST.append(mae_test)
    FINAL_R2_LIST.append(final_r2)
    
    LEARNING_RATE_LIST.append(study_catboost.best_params['learning_rate'])
    ITERATIONS_LIST.append(study_catboost.best_params['iterations'])
    DEPTH_LIST.append(study_catboost.best_params['depth'])
    df_params = pd.DataFrame({
    'split': [split],
    'best_r2': BEST_R2_LIST,   
    'final_r2':FINAL_R2_LIST,
    'rmse_list':RMSE_LIST,
    'mae_list':MAE_LIST,
    'learning_rate':LEARNING_RATE_LIST,
    'iterations':ITERATIONS_LIST,
    'depth': DEPTH_LIST       
})   
    metrics_indicator = pd.concat([metrics_indicator,df_params], ignore_index=True)
metrics_indicator.to_csv('./results/metrics.csv', index=False)
