from pathlib import Path
import json, joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"customers.csv"
NUM=["tenure","monthly_charges","total_charges","support_calls"]
CAT=["contract","internet_service","payment_method","streaming","paperless_billing"]
FEATURES=NUM+CAT

def build_preprocessor():
    numeric=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric",numeric,NUM),("categorical",categorical,CAT)])

def main():
    if not DATA.exists():
        from generate_dataset import make_dataset
        make_dataset().to_csv(DATA,index=False)
    df=pd.read_csv(DATA)
    X=df[FEATURES]; y=df["label_churn"].astype(int)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    candidates={
        "Logistic Regression":LogisticRegression(max_iter=1000,class_weight="balanced"),
        "Random Forest":RandomForestClassifier(n_estimators=220,max_depth=10,class_weight="balanced",random_state=42),
        "Gradient Boosting":GradientBoostingClassifier(random_state=42),
    }
    results={}; best=None; best_score=-1
    for name,est in candidates.items():
        pipeline=Pipeline([("preprocess",build_preprocessor()),("model",est)])
        pipeline.fit(X_train,y_train)
        pred=pipeline.predict(X_test)
        proba=pipeline.predict_proba(X_test)[:,1]
        metrics={
            "accuracy":float(accuracy_score(y_test,pred)),
            "precision":float(precision_score(y_test,pred,zero_division=0)),
            "recall":float(recall_score(y_test,pred,zero_division=0)),
            "f1":float(f1_score(y_test,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y_test,proba))
        }
        results[name]=metrics
        if metrics["f1"]>best_score:
            best,best_score=(name,pipeline),metrics["f1"]
    best_name,best_pipeline=best
    (ROOT/"models").mkdir(exist_ok=True); (ROOT/"reports").mkdir(exist_ok=True)
    joblib.dump({"pipeline":best_pipeline,"model_name":best_name,"features":FEATURES},ROOT/"models"/"churn_model.joblib")
    (ROOT/"reports"/"model_metrics.json").write_text(json.dumps({"best_model":best_name,"models":results},indent=2))
    best_pred=best_pipeline.predict(X_test)
    cm=confusion_matrix(y_test,best_pred)
    fig,ax=plt.subplots(figsize=(5,4))
    ax.imshow(cm)
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks([0,1],["Retained","Churn"]); ax.set_yticks([0,1],["Retained","Churn"])
    for (i,j),v in __import__("numpy").ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(ROOT/"reports"/"confusion_matrix.png",dpi=150); plt.close(fig)
    # Tree-based feature importance; transformed feature names from pipeline preprocessor
    try:
        tree_model=best_pipeline.named_steps["model"]
        if hasattr(tree_model,"feature_importances_"):
            names=best_pipeline.named_steps["preprocess"].get_feature_names_out()
            imp=pd.Series(tree_model.feature_importances_,index=names).sort_values().tail(15)
            fig,ax=plt.subplots(figsize=(8,5)); imp.plot(kind="barh",ax=ax)
            ax.set_title("Top Feature Importances"); fig.tight_layout()
            fig.savefig(ROOT/"reports"/"feature_importance.png",dpi=150); plt.close(fig)
    except Exception as e:
        print("Feature importance plot skipped:",e)
    print(json.dumps({"best_model":best_name,"metrics":results},indent=2))
if __name__=="__main__": main()
