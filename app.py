import streamlit as st, pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

st.set_page_config(page_title="Transaction Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ AI/ML-Based Transaction Fraud Detection")
st.caption("Educational prototype. A risk score is not proof of fraud.")
MODEL=Path("fraud_model.joblib")
up=st.sidebar.file_uploader("Upload transaction CSV",type=["csv"])
df=pd.read_csv(up) if up else pd.read_csv("sample_transactions.csv")
st.subheader("Dataset"); st.write(f"{len(df)} rows × {len(df.columns)} columns")
st.dataframe(df.head(10),use_container_width=True)
target=st.selectbox("Binary label column (0=genuine, 1=fraud)",df.columns,
                    index=list(df.columns).index("is_fraud") if "is_fraud" in df else len(df.columns)-1)

if st.button("Train / retrain models",type="primary"):
    y=pd.to_numeric(df[target],errors="coerce"); valid=y.isin([0,1]); data=df.loc[valid].copy(); y=y[valid].astype(int)
    if y.nunique()!=2 or y.value_counts().min()<2: st.error("Target must contain at least two 0s and two 1s.")
    else:
        X=data.drop(columns=[target]); nums=X.select_dtypes(include=["number","bool"]).columns.tolist()
        cats=[c for c in X if c not in nums]; transformers=[]
        if nums: transformers.append(("num",SimpleImputer(strategy="median"),nums))
        if cats: transformers.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),cats))
        prep=ColumnTransformer(transformers)
        Xa,Xb,ya,yb=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
        A=prep.fit_transform(Xa); B=prep.transform(Xb)
        try:
            k=min(5,int(ya.value_counts().min())-1)
            Afit,yfit=SMOTE(random_state=42,k_neighbors=k).fit_resample(A,ya)
            note="SMOTE applied to training data only."
        except Exception as e: Afit,yfit=A,ya; note=f"SMOTE skipped: {e}"
        model=XGBClassifier(n_estimators=220,max_depth=5,learning_rate=.05,subsample=.9,
                            colsample_bytree=.9,eval_metric="logloss",random_state=42)
        model.fit(Afit,yfit); pred=model.predict(B)
        iso=IsolationForest(random_state=42,contamination="auto").fit(A)
        st.success("Training complete."); st.write(note)
        a,b,c,d=st.columns(4)
        a.metric("Accuracy",f"{accuracy_score(yb,pred):.3f}")
        b.metric("Precision",f"{precision_score(yb,pred,zero_division=0):.3f}")
        c.metric("Recall",f"{recall_score(yb,pred,zero_division=0):.3f}")
        d.metric("F1-score",f"{f1_score(yb,pred,zero_division=0):.3f}")
        st.write("Confusion matrix (rows=actual, columns=predicted; order 0,1)")
        st.write(confusion_matrix(yb,pred)); st.code(classification_report(yb,pred,zero_division=0))
        st.write("Isolation Forest anomaly counts (0=normal, 1=anomaly):")
        st.write(pd.Series((iso.predict(B)==-1).astype(int)).value_counts().to_dict())
        joblib.dump({"prep":prep,"model":model,"iso":iso,"features":list(X.columns)},MODEL)
        st.success("Model saved as fraud_model.joblib.")

st.divider(); st.subheader("Test a transaction")
if MODEL.exists():
    bundle=joblib.load(MODEL); features=bundle["features"]
    defaults={}
    for col in features:
        if col in df.select_dtypes(include=["number","bool"]).columns: defaults[col]=float(df[col].median())
        else:
            m=df[col].mode(); defaults[col]=str(m.iloc[0]) if len(m) else ""
    with st.form("txn"):
        vals={}; cols=st.columns(2)
        for i,col in enumerate(features):
            with cols[i%2]:
                vals[col]=st.number_input(col,value=defaults[col]) if isinstance(defaults[col],(int,float)) else st.text_input(col,value=defaults[col])
        go=st.form_submit_button("Check risk")
    if go:
        row=pd.DataFrame([vals],columns=features); t=bundle["prep"].transform(row)
        score=float(bundle["model"].predict_proba(t)[0,1]); anomaly=bundle["iso"].predict(t)[0]==-1
        st.metric("Estimated fraud probability",f"{score:.1%}")
        if score>=.7: st.error("HIGH RISK — send for verification/investigation")
        elif score>=.3 or anomaly: st.warning("REVIEW — suspicious indicator detected")
        else: st.success("LOW MODEL RISK — no strong signal detected")
        st.write({"Isolation Forest anomaly":bool(anomaly)})
else: st.info("Train a model first to enable predictions.")

st.divider(); st.subheader("SHAP explanation")
if MODEL.exists() and st.button("Show SHAP global explanation"):
    try:
        import shap
        b=joblib.load(MODEL); raw=df.drop(columns=[target]).head(100); trans=b["prep"].transform(raw)
        explainer=shap.TreeExplainer(b["model"]); values=explainer.shap_values(trans)
        fig=plt.figure(); shap.summary_plot(values,trans,show=False); st.pyplot(fig,clear_figure=True)
    except Exception as e: st.warning(f"SHAP unavailable for this dataset/model: {e}")
st.caption("Use only authorized, anonymized data. This app does not connect to banks, UPI or payment gateways.")
