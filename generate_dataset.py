from pathlib import Path
import numpy as np
import pandas as pd

def make_dataset(n=3000, seed=42):
    rng=np.random.default_rng(seed)
    tenure=rng.integers(0,73,n)
    monthly=rng.normal(68,22,n).clip(18,130).round(2)
    contract=rng.choice(["Month-to-month","One year","Two year"],n,p=[.55,.25,.20])
    internet=rng.choice(["DSL","Fiber optic","No"],n,p=[.38,.48,.14])
    payment=rng.choice(["Electronic check","Credit card","Bank transfer","Mailed check"],n,p=[.36,.22,.24,.18])
    support=rng.poisson(1.2,n).clip(0,8)
    streaming=rng.choice(["Yes","No"],n,p=[.52,.48])
    paperless=rng.choice(["Yes","No"],n,p=[.68,.32])
    total=(tenure*monthly*rng.uniform(.85,1.12,n)).round(2)
    # Synthetic probability model: deliberate patterns to create a learnable demo target
    logit=-1.25 + (contract=="Month-to-month")*1.0 + (contract=="Two year")*(-1.1)
    logit += (tenure<12)*.7 + (tenure>48)*(-.45)
    logit += (monthly>85)*.4 + support*.28
    logit += (payment=="Electronic check")*.45 + (internet=="Fiber optic")*.18
    logit += (paperless=="Yes")*.10
    p=1/(1+np.exp(-logit))
    churn=rng.binomial(1,p)
    return pd.DataFrame({
        "tenure":tenure,"monthly_charges":monthly,"total_charges":total,
        "contract":contract,"internet_service":internet,"payment_method":payment,
        "support_calls":support,"streaming":streaming,"paperless_billing":paperless,
        "label_churn":churn
    })
if __name__=="__main__":
    output=Path(__file__).resolve().parents[1]/"data"/"customers.csv"
    output.parent.mkdir(exist_ok=True)
    df=make_dataset()
    df.to_csv(output,index=False)
    print(f"Wrote {len(df)} synthetic customers to {output}")
