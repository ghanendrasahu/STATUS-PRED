import pandas as pd
import numpy as np

N = 10000 
np.random.seed(42)

def generate_final_dataset(n):
    age = np.random.randint(0, 85, n)
    edyrs = np.where(age < 6, 0, np.clip(age - 6, 0, 18))
    EDATTAIN = np.where(edyrs <= 6, 1, np.where(edyrs <= 12, 2, 3))
    
    # Strictly link income to education
    # Level 1: ~$20k, Level 2: ~$45k, Level 3: ~$90k
    income_base = np.where(EDATTAIN == 3, 80000, np.where(EDATTAIN == 2, 40000, 15000))
    hitotal = income_base + np.random.normal(5000, 2000, n)
    
    # Wealth Score (hv271) - Make it 90% driven by Income
    hv271 = (hitotal * 0.9) + np.random.normal(0, 1000, n)
    hv270 = pd.qcut(hv271, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    df = pd.DataFrame({
        'age': age, 'hitotal': hitotal.round(2), 'hv271': hv271.round(2), 
        'hv270': hv270, 'EDATTAIN': EDATTAIN, 'edyrs': edyrs,
        'sex': np.random.choice([1, 2], n), 'marital': np.where(age < 18, 0, 1),
        'emp': np.where(age < 15, 0, 1), 'health_c': np.random.randint(1, 5, n),
        'v155': np.where(age > 10, 1, 0)
    })
    return df

df = generate_final_dataset(N)
df.to_csv("comprehensive_data.csv", index=False)
print("--- SUCCESS: High-Precision Data Generated ---")