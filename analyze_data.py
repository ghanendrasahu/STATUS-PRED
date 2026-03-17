import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the data
df = pd.read_csv("comprehensive_data.csv")

# 2. Add Age Groups for better charts
df['age_group'] = pd.cut(df['age'], bins=[0, 14, 24, 64, 100], 
                         labels=['Child (0-14)', 'Youth (15-24)', 'Adult (25-64)', 'Senior (65+)'])

# 3. Create a Multi-Plot Figure
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Chart 1: Income by Education Level (The Benchmark)
sns.barplot(ax=axes[0, 0], x='EDATTAIN', y='hitotal', data=df, palette='viridis')
axes[0, 0].set_title('Average Household Income by Education Level')
axes[0, 0].set_xlabel('Education (1:Primary, 2:Secondary, 3:Tertiary)')

# Chart 2: Wealth Quintile vs Health Status
# Shows if wealthier people (5) have better health (lower score)
sns.lineplot(ax=axes[0, 1], x='hv270', y='health_c', data=df, marker='o', color='red')
axes[0, 1].set_title('Health Status Trends by Wealth Quintile')
axes[0, 1].set_ylabel('Health Score (Lower is Better)')

# Chart 3: Literacy Rate by Age Group
literacy_rate = df.groupby('age_group')['v155'].mean() * 100
literacy_rate.plot(kind='bar', ax=axes[1, 0], color='skyblue')
axes[1, 0].set_title('Literacy Rate (%) by Life Stage')
axes[1, 0].set_ylabel('Literacy %')

# Chart 4: Correlation Heatmap
# Shows which variables move together
key_vars = ['age', 'hitotal', 'hv271', 'health_c', 'EDATTAIN', 'edyrs']
corr = df[key_vars].corr()
sns.heatmap(ax=axes[1, 1], data=corr, annot=True, cmap='coolwarm', fmt=".2f")
axes[1, 1].set_title('Correlation Heatmap: What predicts Status?')

# Save all as one report image
plt.tight_layout()
plt.savefig('analysis_report.png')
print("--- ANALYSIS COMPLETE ---")
print("Report saved as: analysis_report.png")