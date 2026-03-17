Social Status Prediction & Benchmarking Project
1. Project Overview
This project uses Synthetic Data Generation and Machine Learning to identify the key drivers of social status. I simulated a population of 10,000 individuals with realistic socioeconomic variables (Age, Education, Income, Health) to see if an AI could accurately predict a person's Wealth Quintile.

2. The Data Foundation
The dataset (comprehensive_data.csv) was built using international data standards (LIS/DHS/IPUMS).

Population Size: 10,000 records.

Key Features: EDATTAIN (Education Level), hitotal (Household Income), age, and health_c.

Target Variable: hv270 (Wealth Quintile 1-5).

3. Analysis & Trends
Before building the AI, I performed an Exploratory Data Analysis (EDA) which revealed:

A strong positive correlation between education years and total income.

Distinct income "life-cycles" where earnings peak during adulthood (ages 25-60).

4. Machine Learning Model
I trained a Random Forest Classifier to predict a person's status.

Accuracy: ~64% (A high-performing benchmark for social science data).

Top Predictor: Household Income was the strongest factor, followed by Education Level.

5. Key Findings (The Benchmark)
The model successfully identifies that while income is the primary driver of wealth, education acts as the "multiplier." The Confusion Matrix shows that the AI is most accurate at identifying the "Poorest" and "Richest" classes, with more overlap occurring in the middle-income brackets.

How to use these files:
comprehensivedtaagenerate.py: Run this to rebuild the society.

analyze_data.py: Run this to generate the trend reports.

predict_status.py: Run this to train the AI and see the importance charts.