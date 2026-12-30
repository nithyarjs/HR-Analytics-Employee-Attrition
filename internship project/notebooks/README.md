# HR Analytics – Predict Employee Attrition

## Project Overview
This project analyses employee data to understand factors associated with employee attrition. It uses Python, Machine Learning and Power BI to explore employee trends and present insights through an interactive dashboard.

## Objectives
- Clean and prepare employee data.
- Analyse employee attrition patterns.
- Build a Logistic Regression classification model.
- Create an interactive HR Analytics dashboard.
- Suggest strategies to support employee retention.

## Tools and Technologies
- Python 3.12
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Power BI
- Visual Studio Code

## Dataset
IBM HR Analytics Employee Attrition Dataset.

- Original records: 1,470
- Original columns: 35
- Cleaned records: 1,470
- Cleaned columns: 31
- Missing values after cleaning: 0
- Duplicate rows after cleaning: 0

## Project Workflow
1. Data collection
2. Data cleaning
3. Exploratory Data Analysis (EDA)
4. Data preprocessing
5. Logistic Regression model development
6. Model evaluation
7. Power BI dashboard creation
8. Employee retention recommendations

## Model Results
- Algorithm: Balanced Logistic Regression
- Test accuracy: 74.49%
- Attrition recall: 60%

## Key Insights
The correlation-based analysis highlighted overtime, marital status, work experience and job-related variables as associated with employee attrition.

## Dashboard
The Power BI dashboard includes:
- Total Employees
- Total Attrition
- Attrition Rate
- Department-wise Attrition
- Overtime vs Attrition
- Monthly Income by Attrition
- Gender-wise Attrition
- Job Satisfaction
- Department filter

## Project Limitations
Correlation indicates association, not causation. SHAP-based explanations were not performed. The model showed a convergence warning, so further tuning is recommended before operational use.

## Conclusion
This project demonstrates how data analytics and machine learning can help HR teams understand employee attrition patterns and make more informed retention decisions.