# CancerCare | Which app features do people want?

Would someone prefer appointment reminders, easy access to lab results, or both? We used survey answers to find out which features people want in a cancer care app and how well we can predict each person's choices.

## What we found

After cleaning the data, we had **1,048 survey responses**. The two most popular choices were almost tied. **451 people** chose lab results and medical reports, and **450** chose appointment booking and reminders.

Predicting individual choices was harder. On the final test, our model found only **187 of the 786 features people selected**. The survey tells us which features were popular overall, but the model missed too many choices to make reliable personal recommendations.

## How we compared the models

We used answers from questions 1–10 to predict the 10 options in question 11. People could select several options, so we made a separate yes or no prediction for each one. This is called **multi-label classification**.

We used 841 responses to compare four models and saved 207 for the final test. We checked each model on five different groups of responses. We also tried **oversampling**, which repeats some training rows to give less common answers more weight.

The table shows the average validation **macro F1** score. This score gives each app feature equal weight. Higher is better.

| Model | Original training data | With oversampling |
|---|---:|---:|
| Logistic Regression | 0.2344 | **0.2966** |
| Random Forest | 0.2803 | 0.2878 |
| Decision Tree | 0.1851 | 0.1732 |
| Support Vector Machine (SVM) | 0.0695 | 0.1493 |

We chose **Logistic Regression with oversampling** because it scored highest among the eight versions we tested. Its final test macro F1 was **0.2981**. Simply answering yes to every option scored higher on this measure, but it also made more mistakes overall.

## Where to start

- Browse the [survey charts](CancerCare_EDA_Figures/figures/) to see how people answered.
- Extract [CancerCare_Modeling.zip](CancerCare_Modeling.zip) and open `CancerCare_Results` to see the model comparisons, test scores and confusion matrices. You can view these without running Python.

## How to run the project in Spyder

1. Extract the modeling ZIP. Open a terminal in the folder containing `CancerCare_Final.py` and `requirements.txt`.
2. We used Python 3.12. In the Python environment you use with Spyder, run `python -m pip install -r requirements.txt seaborn openpyxl iterative-stratification`.
3. Keep the survey workbook, `Untitled form (Responses).xlsx`, beside [CancerCare_ML_Preprocessing.py](CancerCare_ML_Preprocessing.py). Open the script in Spyder and press **F5**. It cleans the data, creates charts and saves the files in `CancerCare_ML_Output`.
4. Copy the whole `CancerCare_ML_Output` folder next to `CancerCare_Final.py`. Run `CancerCare_Final.py` with **F5** to update the tables and charts in `CancerCare_Results`.

## License

The project code uses the [Apache License 2.0](LICENSE). Check permission before sharing or reusing individual survey responses.
