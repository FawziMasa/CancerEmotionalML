# CancerCare | Which app features do people want?

Lab results and appointment reminders were almost tied. Of **1,048 survey respondents**, 451 chose lab results and medical reports, and 450 chose appointment booking and reminders.

Could we also predict which features each person would choose? Our model found **380 of the 786 choices** people made in the test group. It also suggested 593 options they did not choose.

## Explore the results

- Browse the [survey charts](CancerCare_EDA_Figures/figures/) to see how people answered.
- Download and extract [CancerCare_Modeling.zip](CancerCare_Modeling.zip). Open `Results/Final` inside the modeling folder. You can view the charts and tables without running Python.

| File | What it shows |
|---|---|
| `validation.png` | How the eight model setups compared |
| `confusion.png` | Correct predictions, missed choices and false positives |
| `test.csv` | How the final model compared with always answering Yes or No |
| `per_label.csv` | Results for each of the ten app features |

## How we chose the model

We used answers to questions 1–10 to predict the ten options in question 11. People could choose several options, so we predicted Yes or No for each one. This is called **multi-label classification**.

We split 841 responses into five groups. Each group took a turn as the validation group while we trained on the other four. We compared Logistic Regression, Decision Tree, Random Forest and Support Vector Machine (SVM). We also tried different ways to connect the ten predictions.

We chose **Logistic Regression with balanced class weights and a shuffled classifier chain**. The weights give more importance to less common answers. The chain predicts the options in a fixed, shuffled order. Each step can use earlier predictions to help with the next one.

Across the five groups, the chain had the highest average **macro F1 (44.33%)** among the eight setups in the main comparison. Macro F1 gives each option equal weight. The same balanced classifiers working independently scored 42.61%.

## How well did it work?

We evaluated the chain on 207 responses. Our earlier model had already been evaluated on this group, so we would need new responses to confirm the results.

| Result | Earlier model with oversampling | Shuffled chain |
|---|---:|---:|
| Correctly predicted choices | 187 | 380 |
| Missed choices | 599 | 406 |
| False positives | 227 | 593 |
| Precision | 45.17% | 39.05% |
| Recall | 23.79% | 48.35% |
| Macro F1 | 29.81% | 42.98% |

The chain found 193 more choices at the cost of 366 more false positives. Its balanced accuracy was **51.70%**, close to the 50% from always giving the same answer. We would need better results before using it for personal recommendations.

## Run the project in Spyder

We used Python 3.12 and scikit-learn 1.10.0 for the final results.

1. Extract `CancerCare_Modeling.zip`. Open a terminal in the folder containing `CancerCare_Final.py` and `requirements.txt`.
2. Install the packages in the Python environment you use with Spyder.

   ```powershell
   python -m pip install -r requirements.txt seaborn openpyxl iterative-stratification
   ```

3. Keep `Untitled form (Responses).xlsx` beside [CancerCare_ML_Preprocessing.py](CancerCare_ML_Preprocessing.py). Open the script in Spyder and press **F5**. It cleans the survey, creates charts and saves the data in `CancerCare_ML_Output`.
4. Place the whole `CancerCare_ML_Output` folder beside `CancerCare_Final.py`. Open `CancerCare_Final.py` and press **F5**. This updates the tables and charts in `Results/Final`.

The `Optional` folder contains extra experiments on feature selection, new inputs, model settings and different ways to predict preferences. You can skip them when running the main project.

## License

The project code uses the [Apache License 2.0](LICENSE). Check permission before sharing or reusing individual survey responses.
