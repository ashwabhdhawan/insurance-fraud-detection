# Insurance fraud detection

A Streamlit app that explores a public auto-insurance claims dataset, compares fraud models, and shows how the investigation threshold changes catch rate and net value.

**Live demo:** add your Streamlit link here after deploying.

## What it does
- **Claims overview:** fraud rate by any categorical field, and claim amounts for fraudulent vs legitimate claims.
- **Models:** logistic regression, random forest and gradient boosting compared with 5-fold cross-validation, then the best one evaluated on a held-out test set (ROC and precision-recall curves, permutation importance).
- **Investigation threshold:** choose how many claims to investigate, then see precision, recall and an illustrative net value given an investigation cost.
- **Score a claim:** the fraud score and decision for any test-set claim.

## Results (5-fold cross-validated ROC AUC, 1,000 claims)
| Model | ROC AUC |
|---|---|
| Logistic regression | 0.856 |
| Gradient boosting | 0.852 |
| Random forest | 0.839 |

Small dataset, so differences between models are within noise. Treat these as indicative.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
Run `python fraud_model.py` to print the cross-validation table.

## Data
Aqqad, A. (2023). *insurance_claims*. Mendeley Data, V2. doi:10.17632/992mh7dk9y.2. Licensed CC BY 4.0. Included in this repository with attribution.

## Notes
Educational project, not a production fraud system. Identifier columns and raw dates are dropped before modelling.

Built with Python, pandas, scikit-learn, Plotly and Streamlit.
