# Wine Quality Prediction System

An end-to-end multi-class classification project using the WineQT dataset.

## Project structure

```text
Wine_Quality_Prediction/
├── data/
│   └── WineQT.csv
├── notebooks/
│   └── wine_analysis.ipynb
├── models/
│   └── (trained pipeline is saved here)
├── app/
│   └── streamlit_app.py
├── requirements.txt
└── README.md
```

## Setup (Windows / VS Code)

Open this folder in VS Code, then run these commands in the terminal:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Run the notebook

From the project root:
```powershell
jupyter notebook
```
Open `notebooks/wine_analysis.ipynb` and run all cells from top to bottom.

The notebook:
- loads and inspects the dataset
- removes `Id` from model features
- checks missing values and duplicates
- performs exploratory data analysis and correlation analysis
- uses a stratified 80/20 train-test split with `random_state=42`
- scales features inside model pipelines to avoid data leakage
- compares Logistic Regression, Random Forest, SVM, and KNN
- reports accuracy, precision, recall, F1-score and confusion matrix
- displays Random Forest feature importance
- tunes a Random Forest with GridSearchCV
- saves the best tuned pipeline to `models/wine_quality_model.joblib`

## Run the Streamlit app

After running the notebook successfully and saving the model:

```powershell
streamlit run app/streamlit_app.py
```

Enter the 11 chemical properties and click **Predict quality**.

Quality interpretation used in the project brief:
- 3–4: Poor
- 5: Average
- 6: Good
- 7–8: Excellent

The confidence displayed by the app is the predicted class probability from the model. It is not a guarantee that the prediction is correct.

## Important

No model score is hard-coded. Actual performance depends on running the notebook and should be reported from your own results. The dataset's `quality` column is the target; `Id` is excluded from predictive features.
