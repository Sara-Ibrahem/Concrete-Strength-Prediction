# Concrete Strength Prediction

This project predicts concrete compressive strength in MPa from seven mix quantities and curing age. It compares Linear Regression, Random Forest and Gradient Boosting on the [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).

## Run locally

Use Python 3.14 and run the following from the repository root in an activated virtual environment.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The app has a **Prediction** tab for selecting a model and entering a mix, and a **Model Performance** tab with the evaluation tables and plots.

To reproduce the results, open `Concrete_Strength_Prediction.ipynb` in Jupyter or VS Code, select the same environment as the kernel, and run all cells from the repository root. The notebook regenerates `models/` and `results/`. Use the pinned scikit-learn version when loading the saved models.

## Evaluation

The notebook removes exact duplicates, reserves 20% of the cleaned data for testing, and uses five-fold cross-validation on the training set to select the app's default model. The test metrics and the training-to-test gaps are included in `results/`.
