# F1 Predictive Analytics

This project is a comprehensive data analysis and machine learning pipeline for Formula 1 championship data. It performs end-to-end data processing, exploratory data analysis (EDA), feature engineering, and predictive modeling using deep learning to forecast race winners. The final output is a professional Excel report containing both statistical summaries and embedded visualizations.

## Overview

The pipeline is written in Python and leverages PyTorch for its predictive engine. It analyzes historical Formula 1 data to predict the probability of a driver winning a race based on their grid position, cumulative performance, and historical frequency of driver/constructor success.

### Key Features
* **Data Cleaning & Preprocessing:** Handles missing values and filters data to focus on critical variables like grid position, finishing position, and points.
* **Exploratory Data Analysis (EDA):** Automatically generates informative visualizations, including:
  * Top 10 Drivers by Wins
  * Point Distribution
  * Grid Position vs. Finishing Position
* **Feature Engineering:** Calculates cumulative wins, cumulative points, and participation frequencies for drivers and constructors, followed by feature normalization.
* **Deep Learning Model:** Utilizes a PyTorch Multi-Layer Perceptron (MLP) binary classifier to predict the probability of winning (`est_gagnant`).
* **Automated Reporting:** Generates a comprehensive Excel report (`f1_analyse_resultats.xlsx`) containing summary statistics, cleaned data, features, and embedded Matplotlib charts.
* **Race Prediction:** Automatically isolates the most recent race in the dataset, runs inference, and compares the predicted winner against the actual results.

## Project Structure

* `projet.py`: The main execution script containing the entire data pipeline and PyTorch model architecture.
* `*.csv`: Various Formula 1 historical datasets (e.g., `f1_results.csv`, `f1_drivers.csv`, `f1_constructors.csv`).
* `*.png`: Auto-generated visualization outputs (e.g., `courbe_perte.png`, `regression_predictions.png`).
* `f1_analyse_resultats.xlsx`: The final generated Excel report.
* `Analyse Prédictive de Formule 1.pptx`: Presentation summarizing the project's architecture and findings.

## Prerequisites

To run this project, you will need Python 3.x and the following libraries:

```bash
pip install numpy pandas matplotlib torch openpyxl
```

## How to Run

1. Ensure all CSV data files (specifically `f1_results.csv`) are located in the project root directory.
2. Execute the main Python script:

```bash
python projet.py
```

3. The script will output the training progress to the console, print the prediction for the latest race, and generate the visualizations and the Excel report in the current directory.

## Model Architecture

The predictive model (`F1Predictor`) is a PyTorch Sequential neural network configured for binary classification:
* **Input Layer:** Dimension based on engineered features.
* **Hidden Layers:**
  * Linear(64) -> ReLU -> Dropout(0.2)
  * Linear(32) -> ReLU -> Dropout(0.2)
  * Linear(16) -> ReLU
* **Output Layer:** Linear(1) -> Sigmoid activation (outputs win probability).

The model is trained using Binary Cross Entropy Loss (`BCELoss`) and the Adam optimizer.

## Outputs

Running the pipeline generates the following key artifacts:

### Victoires des Pilotes (Top 10)
![Victoires des Pilotes](victoires_pilotes.png)
*Bar chart of the top 10 winning drivers.*

### Distribution des Points
![Distribution des Points](distribution_points.png)
*Histogram of points awarded.*

### Grille vs Arrivée
![Grille vs Arrivée](grille_vs_arrivee.png)
*Scatter plot correlating starting grid position with finishing position.*

### Courbe de Perte (Training vs Validation)
![Courbe de Perte](courbe_perte.png)
*Training vs. Validation loss curve over the epochs.*

### Regression Predictions
![Regression Predictions](regression_predictions.png)
*Polynomial regression visualizing the predicted probabilities against actual outcomes.*

* `f1_analyse_resultats.xlsx`: A multi-sheet Excel file aggregating the cleaned dataset, engineered features, descriptive statistics, and embedded performance graphs.
