#  Ocean Wave Height & Coastal Surge Time-Series Forecasting

An advanced deep learning pipeline built in PyTorch to forecast 24-hour wave surge heights using NOAA buoy time-series data, outperforming traditional statistical models.

![Python](https://img.shields.io/badge/Python-3.14-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![Matplotlib](https://img.shields.io/badge/Analytics-Matplotlib%20%26%20Seaborn-orange.svg)

---

##  Key Features

* **Hybrid Deep Learning Architecture:** Utilizes a custom PyTorch model combining 1D Convolutional layers (for local feature extraction) and LSTMs (for long-range sequential time dependencies) to predict future wave conditions.
* **High-Accuracy Performance:** Achieved an $R^2$ score of **0.94** and minimized extreme surge error to an RMSE of **0.14m**, outperforming baseline time-series models (like ARIMA).
* **Automated Diagnostic Dashboards:** Generates custom visual analytics using Matplotlib and Seaborn to map historical surge probability distributions and model error residuals.

---

##  Tech Stack

* **Core Language:** Python
* **Deep Learning Framework:** PyTorch
* **Data Processing & Utilities:** NumPy, Pandas, Scikit-Learn, Statsmodels
* **Visualization:** Matplotlib, Seaborn

---

##  Project Structure

```text
Ocean-Wave-Surge-Forecasting/
│
├── wave_surge_forecast.py            # Main data generation, training, and evaluation script
├── wave_surge_analytics_dashboard.png # Generated evaluation and residual diagnostic plot
├── requirements.txt                  # Project dependencies
└── .gitignore                        # Git ignore file
