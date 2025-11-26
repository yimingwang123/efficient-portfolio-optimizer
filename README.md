# Efficient Portfolio Optimizer

> [!NOTE]
> This repo is made with Google AntiGravity with only 3 prompts within 2 hours for full stack development.

 
 This is a Streamlit application that constructs an **Efficient Portfolio** based on **Modern Portfolio Theory (MPT)**. It calculates the optimal asset weights to maximize the **Sharpe Ratio**.
 
 ## Features
 
 - **Manual Entry**: Manually input expected returns and covariance matrix.
 - **Yahoo Finance Integration**: Automatically fetch real-time historical data for tickers (e.g., AAPL, MSFT).
 - **CSV Upload**: Upload your own data files.
 - **Efficient Frontier**: Visualizes the efficient frontier using Monte Carlo simulation.
 
 ## Installation
 
 1. Clone the repository.
 2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
 
 ## Usage
 
 Run the Streamlit app:
 ```bash
 streamlit run app.py
 ```
 
 ## Testing
 
 Run unit tests:
 ```bash
 pytest
 ```
