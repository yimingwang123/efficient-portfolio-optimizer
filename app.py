import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf
from portfolio import PortfolioOptimizer

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Efficient Portfolio Optimizer",
    page_icon="📈",
    layout="wide"
)

# -----------------------------------------------------------------------------
# Main App Layout
# -----------------------------------------------------------------------------
st.title("📈 Efficient Portfolio Optimizer")
st.markdown("""
This app constructs an **Efficient Portfolio** based on **Modern Portfolio Theory (MPT)**.
It calculates the weights that maximize the **Sharpe Ratio** given your inputs.
""")

# --- Sidebar ---
st.sidebar.header("1. Configuration")
risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (Annual %)", 
    min_value=0.0, 
    max_value=20.0, 
    value=2.0, 
    step=0.1
) / 100.0

st.sidebar.header("2. Data Input")
input_method = st.sidebar.radio("Choose Input Method:", ["Manual Entry", "Yahoo Finance", "CSV Upload"])

# Initialize session state for manual data if not exists
if "manual_returns" not in st.session_state:
    st.session_state.manual_returns = pd.DataFrame({
        "Ticker": ["AAPL", "GOOG", "MSFT"],
        "Expected Return": [0.25, 0.20, 0.15]
    })
if "manual_cov" not in st.session_state:
    st.session_state.manual_cov = pd.DataFrame([
        [0.05, 0.03, 0.02],
        [0.03, 0.04, 0.025],
        [0.02, 0.025, 0.035]
    ], columns=["AAPL", "GOOG", "MSFT"], index=["AAPL", "GOOG", "MSFT"])

mean_returns = None
cov_matrix = None
tickers = None

if input_method == "Manual Entry":
    st.sidebar.info("Edit the tables below. Click 'Optimize' to update.")
    
    # Quick Add Ticker
    with st.sidebar.expander("Quick Add Ticker"):
        new_ticker = st.text_input("Ticker Symbol (e.g., TSLA)")
        if st.button("Add Ticker"):
            if new_ticker and new_ticker not in st.session_state.manual_returns["Ticker"].values:
                # Add to Returns
                new_row = pd.DataFrame({"Ticker": [new_ticker], "Expected Return": [0.10]})
                st.session_state.manual_returns = pd.concat([st.session_state.manual_returns, new_row], ignore_index=True)
                
                # Add to Covariance (expand matrix)
                old_cov = st.session_state.manual_cov
                new_cols = old_cov.columns.tolist() + [new_ticker]
                new_cov_data = np.zeros((len(new_cols), len(new_cols)))
                new_cov_data[:-1, :-1] = old_cov.values
                # Set diagonal for new ticker to something reasonable
                new_cov_data[-1, -1] = 0.05 
                
                st.session_state.manual_cov = pd.DataFrame(new_cov_data, columns=new_cols, index=new_cols)
                st.rerun()

    st.subheader("Expected Returns")
    edited_returns = st.data_editor(st.session_state.manual_returns, num_rows="dynamic", use_container_width=True, key="editor_returns")
    
    # Sync tickers
    current_tickers = edited_returns["Ticker"].tolist()
    
    st.subheader("Covariance Matrix")
    # Resize covariance if needed based on editor changes
    if len(current_tickers) != len(st.session_state.manual_cov):
         # If size changed via editor (add/del row), we resize blindly or reset
         # For simplicity, we'll try to preserve what we can or just resize to identity if mismatch is complex
         # But since we have a separate editor for cov, we just show it.
         # Ideally we sync them. Here we just ensure dimensions match for the optimization step.
         pass

    # We need to make sure the covariance editor matches the tickers from returns editor
    # If user deleted a row in returns, we should probably reflect that.
    # For this iteration, we'll just let the user edit both or use the "Quick Add".
    # But to make it "easy", let's re-generate the cov df if tickers change significantly
    
    if len(current_tickers) != len(st.session_state.manual_cov):
        # Re-initialize cov matrix to match new tickers size
        temp_cov = pd.DataFrame(
            np.eye(len(current_tickers)) * 0.04, 
            columns=current_tickers, 
            index=current_tickers
        )
        st.session_state.manual_cov = temp_cov

    edited_cov = st.data_editor(st.session_state.manual_cov, use_container_width=True, key="editor_cov")
    
    # Update session state with edits
    st.session_state.manual_returns = edited_returns
    st.session_state.manual_cov = edited_cov

    tickers = edited_returns["Ticker"].values
    mean_returns = edited_returns["Expected Return"].values
    cov_matrix = edited_cov.values

elif input_method == "Yahoo Finance":
    st.sidebar.info("Enter tickers to fetch real-time data.")
    ticker_input = st.sidebar.text_input("Tickers (space-separated)", "AAPL MSFT GOOG AMZN")
    start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
    end_date = st.sidebar.date_input("End Date", pd.to_datetime("today"))
    
    if ticker_input:
        with st.spinner("Fetching data from Yahoo Finance..."):
            try:
                ticker_list = ticker_input.split()
                data = yf.download(ticker_list, start=start_date, end=end_date)['Close']
                
                if data.empty:
                    st.error("No data found. Check tickers.")
                else:
                    # Calculate Returns and Covariance
                    daily_returns = data.pct_change().dropna()
                    
                    # Annualize
                    mean_returns = daily_returns.mean().values * 252
                    cov_matrix = daily_returns.cov().values * 252
                    tickers = daily_returns.columns.values
                    
                    st.subheader("Fetched Data Stats")
                    c1, c2 = st.columns(2)
                    c1.write("Annualized Returns")
                    c1.dataframe(pd.DataFrame({"Ticker": tickers, "Return": mean_returns}))
                    c2.write("Annualized Covariance")
                    c2.dataframe(pd.DataFrame(cov_matrix, columns=tickers, index=tickers))
            except Exception as e:
                st.error(f"Error fetching data: {e}")

elif input_method == "CSV Upload":
    st.sidebar.info("Upload 'Returns' and 'Covariance' CSV files.")
    
    ret_file = st.sidebar.file_uploader("Upload Expected Returns (CSV)", type=["csv"])
    cov_file = st.sidebar.file_uploader("Upload Covariance Matrix (CSV)", type=["csv"])
    
    if ret_file and cov_file:
        try:
            df_ret = pd.read_csv(ret_file)
            df_cov = pd.read_csv(cov_file, index_col=0)
            
            tickers = df_ret.iloc[:, 0].values
            mean_returns = df_ret.iloc[:, 1].values
            cov_matrix = df_cov.values
            
        except Exception as e:
            st.error(f"Error parsing files: {e}")

# -----------------------------------------------------------------------------
# Optimization & Execution
# -----------------------------------------------------------------------------

if st.button("Optimize Portfolio", type="primary"):
    if mean_returns is None or cov_matrix is None:
        st.warning("Please load or upload data first.")
    else:
        # Validate dimensions
        if len(mean_returns) != cov_matrix.shape[0]:
            st.error(f"Dimension Mismatch: {len(mean_returns)} assets vs {cov_matrix.shape} covariance matrix.")
        else:
            with st.spinner("Optimizing..."):
                result = PortfolioOptimizer.optimize_portfolio(mean_returns, cov_matrix, risk_free_rate)
            
            if not result.success:
                st.error("Optimization failed!")
                st.write(result.message)
            else:
                opt_weights = result.x
                opt_return, opt_vol, opt_sharpe = PortfolioOptimizer.get_portfolio_performance(
                    opt_weights, mean_returns, cov_matrix, risk_free_rate
                )
                
                # --- Results Display ---
                st.success("Optimization Successful!")
                
                # 1. Key Metrics
                k1, k2, k3 = st.columns(3)
                k1.metric("Expected Annual Return", f"{opt_return:.2%}")
                k2.metric("Annual Volatility", f"{opt_vol:.2%}")
                k3.metric("Sharpe Ratio", f"{opt_sharpe:.2f}")
                
                # 2. Asset Allocation
                st.subheader("Optimal Asset Allocation")
                allocation_df = pd.DataFrame({
                    "Asset": tickers,
                    "Weight": opt_weights,
                    "Percentage": [f"{w:.2%}" for w in opt_weights]
                })
                # Filter out negligible weights for cleaner view
                allocation_df = allocation_df[allocation_df["Weight"] > 0.0001].sort_values(by="Weight", ascending=False)
                
                c_table, c_pie = st.columns([1, 2])
                
                with c_table:
                    st.dataframe(allocation_df[["Asset", "Percentage"]], hide_index=True, use_container_width=True)
                
                with c_pie:
                    fig_pie = px.pie(
                        allocation_df, 
                        values="Weight", 
                        names="Asset", 
                        title="Portfolio Weights",
                        hole=0.4
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                # 3. Efficient Frontier (Monte Carlo)
                st.subheader("Efficient Frontier Analysis")
                
                num_portfolios = 1000
                all_weights = np.zeros((num_portfolios, len(mean_returns)))
                ret_arr = np.zeros(num_portfolios)
                vol_arr = np.zeros(num_portfolios)
                sharpe_arr = np.zeros(num_portfolios)
                
                for i in range(num_portfolios):
                    # Random weights
                    weights = np.array(np.random.random(len(mean_returns)))
                    weights /= np.sum(weights)
                    
                    all_weights[i, :] = weights
                    
                    p_ret, p_vol, p_sr = PortfolioOptimizer.get_portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
                    
                    ret_arr[i] = p_ret
                    vol_arr[i] = p_vol
                    sharpe_arr[i] = p_sr
                
                # Create DataFrame for Plotting
                sim_data = pd.DataFrame({
                    'Volatility': vol_arr,
                    'Return': ret_arr,
                    'Sharpe': sharpe_arr
                })
                
                fig_ef = px.scatter(
                    sim_data, 
                    x="Volatility", 
                    y="Return", 
                    color="Sharpe",
                    title="Efficient Frontier (Monte Carlo Simulation)",
                    color_continuous_scale="Viridis",
                    labels={"Volatility": "Annual Volatility", "Return": "Expected Annual Return"}
                )
                
                # Add Optimal Point
                fig_ef.add_trace(go.Scatter(
                    x=[opt_vol], 
                    y=[opt_return], 
                    mode='markers', 
                    marker=dict(color='red', size=15, symbol='star'),
                    name='Optimal Portfolio'
                ))
                
                st.plotly_chart(fig_ef, use_container_width=True)

# -----------------------------------------------------------------------------
# Instructions
# -----------------------------------------------------------------------------
with st.expander("How to Run"):
    st.code("streamlit run app.py", language="bash")

