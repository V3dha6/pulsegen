import pandas as pd
from src.scraper import fetch_daily_batches
from src.agent_logic import TrendAgent
from tabulate import tabulate
from src.reporting import get_t_minus_30

def run_pipeline(app_link, target_date):
    app_id = app_link.split('id=')[-1].split('&')[0]
    print(f"--- Starting Analysis for {app_id} ---")
    
    # 1. Fetch Data
    df = fetch_daily_batches(app_id, target_date)
    
    # 2. Initialize Agent
    agent = TrendAgent()
    
    # 3. Process day-by-day (Batch treatment)
    unique_dates = df['at'].dt.strftime('%Y-%m-%d').unique()
    for d_str in unique_dates:
        print(f"Processing batch for: {d_str}")
        daily_reviews = df[df['at'].dt.strftime('%Y-%m-%d') == d_str]['content'].tolist()
        agent.process_daily_batch(d_str, daily_reviews)
    
    # 4. Generate Output Table
        report_df = pd.DataFrame(agent.daily_counts).fillna(0).astype(int)

        final_report = get_t_minus_30(report_df, TARGET)
        final_report.to_csv("output/trend_report.csv")

        print("\n--- Trend Analysis Report (T to T-30) ---")
        print(tabulate(final_report, headers='keys', tablefmt='psql'))


if __name__ == "__main__":
    LINK = "https://play.google.com/store/apps/details?id=in.swiggy.android"
    # Try a recent date from 2025 to see it working!
    TARGET = "2025-12-25" 
    run_pipeline(LINK, TARGET)