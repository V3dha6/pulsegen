import pandas as pd

def get_t_minus_30(report_df, target_date):
    end = pd.to_datetime(target_date)
    start = end - pd.Timedelta(days=30)

    valid_cols = [
        c for c in report_df.columns
        if start <= pd.to_datetime(c) <= end
    ]
    return report_df[valid_cols]
