from google_play_scraper import Sort, reviews
import pandas as pd
from datetime import datetime, timedelta

def fetch_daily_batches(app_id, target_date_str):
    target_date = datetime.strptime(target_date_str, '%Y-%m-%d')
    # Let's look back 7 days from the target date instead of a fixed June 1st
    start_date = target_date - timedelta(days=7) 
    
    print(f"DEBUG: Searching for reviews between {start_date.date()} and {target_date.date()}...")
    
    all_reviews = []
    continuation_token = None
    
    # Increase the count to ensure we hit the date range
    for i in range(3): 
        result, continuation_token = reviews(
            app_id,
            lang='en',
            country='in',
            sort=Sort.NEWEST,
            count=200,
            continuation_token=continuation_token
        )
        all_reviews.extend(result)
        if not continuation_token: break

    df = pd.DataFrame(all_reviews)
    if df.empty:
        return df

    df['at'] = pd.to_datetime(df['at']).dt.tz_localize(None)
    
    # Filter based on the dates we just found
    mask = (df['at'] >= start_date) & (df['at'] <= target_date)
    filtered_df = df.loc[mask].sort_values(by='at')
    
    print(f"DEBUG: Scraped {len(df)} total reviews. After filtering, {len(filtered_df)} match the date range.")
    return filtered_df