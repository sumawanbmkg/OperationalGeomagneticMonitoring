import pandas as pd
import os

def identify_storm_days(csv_path):
    print(f"--- Identifying Storm Days: {csv_path} ---")
    df = pd.read_csv(csv_path)
    df['Date_Time_UTC'] = pd.to_datetime(df['Date_Time_UTC'])
    df['Date_Only'] = df['Date_Time_UTC'].dt.strftime('%Y%m%d')
    
    # Kp > 5 is considered a 'Storm'
    # Dst < -100 is a significant Ring Current disturbance
    daily = df.groupby('Date_Only').agg({'Kp_Index': 'max', 'Dst_Index': 'min'}).reset_index()
    
    storms = daily[daily['Kp_Index'] >= 5.0].sort_values(by='Kp_Index', ascending=False)
    
    print(f"Top 20 Solar Storm Days Found:")
    print(storms.head(20))
    
    storms.to_csv('v3_storm_candidates.csv', index=False)
    print(f"\nSaved {len(storms)} candidate days to v3_storm_candidates.csv")

if __name__ == "__main__":
    identify_storm_days(r"d:\multi\scalogramv3\cosmic_features_v3.csv")
