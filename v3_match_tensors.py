import pandas as pd
import os

def match_storms_with_tensors(storm_csv, tensor_csv):
    print("--- Matching Storms with Tensors ---")
    storms = pd.read_csv(storm_csv)
    tensors = pd.read_csv(tensor_csv)
    
    storms['Date_Only'] = storms['Date_Only'].astype(str)
    
    matches = []
    
    for _, row in storms.iterrows():
        date_str = row['Date_Only']
        # Search for date in tensor file paths
        subset = tensors[tensors['FullName'].str.contains(date_str)]
        if not subset.empty:
            for _, t_row in subset.iterrows():
                matches.append({
                    'Date': date_str,
                    'Kp': row['Kp_Index'],
                    'Dst': row['Dst_Index'],
                    'Path': t_row['FullName'],
                    'Original_Label': 1 if 'anomali' in t_row['FullName'].lower() else 0
                })
    
    match_df = pd.DataFrame(matches)
    print(f"Grand Total Matches Found: {len(match_df)}")
    if not match_df.empty:
        print("\nSummary of Samples with Original Label = 1 (Possible FP to be suppressed):")
        print(len(match_df[match_df['Original_Label'] == 1]))
        
    match_df.to_csv('v3_storm_matches.csv', index=False)
    print("Saved matches to v3_storm_matches.csv")

if __name__ == "__main__":
    match_storms_with_tensors('v3_storm_candidates.csv', 'v3_all_tensors.csv')
