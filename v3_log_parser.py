
import os
import re
import pandas as pd

LOG_PATH = r"d:\multi\scalogramv3\training_error.log"
OUTPUT_CSV = r"d:\multi\scalogramv3\v3_training_metrics_audit.csv"
OUTPUT_TXT = r"d:\multi\scalogramv3\v3_retraining_full_log.txt"

def parse_log():
    try:
        # Read UTF-16LE log
        with open(LOG_PATH, 'rb') as f:
            content = f.read().decode('utf-16-le')
        
        # Save as UTF-8 for the user
        with open(OUTPUT_TXT, 'w', encoding='utf-8') as f:
            f.write(content)
            
        # Extract Metrics
        epochs = re.findall(r"\[Epoch (\d+)/15\]", content)
        train_losses = re.findall(r"Summary: Train Loss ([\d\.]+)", content)
        val_losses = re.findall(r"Validation Loss: ([\d\.]+)", content)
        precisions = re.findall(r"Prec=([\d\.]+)", content)
        recalls = re.findall(r"Rec=([\d\.]+)", content)
        fprs = re.findall(r"FPR=([\d\.]+)", content)
        
        data = []
        for i in range(len(epochs)):
            data.append({
                "Epoch": int(epochs[i]),
                "Train_Loss": float(train_losses[i]) if i < len(train_losses) else None,
                "Val_Loss": float(val_losses[i]) if i < len(val_losses) else None,
                "Precision": float(precisions[i]) if i < len(precisions) else None,
                "Recall": float(recalls[i]) if i < len(recalls) else None,
                "FPR": float(fprs[i]) if i < len(fprs) else None
            })
            
        df = pd.DataFrame(data)
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"Audit CSV generated: {OUTPUT_CSV}")
        print(f"Full log converted to UTF-8: {OUTPUT_TXT}")
        
    except Exception as e:
        print(f"Error parsing log: {e}")

if __name__ == "__main__":
    parse_log()
