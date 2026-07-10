#!/usr/bin/env python
"""Pilot Run Once — single pipeline execution."""
import sys, os, json, time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'magbind'))
from core import UnifiedEvaluator, DecisionEngine, MonitoringEngine

def run_once():
    start = time.time()
    log = {"timestamp": datetime.now().isoformat(), "pipeline_version": "F5.0"}
    
    # Load features (placeholder: in production loads from feature store)
    from pathlib import Path
    import pandas as pd
    data_path = Path(__file__).parent.parent / 'magbind' / 'ulf_features_merged.csv'
    df = pd.read_csv(data_path)
    
    # Pick latest date per station
    latest = df.groupby('station').last()
    
    evaluator = UnifiedEvaluator()
    engine = DecisionEngine()
    decisions = []
    
    for station, row in latest.iterrows():
        context = {}
        for col in ['entropy_7d', 'std_7d', 'range_7d', 'range_3d', 'std_3d']:
            if col in row and not pd.isna(row[col]):
                context[col] = float(row[col])
        
        if context:
            pseudo = min(1.0, max(0.0, sum(context.values()) / len(context) + 0.5))
            d = engine.decide(pseudo, context)
            decisions.append({"station": station, "alert": d.alert, "level": d.alert_level, "confidence": d.confidence})
    
    log["decisions"] = decisions
    log["execution_time_ms"] = round((time.time() - start) * 1000, 1)
    
    # Write to logs
    log_dir = Path(__file__).parent / 'logs'
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_file, 'w') as f:
        json.dump(log, f, indent=2)
    
    print(f"Pipeline completed in {log['execution_time_ms']}ms")
    print(f"Decisions: {len(decisions)}")
    print(f"Alerts: {sum(1 for d in decisions if d['alert'])}")
    print(f"Log: {log_file}")

if __name__ == "__main__":
    run_once()
