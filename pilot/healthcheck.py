#!/usr/bin/env python
"""Pilot Health Check — verify all systems before operation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'magbind'))

checks = []

# 1. Kernel imports
try:
    from core import FeatureRegistry, UnifiedEvaluator, FeatureStore, create_model, DecisionEngine, MonitoringEngine
    checks.append(("Kernel Imports", True))
except Exception as e:
    checks.append(("Kernel Imports", False, str(e)))

# 2. Evaluator functional
try:
    from core.evaluator import UnifiedEvaluator
    import numpy as np
    e = UnifiedEvaluator()
    r = e.evaluate(np.random.randn(100).tolist(), np.random.randn(100).tolist())
    checks.append(("Evaluator", "TII" in r))
except Exception as ex:
    checks.append(("Evaluator", False, str(ex)))

# 3. Decision Engine
try:
    from core.decision_api import DecisionEngine
    d = DecisionEngine()
    dec = d.decide(0.7)
    checks.append(("Decision Engine", dec.alert_level == "alert"))
except Exception as ex:
    checks.append(("Decision Engine", False, str(ex)))

# 4. Safe Statistics
try:
    from core.safe_statistics import safe_correlation, safe_divide
    checks.append(("Safe Statistics", True))
except Exception as ex:
    checks.append(("Safe Statistics", False, str(ex)))

# 5. Trace Schema
try:
    import json
    schema_path = os.path.join(os.path.dirname(__file__), '..', 'magbind', 'v1.2-dev', 'F5_TRACE_SCHEMA.json')
    with open(schema_path) as f:
        json.load(f)
    checks.append(("Trace Schema", True))
except Exception as ex:
    checks.append(("Trace Schema", False, str(ex)))

# Report
print("=" * 40)
print("PILOT HEALTH CHECK")
print("=" * 40)
all_ok = True
for name, ok, *args in checks:
    status = "PASS" if ok else "FAIL"
    print(f"  {status} {name}")
    if not ok:
        all_ok = False
        if args:
            print(f"        Error: {args[0]}")

print()
print("Overall:", "ALL SYSTEMS GO" if all_ok else "ISSUES DETECTED")
sys.exit(0 if all_ok else 1)
