"""Better check of last state from conversation log."""
import json

log_path = r'C:\Users\Admin\.gemini\antigravity-ide\brain\5025cc44-02ce-4c9a-8539-bcfaeb89ecfb\.system_generated\logs\transcript.jsonl'
entries = []
with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            entries.append(json.loads(line))

print('Total entries:', len(entries))

# Show last 10 MODEL PLANNER_RESPONSE entries
model_entries = [e for e in entries if e['source'] == 'MODEL' and e['type'] == 'PLANNER_RESPONSE']
print(f'\nLast 8 MODEL PLANNER_RESPONSE entries:')
for e in model_entries[-8:]:
    si = e['step_index']
    content = (e.get('content') or '')[:200]
    tools = e.get('tool_calls') or []
    tool_names = [t.get('name','?') for t in tools[:3]]
    print(f'  Step {si}: content="{content}"')
    if tool_names:
        print(f'    tools={tool_names}')
