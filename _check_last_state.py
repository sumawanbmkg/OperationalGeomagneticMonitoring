"""Check last state from conversation log and current files."""
import json

log_path = r'C:\Users\Admin\.gemini\antigravity-ide\brain\5025cc44-02ce-4c9a-8539-bcfaeb89ecfb\.system_generated\logs\transcript.jsonl'
entries = []
with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            entries.append(json.loads(line))

print('Total entries:', len(entries))
print()

# Last 10 model responses
idx = 0
for e in entries:
    if e['source'] == 'MODEL' and e['type'] == 'PLANNER_RESPONSE':
        idx += 1
        if idx > len(entries) - 20:
            content = e.get('content', '')[:300] if e.get('content') else '(no content)'
            tools = e.get('tool_calls', [])
            tool_names = [t.get('name', '?') for t in (tools or [])]
            print(f'Step {e["step_index"]}: content={content}...')
            print(f'  tools={tool_names}')
            print()
