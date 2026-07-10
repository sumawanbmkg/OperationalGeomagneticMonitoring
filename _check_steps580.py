"""Full state check: last steps and H3.6K status."""
import json

log_path = r'C:\Users\Admin\.gemini\antigravity-ide\brain\5025cc44-02ce-4c9a-8539-bcfaeb89ecfb\.system_generated\logs\transcript.jsonl'
entries = []
with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            entries.append(json.loads(line))

print('Total entries:', len(entries))

# Show ALL entries from step 580 onwards
for e in entries:
    if e['step_index'] >= 580:
        si = e['step_index']
        src = e['source']
        typ = e['type']
        content = (e.get('content') or '')[:300]
        tools = e.get('tool_calls') or []
        tool_names = [t.get('name','?') for t in tools[:5]]
        print(f'Step {si}: src={src} type={typ}')
        if content:
            print(f'  content="{content[:200]}"')
        if tool_names:
            print(f'  tools={tool_names}')
        print()
