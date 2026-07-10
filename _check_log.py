import json

log_path = r'C:\Users\Admin\.gemini\antigravity-ide\brain\5025cc44-02ce-4c9a-8539-bcfaeb89ecfb\.system_generated\logs\transcript.jsonl'
entries = []
with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries.append(json.loads(line))

# Last 50 entries - just user and model
for e in entries[-50:]:
    if e['type'] in ('USER_INPUT', 'PLANNER_RESPONSE'):
        content = e.get('content','')
        if content:
            ts = e.get('created_at','')[:19]
            src = e.get('source','')
            print(f'[{ts}] {src} [{e["type"]}]: {content[:300]}')
            print('---')
