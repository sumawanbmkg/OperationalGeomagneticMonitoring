import json

log_path = r'C:\Users\Admin\.gemini\antigravity-ide\brain\5025cc44-02ce-4c9a-8539-bcfaeb89ecfb\.system_generated\logs\transcript.jsonl'
entries = []
with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries.append(json.loads(line))

# Print last 6 model responses with full content
count = 0
for e in reversed(entries):
    if e['type'] == 'PLANNER_RESPONSE' and e.get('content',''):
        content = e['content']
        ts = e.get('created_at','')[:19]
        # strip non-ascii
        content_clean = content.encode('ascii', 'replace').decode('ascii')
        print(f'=== [{ts}] ===')
        print(content_clean[:2000])
        print()
        count += 1
        if count >= 6:
            break
