import csv, os

# Check remote inventory
path = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\H3_report\remote_inventory_2401_2606.csv'
with open(path, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
print('Inventory: {} rows'.format(len(rows)))
if rows:
    print('Columns: {}'.format(list(rows[0].keys())))
    stns = set(r.get('station','') for r in rows)
    print('Stations: {}'.format(stns))
    months = sorted(set(r.get('month','') for r in rows))
    print('Months: {} ... {}'.format(months[:3], months[-3:]))
    print('First 5 rows:')
    for r in rows[:5]:
        print(r)

# Check local data
base = r'd:\multi\missing\mdata2'
for stn in ['SCN', 'SBG', 'MLB', 'YOG']:
    stn_dir = os.path.join(base, stn)
    if os.path.isdir(stn_dir):
        files = os.listdir(stn_dir)
        sorted_files = sorted(files)
        print('{}: {} files, range: {} ... {}'.format(
            stn, len(files), sorted_files[0] if files else 'NONE', sorted_files[-1] if files else 'NONE'))
    else:
        print('{}: DIR NOT FOUND at {}'.format(stn, stn_dir))

# Also check intial directory for comparison
intial = r'd:\multi\scalogramv3\intial'
if os.path.isdir(intial):
    for stn in ['SCN', 'SBG', 'MLB', 'YOG']:
        stn_dir = os.path.join(intial, stn)
        if os.path.isdir(stn_dir):
            files = os.listdir(stn_dir)
            print('INTIAL/{}: {} files'.format(stn, len(files)))
