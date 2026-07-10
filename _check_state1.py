import csv

# Check H3.6G coverage matrix
path = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\H3_report\H3_6G_coverage_matrix.csv'
with open(path, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
print('H3.6G matrix: {} rows'.format(len(rows)))
if rows:
    print('Columns: {}'.format(list(rows[0].keys())))
for r in rows:
    print(r)

print('\n\n=== H3.6J future coverage ===')
path2 = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\H3_report\H3_6J_future_coverage.csv'
with open(path2, 'r') as f:
    reader = csv.DictReader(f)
    rows2 = list(reader)
print('H3.6J: {} rows'.format(len(rows2)))
if rows2:
    print('Columns: {}'.format(list(rows2[0].keys())))
for r in rows2:
    print(r)
