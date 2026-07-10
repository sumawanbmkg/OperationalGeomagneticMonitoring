import csv

# Check catalog
path = r'd:\multi\scalogramv3\debug\mag_v2b_swa\ulf1\catalog_effective_300km.csv'
with open(path, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
print('Catalog: {} events'.format(len(rows)))
print('Columns: {}'.format(list(rows[0].keys()) if rows else 'EMPTY'))
for r in rows:
    print(' | '.join(['{}={}'.format(k, r[k]) for k in rows[0].keys()]))
