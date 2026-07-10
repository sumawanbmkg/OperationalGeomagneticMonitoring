import h5py
f = h5py.File(r'd:\multi\scalogramv3\scalogram_v3_cosmic_final.h5', 'r')
print('Groups:', list(f.keys()))
for g in f.keys():
    tensors = f[g]['tensors']
    meta = f[g]['meta']
    print(f'{g}: tensors shape={tensors.shape}, meta shape={meta.shape}')
    print(f'  labels_event shape={f[g]["label_event"].shape}')
    print(f'  label_mag shape={f[g]["label_mag"].shape}')
    print(f'  label_azm shape={f[g]["label_azm"].shape}')
    print(f'  cosmic_features shape={f[g]["cosmic_features"].shape}')
f.close()
