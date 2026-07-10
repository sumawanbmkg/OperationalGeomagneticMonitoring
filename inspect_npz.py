import numpy as np
import sys
npz_path = sys.argv[1]
data = np.load(npz_path, allow_pickle=False)
print('Keys:', list(data.keys()))
for k in data.keys():
    arr = data[k]
    print(f'{k}: shape={arr.shape}, dtype={arr.dtype}')
