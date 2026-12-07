"""Convert the published Deep-LDA models (TorchScript, Rizzi et al. 2021) into numpy weights for oa_orderp.py.

    python extract_deeplda.py source/OAH_G5            # needs torch; writes source/OAH_G5/deeplda.npz

Each model is NN_DeepLDA: Linear(12,10)-ReLU-Linear(10,8)-ReLU-Linear(8,6)-ReLU-Linear(6,4), then s = h . lda.
The input is the 12 normalised descriptors d = (L1..L4 / 2.5 - 1, V1..V8 / 2.8 - 1); the published CV is
sw = s + s^3 (plumed.dat: sw: MATHEVAL ARG=s.node-0 FUNC=x+x^3).  The npz stores, per model a/b/c, the weights
W0..W3, biases b0..b3 and lda; oa_orderp.py evaluates them with numpy (no torch needed at run time).
The models come from the fetched archive (fetch_inputs.sh), which has no license file: the npz stays in source/.
"""
import glob
import os
import sys
import zipfile

import numpy as np
import torch


def extract(pt):
    m = torch.jit.load(pt, map_location='cpu').eval()
    lin = [mod for name, mod in m.nn.named_children() if hasattr(mod, 'weight')]
    out = {f'W{i}': l.weight.detach().numpy().astype(np.float64) for i, l in enumerate(lin)}
    out.update({f'b{i}': l.bias.detach().numpy().astype(np.float64) for i, l in enumerate(lin)})
    out['lda'] = m.lda.detach().numpy().astype(np.float64).reshape(-1)
    x = torch.rand(256, 12, dtype=torch.float32) * 2 - 1                  # check numpy == torch
    ref = m(x).detach().numpy().reshape(-1)
    h = x.numpy().astype(np.float64)
    for i in range(len(lin)):
        h = h @ out[f'W{i}'].T + out[f'b{i}']
        if i < len(lin) - 1:
            h = np.maximum(h, 0.0)
    err = np.abs(h @ out['lda'] - ref).max()
    assert err < 1e-4, f'{pt}: numpy/torch mismatch {err}'
    return out, err


def main():
    src = sys.argv[1]
    sysname = os.path.basename(os.path.normpath(src))
    zp = os.path.join(os.path.dirname(os.path.normpath(src)), 'rizzi_sampl5.zip')
    pts = sorted(glob.glob(os.path.join(src, '*.pt')))
    if not pts:                                         # fetch_inputs.sh skips *.pt: take them from the archive
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.startswith(f'Deep-LDA_LigandBinding_SAMPL5-main/{sysname}/') and n.endswith('.pt'):
                    open(os.path.join(src, os.path.basename(n)), 'wb').write(z.read(n))
        pts = sorted(glob.glob(os.path.join(src, '*.pt')))
    arrays = {}
    for pt in pts:
        tag = os.path.splitext(os.path.basename(pt))[0].split('_')[-1]       # a / b / c
        w, err = extract(pt)
        arrays.update({f'{tag}_{k}': v for k, v in w.items()})
        print(f'{os.path.basename(pt)}: layers {[w[f"W{i}"].shape for i in range(4)]}, numpy-torch max err {err:.1e}')
    np.savez(os.path.join(src, 'deeplda.npz'), **arrays)
    print('wrote', os.path.join(src, 'deeplda.npz'))


if __name__ == '__main__':
    main()
