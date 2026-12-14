"""Polynomial basis in (r, y) that is never materialized.

The NPNEq/NPNEt iterations only need two things from the basis f_k, k < M:

    akj = sum_t fa_k(t) g_j(t),   b_k = sum_t fa_k(t) v(t),   delta_r = sum_k al_k f_k

with fa = f(t), fb = f(t+1) and g = (fb - fa*(1+gamma))*w (or fb*w - fa*(w+gamma),
see `transition_moments`). Holding f as an
(M, N) array costs M*8 bytes per frame and makes the akj product a skinny GEMM
that runs far below the GPU's FP64 peak. Instead, `_MOMENTS_SRC` evaluates the
monomials of each frame in shared memory and accumulates akj and b directly,
and `_UPDATE_SRC` evaluates sum_k al_k f_k frame by frame, so the iteration
needs only a few length-N vectors.
"""
import cupy as cp

_MOMENTS_SRC = r"""
extern "C" __global__ void npneq_moments(
        const double* __restrict__ rh, const double* __restrict__ yh, const double* __restrict__ env,
        const double* __restrict__ w, const double* __restrict__ v, const double gamma,
        const long long n_trans, const long long* __restrict__ i0, const long long* __restrict__ i1,
        double* __restrict__ out)
{
    // rows 0..M-1 of sg hold g_j, row M holds v (for b); +1 padding avoids bank conflicts
    __shared__ double sfa[M * LDS];
    __shared__ double sg[(M + 1) * LDS];
    double acc[NACC];
    #pragma unroll
    for (int q = 0; q < NACC; ++q) acc[q] = 0.0;

    for (long long t0 = (long long)blockIdx.x * TILE; t0 < n_trans; t0 += (long long)gridDim.x * TILE) {
        __syncthreads();
        const int j = threadIdx.x;
        if (j < TILE) {
            const long long t = t0 + j;
            if (t < n_trans) {
                // transition t: frames ta -> tb (t -> t+1, or the pair i0[t] -> i1[t])
#if PAIRS
                const long long ta = i0[t], tb = i1[t];
#else
                const long long ta = t, tb = t + 1;
#endif
                // monomials r^ir y^iy env, in the row order of basis_poly_ry
                const double wt = w[t], ra = rh[ta], rb = rh[tb], ya = yh[ta], yb = yh[tb];
                double fya = env[ta], fyb = env[tb];
                int k = 0;
                for (int iy = 0; iy <= NDEG; ++iy) {
                    double fa = fya, fb = fyb;
                    for (int ir = 0; ir <= NDEG - iy; ++ir) {
#if EQ
                        // equilibrium NPq: akj = sum df_k df_j w, b = sum df_k v
                        sfa[k * LDS + j] = fb - fa;
                        sg[k * LDS + j] = (fb - fa) * wt;
#else
                        sfa[k * LDS + j] = fa;
#endif
#if EQ
#elif STABLE
                        sg[k * LDS + j] = STABLE_SIGN * (fa * wt);
#elif GAMMA_ALL
                        sg[k * LDS + j] = fb * wt - fa * (wt + gamma);
#else
                        sg[k * LDS + j] = (fb - fa * (1.0 + gamma)) * wt;
#endif
                        fa *= ra; fb *= rb; ++k;
                    }
                    fya *= ya; fyb *= yb;
                }
                sg[M * LDS + j] = v[t];
            } else {
                for (int k = 0; k < M; ++k) { sfa[k * LDS + j] = 0.0; sg[k * LDS + j] = 0.0; }
                sg[M * LDS + j] = 0.0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < NACC; ++q) {
            const int o = threadIdx.x + q * BLOCK;
            if (o < M * (M + 1)) {
                const double* pa = sfa + (o / (M + 1)) * LDS;
                const double* pg = sg + (o % (M + 1)) * LDS;
                double s = acc[q];
                for (int jj = 0; jj < TILE; ++jj) s = fma(pa[jj], pg[jj], s);
                acc[q] = s;
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NACC; ++q) {
        const int o = threadIdx.x + q * BLOCK;
        if (o < M * (M + 1)) out[(long long)blockIdx.x * (M * (M + 1)) + o] = acc[q];
    }
}
"""

_UPDATE_SRC = r"""
double s = 0.0, fy = env;
int k = 0;
for (int iy = 0; iy <= ndeg; ++iy) {
    double fr = fy;
    for (int ir = 0; ir <= ndeg - iy; ++ir) { s += a[k] * fr; fr *= rh; ++k; }
    fy *= yh;
}
const double x = r + s;
rn = x < lo ? lo : (x > hi ? hi : x);
"""

_BLOCK = 256
_NO_PAIRS = cp.zeros(1, dtype=cp.int64)  # placeholder for i0/i1 of the t -> t+1 kernel (not read)
_moment_kernels = {}
_update_kernel = cp.ElementwiseKernel(
    "float64 r, float64 rh, float64 yh, float64 env, raw float64 a, int32 ndeg, float64 lo, float64 hi",
    "float64 rn", _UPDATE_SRC, "polybasis_update")


def _moments_kernel(ndeg, stable, gamma_all_frames, stable_negative, equilibrium=False, pairs=False):
    key = (ndeg, bool(stable), bool(gamma_all_frames), bool(stable_negative), bool(equilibrium), bool(pairs))
    if key not in _moment_kernels:
        m = (ndeg + 1) * (ndeg + 2) // 2
        # largest tile of frames whose basis values fit in 46 KB of shared memory
        tile = next(t for t in (128, 64, 32, 16, 8) if (2 * m + 1) * (t + 1) * 8 <= 46 * 1024)
        nacc = -(-m * (m + 1) // _BLOCK)
        opts = (f"-DM={m}", f"-DNDEG={ndeg}", f"-DTILE={tile}", f"-DLDS={tile + 1}",
                f"-DNACC={nacc}", f"-DBLOCK={_BLOCK}", f"-DSTABLE={int(bool(stable))}",
                f"-DGAMMA_ALL={int(bool(gamma_all_frames))}",
                f"-DSTABLE_SIGN={'-1.0' if stable_negative else '1.0'}",
                f"-DEQ={int(bool(equilibrium))}", f"-DPAIRS={int(bool(pairs))}")
        _moment_kernels[key] = (cp.RawKernel(_MOMENTS_SRC, "npneq_moments", options=opts), tile)
    return _moment_kernels[key]


class PolyBasisRY:
    """The basis of `basis_poly_ry(r, y, n, fenv)`, evaluated on the fly.

    Calling it as fk(s, e) returns the columns s..e-1 as an (M, e-s) array, so
    it can stand in wherever a lazily evaluated basis is accepted.
    """

    def __init__(self, r, y, n, fenv=None):
        self.r_hat = cp.ascontiguousarray(r / cp.max(cp.abs(r)), dtype=cp.float64)
        self.y_hat = cp.ascontiguousarray(y / cp.max(cp.abs(y)), dtype=cp.float64)
        self.env = cp.ones_like(self.r_hat) if fenv is None else cp.ascontiguousarray(fenv, dtype=cp.float64)
        self.n = int(n)
        self.n_basis = (self.n + 1) * (self.n + 2) // 2

    def __call__(self, s, e):
        rh, yh, f = self.r_hat[s:e], self.y_hat[s:e], self.env[s:e]
        fk = cp.empty((self.n_basis, e - s), dtype=cp.float64)
        k = 0
        for iy in range(self.n + 1):
            fk[k] = f
            for _ in range(self.n - iy):
                cp.multiply(fk[k], rh, out=fk[k + 1])
                k += 1
            k += 1
            if iy < self.n:
                f = f * yh
        return fk

    def transition_moments(self, w, v, gamma=0.0, stable=False, gamma_all_frames=False, stable_negative=False,
                           equilibrium=False, t0=None, t1=None):
        """akj = sum_t fa_k (fb_j - fa_j (1 + gamma)) w and b_k = sum_t fa_k v, over
        the transitions t -> t+1 (w and v have length N-1).
        With gamma_all_frames=True, akj = sum_t fa_k (fb_j w - fa_j (w + gamma)).
        With stable=True, akj = sum_t fa_k fa_j w, negated if stable_negative.
        See nonparametrics.npneq for these conventions (POSSIBLE_BUG).
        With equilibrium=True (NPq), akj = sum_t df_k df_j w and b_k = sum_t df_k v,
        with df = fb - fa; gamma and the other flags are then ignored.
        With t0, t1 (int arrays of equal length), the sums run over the transitions
        t0[i] -> t1[i] instead, and w and v hold one value per pair."""
        pairs = t0 is not None
        kernel, tile = _moments_kernel(self.n, stable, gamma_all_frames, stable_negative, equilibrium, pairs)
        if pairs:
            t0 = cp.ascontiguousarray(t0, dtype=cp.int64)
            t1 = cp.ascontiguousarray(t1, dtype=cp.int64)
            n_trans = t0.shape[0]
        else:
            t0 = t1 = _NO_PAIRS
            n_trans = self.r_hat.shape[0] - 1
        n_sm = cp.cuda.Device().attributes["MultiProcessorCount"]
        blocks = max(1, min(-(-n_trans // tile), 8 * n_sm))
        m = self.n_basis
        out = cp.empty((blocks, m * (m + 1)), dtype=cp.float64)
        kernel((blocks,), (_BLOCK,),
               (self.r_hat, self.y_hat, self.env, cp.ascontiguousarray(w, dtype=cp.float64),
                cp.ascontiguousarray(v, dtype=cp.float64), cp.float64(gamma), cp.int64(n_trans), t0, t1, out))
        moments = out.sum(0).reshape(m, m + 1)
        return moments[:, :m], moments[:, m]

    def apply(self, r, al_j, lo=0.0, hi=1.0):
        """clip(r + sum_k al_k f_k, lo, hi), one pass over the frames."""
        return _update_kernel(r, self.r_hat, self.y_hat, self.env, cp.ascontiguousarray(al_j, dtype=cp.float64),
                              cp.int32(self.n), cp.float64(lo), cp.float64(hi))
