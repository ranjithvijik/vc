"""
High-performance econometric estimation engine for panel and cross-sectional models:
1. Multi-way Fixed Effects OLS via Irons-Tuck accelerated alternating projections (FWL),
   with exact degree-of-freedom adjustments for clustered and HC1 robust standard errors.
2. Multi-way Fixed Effects 2SLS (Instrumental Variables) with exact first-stage Kleibergen-Paap /
   robust Wald F-statistics and full second-stage structural-residual sandwich covariance.
3. Multinomial Probit (independent standard-normal latent utilities, matching Stata `mprobit`)
   with Fixed Effects and clustered sandwich standard errors via vectorized Gauss-Hermite quadrature.
4. Binary Probit with Fixed Effects and clustered sandwich standard errors (Table 2 Footnote 1).
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy import stats, special, sparse
from scipy.sparse.csgraph import connected_components
from scipy.optimize import minimize


@dataclass
class WaldTestResult:
    """Statsmodels-compatible Wald F-test result wrapper."""
    fvalue: float
    statistic: float
    pvalue: float
    df_num: int
    df_denom: float


class FERegressionResult:
    """
    Statsmodels-compatible regression result object supporting .params, .bse,
    .tvalues, .pvalues, .nobs, .rsquared, .rsquared_adj, .cov_params(), and .f_test().
    """

    def __init__(
        self,
        params: pd.Series,
        cov_matrix: pd.DataFrame,
        nobs: int,
        rsquared: float,
        rsquared_adj: float,
        resid: np.ndarray,
        k_fe: int = 0,
        fe_vars: Optional[List[str]] = None,
        n_clusters: Optional[int] = None,
        cov_type: str = "cluster",
        use_t: bool = False,
        df_resid: Optional[float] = None,
        first_stage_f: Optional[float] = None,
        first_stage_p: Optional[float] = None,
    ):
        self.params = params
        self.cov_matrix = cov_matrix
        self.nobs = float(nobs)
        self.rsquared = float(rsquared)
        self.rsquared_adj = float(rsquared_adj)
        self.resid = resid
        self.k_fe = int(k_fe)
        self.fe_vars = fe_vars or []
        self.n_clusters = n_clusters
        self.cov_type = cov_type
        self.use_t = use_t
        self.df_resid = float(df_resid) if df_resid is not None else float(max(nobs - len(params) - k_fe, 1))
        self.first_stage_f = first_stage_f
        self.first_stage_p = first_stage_p

        variances = np.maximum(np.diag(cov_matrix.values), 0.0)
        self.bse = pd.Series(np.sqrt(variances), index=params.index)
        with np.errstate(divide="ignore", invalid="ignore"):
            tvals = np.where(self.bse.values > 0, params.values / self.bse.values, 0.0)
        self.tvalues = pd.Series(tvals, index=params.index)

        if use_t:
            dof = float(n_clusters - 1) if (n_clusters is not None and n_clusters > 1) else self.df_resid
            pvals = 2.0 * stats.t.sf(np.abs(tvals), df=max(dof, 1.0))
        else:
            pvals = 2.0 * stats.norm.sf(np.abs(tvals))
        self.pvalues = pd.Series(pvals, index=params.index)

    def cov_params(self) -> pd.DataFrame:
        return self.cov_matrix

    def f_test(self, r_matrix: np.ndarray) -> WaldTestResult:
        R = np.atleast_2d(np.asarray(r_matrix, dtype=float))
        q = R.shape[0]
        rb = R @ self.params.values
        rvr = R @ self.cov_matrix.values @ R.T
        stat = float(rb.T @ np.linalg.pinv(rvr) @ rb) / float(q)
        dof = float(self.n_clusters - 1) if (self.n_clusters is not None and self.n_clusters > 1) else self.df_resid
        pval = float(stats.f.sf(stat, q, max(dof, 1.0)))
        return WaldTestResult(fvalue=stat, statistic=stat, pvalue=pval, df_num=q, df_denom=dof)


def _encode_categories(df: pd.DataFrame, cols: Sequence[str]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Encode categorical fixed-effect columns into contiguous 0..G-1 integer arrays and bin counts."""
    codes_list: List[np.ndarray] = []
    counts_list: List[np.ndarray] = []
    for col in cols:
        codes, _ = pd.factorize(df[col], sort=False)
        codes = codes.astype(np.int64, copy=False)
        counts = np.bincount(codes).astype(np.float64)
        codes_list.append(codes)
        counts_list.append(counts)
    return codes_list, counts_list


def compute_fe_dof(codes_list: List[np.ndarray], counts_list: List[np.ndarray]) -> int:
    """
    Compute exact column rank (absorbed degrees of freedom) of the fixed-effects design matrix.
    - 0 FEs: 0
    - 1 FE: G_1
    - 2 FEs: G_1 + G_2 - C_{12} (via exact bipartite connected components)
    - >=3 FEs: exact dense/sparse matrix rank when total levels <= 1,500, else pairwise-adjusted sum.
    """
    m = len(codes_list)
    if m == 0:
        return 0
    if m == 1:
        return int(len(counts_list[0]))
    if m == 2:
        g1, g2 = len(counts_list[0]), len(counts_list[1])
        c1, c2 = codes_list[0], codes_list[1]
        n = len(c1)
        # Bipartite adjacency matrix on (g1 + g2) vertices
        u = c1
        v = g1 + c2
        data = np.ones(2 * n, dtype=np.int8)
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        adj = sparse.coo_matrix((data, (rows, cols)), shape=(g1 + g2, g1 + g2))
        n_comp = connected_components(adj, directed=False, return_labels=False)
        return int(g1 + g2 - n_comp)

    total_levels = sum(len(c) for c in counts_list)
    n = len(codes_list[0])
    if total_levels <= 1500 and n <= 25000:
        blocks = []
        for idx, (codes, counts) in enumerate(zip(codes_list, counts_list)):
            g = len(counts)
            mat = np.zeros((n, g), dtype=np.float64)
            mat[np.arange(n), codes] = 1.0
            if idx > 0:
                mat = mat[:, 1:]
            if mat.shape[1] > 0:
                blocks.append(mat)
        D = np.column_stack(blocks)
        return int(np.linalg.matrix_rank(D))

    # Fallback for large multi-way FE (>2 FEs on huge N): subtract connected components wrt FE 0
    dof = len(counts_list[0])
    g0 = len(counts_list[0])
    c0 = codes_list[0]
    for r in range(1, m):
        gr = len(counts_list[r])
        cr = codes_list[r]
        u = c0
        v = g0 + cr
        adj = sparse.coo_matrix(
            (np.ones(2 * n, dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
            shape=(g0 + gr, g0 + gr),
        )
        n_comp = connected_components(adj, directed=False, return_labels=False)
        dof += gr - n_comp
    return int(dof)


def _sweep_demean(
    X: np.ndarray, codes_list: List[np.ndarray], counts_list: List[np.ndarray]
) -> np.ndarray:
    """One full Gauss-Seidel alternating projection sweep over all fixed effects."""
    out = X.copy()
    p = out.shape[1]
    for codes, counts in zip(codes_list, counts_list):
        g = len(counts)
        for j in range(p):
            means = np.bincount(codes, weights=out[:, j], minlength=g) / counts
            out[:, j] -= means[codes]
    return out


def demean_multiway(
    M: np.ndarray,
    codes_list: List[np.ndarray],
    counts_list: List[np.ndarray],
    tol: float = 1e-12,
    max_iter: int = 500,
) -> np.ndarray:
    """
    Project columns of M onto the orthogonal complement of the span of fixed-effect indicators,
    accelerated via Irons-Tuck vector fixed-point extrapolation.
    """
    X = np.asarray(M, dtype=np.float64).copy()
    if X.ndim == 1:
        X = X[:, None]
    if len(codes_list) == 0:
        return X
    if len(codes_list) == 1:
        return _sweep_demean(X, codes_list, counts_list)

    norm_prev = float(np.sum(X * X))
    for _ in range(max_iter):
        X1 = _sweep_demean(X, codes_list, counts_list)
        if np.max(np.abs(X1 - X)) < tol:
            return X1
        X2 = _sweep_demean(X1, codes_list, counts_list)
        if np.max(np.abs(X2 - X1)) < tol:
            return X2

        d1 = X1 - X
        d2 = X2 - X1
        dd = d2 - d1
        denom = float(np.sum(dd * dd))
        if denom > 1e-30:
            step = float(np.sum(d2 * dd)) / denom
            X_acc = X2 - step * d2
            norm_x2 = float(np.sum(X2 * X2))
            norm_acc = float(np.sum(X_acc * X_acc))
            # Projections contract L2 norm; accept extrapolated point if it contracts
            X = X_acc if norm_acc <= norm_x2 * (1.0 + 1e-8) else X2
        else:
            X = X2
        norm_prev = float(np.sum(X * X))
        if norm_prev == 0.0:
            break
    return _sweep_demean(X, codes_list, counts_list)


def _compute_sandwich_cov(
    X_score: np.ndarray,
    bread: np.ndarray,
    resid: np.ndarray,
    k_total: int,
    cov_type: str = "cluster",
    cluster_codes: Optional[np.ndarray] = None,
    n_clusters: Optional[int] = None,
) -> np.ndarray:
    """Compute HC1 or cluster-robust sandwich covariance matrix matching statsmodels conventions."""
    n, k = X_score.shape
    df_denom = max(float(n - k_total), 1.0)

    if cov_type == "cluster":
        if cluster_codes is None or n_clusters is None:
            raise ValueError("cluster_codes and n_clusters required when cov_type='cluster'.")
        G = int(n_clusters)
        S = np.zeros((G, k), dtype=np.float64)
        for j in range(k):
            S[:, j] = np.bincount(cluster_codes, weights=X_score[:, j] * resid, minlength=G)
        meat = S.T @ S
        scale = (float(G) / max(float(G - 1), 1.0)) * (float(n - 1) / df_denom)
        return scale * (bread @ meat @ bread)

    if cov_type.upper() == "HC1":
        meat = (X_score * (resid[:, None] ** 2)).T @ X_score
        scale = float(n) / df_denom
        return scale * (bread @ meat @ bread)

    # Homoskedastic fallback
    sigma2 = float(resid @ resid) / df_denom
    return sigma2 * bread


def fit_ols_fe(
    df: pd.DataFrame,
    dep_var: str,
    rhs_vars: List[str],
    fe_vars: Optional[List[str]] = None,
    cluster_var: Optional[str] = None,
    cov_type: str = "cluster",
    add_intercept_if_no_fe: bool = True,
    use_t: bool = False,
) -> FERegressionResult:
    """
    Estimate linear regression with multi-way fixed effects and clustered or HC1 robust SEs.
    Produces identical point estimates, adjusted R^2, and standard errors to dummy-variable OLS.
    """
    fe_vars = list(fe_vars or [])
    needed = list(dict.fromkeys([dep_var] + list(rhs_vars) + fe_vars + ([cluster_var] if cluster_var else [])))
    sub = df[needed].dropna()
    n = len(sub)
    if n == 0:
        raise ValueError(f"No valid non-missing observations for dep_var='{dep_var}'.")

    y = sub[dep_var].to_numpy(dtype=np.float64)
    X_cols = list(rhs_vars)
    X = sub[X_cols].to_numpy(dtype=np.float64)

    if len(fe_vars) > 0:
        codes_list, counts_list = _encode_categories(sub, fe_vars)
        k_fe = compute_fe_dof(codes_list, counts_list)
        M_tilde = demean_multiway(np.column_stack([y, X]), codes_list, counts_list)
        y_tilde = M_tilde[:, 0]
        X_tilde = M_tilde[:, 1:]
    else:
        k_fe = 0
        y_tilde = y.copy()
        if add_intercept_if_no_fe:
            X_tilde = np.column_stack([np.ones(n, dtype=np.float64), X])
            X_cols = ["Intercept"] + X_cols
        else:
            X_tilde = X.copy()

    # Detect any regressor completely absorbed by fixed effects (e.g. annual main effect with QY FE)
    col_norms = np.sqrt(np.sum(X_tilde ** 2, axis=0))
    orig_norms = np.maximum(np.sqrt(np.sum((X_tilde if len(fe_vars) == 0 else X - X.mean(axis=0)) ** 2, axis=0)), 1.0)
    keep_mask = (col_norms / orig_norms) > 1e-9
    if not np.all(keep_mask):
        X_tilde = X_tilde[:, keep_mask]
        X_cols = [c for c, keep in zip(X_cols, keep_mask) if keep]

    k_x = X_tilde.shape[1]
    k_total = k_x + k_fe

    XtX = X_tilde.T @ X_tilde
    bread = np.linalg.pinv(XtX)
    beta = bread @ (X_tilde.T @ y_tilde)
    resid = y_tilde - X_tilde @ beta

    ssr = float(resid @ resid)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    r2_adj = 1.0 - (ssr / max(float(n - k_total), 1.0)) / (sst / max(float(n - 1), 1.0)) if sst > 0 else 0.0

    cluster_codes = None
    n_clusters = None
    if cov_type == "cluster" and cluster_var is not None:
        c_codes, _ = pd.factorize(sub[cluster_var], sort=False)
        cluster_codes = c_codes.astype(np.int64, copy=False)
        n_clusters = int(cluster_codes.max() + 1)

    V = _compute_sandwich_cov(
        X_score=X_tilde,
        bread=bread,
        resid=resid,
        k_total=k_total,
        cov_type=cov_type if (cov_type != "cluster" or cluster_var is not None) else "HC1",
        cluster_codes=cluster_codes,
        n_clusters=n_clusters,
    )

    params_s = pd.Series(beta, index=X_cols)
    cov_df = pd.DataFrame(V, index=X_cols, columns=X_cols)
    return FERegressionResult(
        params=params_s,
        cov_matrix=cov_df,
        nobs=n,
        rsquared=r2,
        rsquared_adj=r2_adj,
        resid=resid,
        k_fe=k_fe,
        fe_vars=fe_vars,
        n_clusters=n_clusters,
        cov_type=cov_type,
        use_t=use_t,
    )


def fit_iv_2sls_fe(
    df: pd.DataFrame,
    dep_var: str,
    endog_var: str,
    instrument_vars: List[str],
    exog_vars: List[str],
    fe_vars: Optional[List[str]] = None,
    cluster_var: Optional[str] = None,
    cov_type: str = "HC1",
    use_t: bool = False,
) -> Tuple[FERegressionResult, FERegressionResult]:
    """
    Estimate fixed-effects Two-Stage Least Squares (2SLS), returning
    (first_stage_result, second_stage_result).
    """
    fe_vars = list(fe_vars or [])
    inst_cols = list(instrument_vars)
    exog_cols = list(exog_vars)
    needed = list(
        dict.fromkeys(
            [dep_var, endog_var] + inst_cols + exog_cols + fe_vars + ([cluster_var] if cluster_var else [])
        )
    )
    sub = df[needed].dropna()
    n = len(sub)
    if n == 0:
        raise ValueError(f"No valid observations for 2SLS dep_var='{dep_var}'.")

    y = sub[dep_var].to_numpy(dtype=np.float64)
    x_endog = sub[endog_var].to_numpy(dtype=np.float64)
    Z_excl = sub[inst_cols].to_numpy(dtype=np.float64)
    X_exog = sub[exog_cols].to_numpy(dtype=np.float64) if len(exog_cols) > 0 else np.empty((n, 0))

    codes_list, counts_list = _encode_categories(sub, fe_vars)
    k_fe = compute_fe_dof(codes_list, counts_list)

    all_mat = np.column_stack([y, x_endog, Z_excl, X_exog])
    tilde = demean_multiway(all_mat, codes_list, counts_list)

    y_t = tilde[:, 0]
    x_endog_t = tilde[:, 1]
    q_inst = len(inst_cols)
    Z_excl_t = tilde[:, 2 : 2 + q_inst]
    X_exog_t = tilde[:, 2 + q_inst :]

    cluster_codes = None
    n_clusters = None
    if cov_type == "cluster" and cluster_var is not None:
        c_codes, _ = pd.factorize(sub[cluster_var], sort=False)
        cluster_codes = c_codes.astype(np.int64, copy=False)
        n_clusters = int(cluster_codes.max() + 1)

    eff_cov = cov_type if (cov_type != "cluster" or cluster_var is not None) else "HC1"

    # --- First stage ---
    Z_full = np.column_stack([Z_excl_t, X_exog_t])
    fs_names = inst_cols + exog_cols
    k_total_fs = Z_full.shape[1] + k_fe
    bread_fs = np.linalg.pinv(Z_full.T @ Z_full)
    pi_hat = bread_fs @ (Z_full.T @ x_endog_t)
    x_endog_hat_t = Z_full @ pi_hat
    resid_fs = x_endog_t - x_endog_hat_t

    ssr_fs = float(resid_fs @ resid_fs)
    sst_fs = float(np.sum((x_endog - x_endog.mean()) ** 2))
    r2_fs = 1.0 - ssr_fs / sst_fs if sst_fs > 0 else 0.0
    r2_adj_fs = 1.0 - (ssr_fs / max(float(n - k_total_fs), 1.0)) / (sst_fs / max(float(n - 1), 1.0))

    V_fs = _compute_sandwich_cov(
        X_score=Z_full,
        bread=bread_fs,
        resid=resid_fs,
        k_total=k_total_fs,
        cov_type=eff_cov,
        cluster_codes=cluster_codes,
        n_clusters=n_clusters,
    )

    fs_result = FERegressionResult(
        params=pd.Series(pi_hat, index=fs_names),
        cov_matrix=pd.DataFrame(V_fs, index=fs_names, columns=fs_names),
        nobs=n,
        rsquared=r2_fs,
        rsquared_adj=r2_adj_fs,
        resid=resid_fs,
        k_fe=k_fe,
        fe_vars=fe_vars,
        n_clusters=n_clusters,
        cov_type=eff_cov,
        use_t=use_t,
    )

    # First-stage excluded-instruments F-test
    R = np.zeros((q_inst, len(fs_names)), dtype=np.float64)
    for idx in range(q_inst):
        R[idx, idx] = 1.0
    f_res = fs_result.f_test(R)
    fs_result.first_stage_f = f_res.fvalue
    fs_result.first_stage_p = f_res.pvalue

    # --- Second stage ---
    X_hat = np.column_stack([x_endog_hat_t, X_exog_t])
    X_actual = np.column_stack([x_endog_t, X_exog_t])
    ss_names = [endog_var] + exog_cols
    k_total_ss = X_actual.shape[1] + k_fe

    bread_ss = np.linalg.pinv(X_hat.T @ X_hat)
    beta_2sls = bread_ss @ (X_hat.T @ y_t)
    # Structural residual uses ACTUAL endogenous variable
    resid_ss = y_t - X_actual @ beta_2sls

    ssr_ss = float(resid_ss @ resid_ss)
    sst_ss = float(np.sum((y - y.mean()) ** 2))
    r2_ss = 1.0 - ssr_ss / sst_ss if sst_ss > 0 else 0.0
    r2_adj_ss = 1.0 - (ssr_ss / max(float(n - k_total_ss), 1.0)) / (sst_ss / max(float(n - 1), 1.0))

    V_ss = _compute_sandwich_cov(
        X_score=X_hat,
        bread=bread_ss,
        resid=resid_ss,
        k_total=k_total_ss,
        cov_type=eff_cov,
        cluster_codes=cluster_codes,
        n_clusters=n_clusters,
    )

    ss_result = FERegressionResult(
        params=pd.Series(beta_2sls, index=ss_names),
        cov_matrix=pd.DataFrame(V_ss, index=ss_names, columns=ss_names),
        nobs=n,
        rsquared=r2_ss,
        rsquared_adj=r2_adj_ss,
        resid=resid_ss,
        k_fe=k_fe,
        fe_vars=fe_vars,
        n_clusters=n_clusters,
        cov_type=eff_cov,
        use_t=use_t,
        first_stage_f=f_res.fvalue,
        first_stage_p=f_res.pvalue,
    )
    return fs_result, ss_result


def _mprobit_loglik_and_grad_v(
    V_nonbase: np.ndarray,
    y_idx: np.ndarray,
    gh_z: np.ndarray,
    gh_w: np.ndarray,
    chunk_size: int = 65_000,
    compute_hess: bool = False,
):
    """
    Evaluate independent-error Multinomial Probit (`mprobit`) log-likelihood, per-observation
    gradient d(log P_i)/d(V_{i, nonbase}), and optional exact analytic negative Hessian
    -d^2(log P_i)/(dV_{i,m} dV_{i,m'}) in a single chunked 1D Gauss-Hermite quadrature pass.

    Latent utility: U_{i,j} = V_{i,j} + eps_{i,j}, eps_{i,j} ~ i.i.d. N(0, 1) for j = 0..J-1,
    with base outcome J-1 normalized to V_{i, J-1} = 0.
    """
    n, jm1 = V_nonbase.shape
    J = jm1 + 1
    total_ll = 0.0
    grad_v = np.zeros((n, jm1), dtype=np.float64)
    hess_v = np.zeros((n, jm1, jm1), dtype=np.float64) if compute_hess else None

    other_cols = [np.array([k for k in range(J) if k != c], dtype=np.int64) for c in range(J)]
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m = end - start
        V_full = np.zeros((m, J), dtype=np.float64)
        V_full[:, :jm1] = V_nonbase[start:end]
        yc = y_idx[start:end]

        row_idx = np.arange(m)
        v_chosen = V_full[row_idx, yc]

        others_mat = np.empty((m, jm1), dtype=np.int64)
        for c in range(J):
            mask = yc == c
            if np.any(mask):
                others_mat[mask] = other_cols[c]
        v_others = V_full[row_idx[:, None], others_mat]
        diff = v_chosen[:, None] - v_others  # (m, J-1)

        arg = diff[:, :, None] + gh_z[None, None, :]  # (m, J-1, Q)
        cdf = np.clip(special.ndtr(arg), 1e-300, 1.0)
        pdf = inv_sqrt_2pi * np.exp(-0.5 * (arg ** 2))

        log_prod = np.sum(np.log(cdf), axis=1)  # (m, Q)
        prod_all = np.exp(log_prod)  # (m, Q)
        prob = np.clip(prod_all @ gh_w, 1e-300, 1.0)  # (m,)
        total_ll += float(np.sum(np.log(prob)))

        norm_w = (prod_all * gh_w[None, :]) / prob[:, None]  # (m, Q)
        ratio = pdf / cdf  # (m, J-1, Q)
        w_ratio = norm_w[:, None, :] * ratio  # (m, J-1, Q)
        dlogp_ddiff = np.sum(w_ratio, axis=2)  # (m, J-1)

        g_full = np.zeros((m, J), dtype=np.float64)
        g_full[row_idx, yc] += np.sum(dlogp_ddiff, axis=1)
        for r in range(jm1):
            g_full[row_idx, others_mat[:, r]] -= dlogp_ddiff[:, r]
        grad_v[start:end] = g_full[:, :jm1]

        if compute_hess:
            H_diff = np.empty((m, jm1, jm1), dtype=np.float64)
            for r in range(jm1):
                H_diff[:, r, r] = (dlogp_ddiff[:, r] ** 2) + np.sum(w_ratio[:, r, :] * arg[:, r, :], axis=1)
                for s in range(r + 1, jm1):
                    val_rs = (dlogp_ddiff[:, r] * dlogp_ddiff[:, s]) - np.sum(w_ratio[:, r, :] * ratio[:, s, :], axis=1)
                    H_diff[:, r, s] = val_rs
                    H_diff[:, s, r] = val_rs

            H_full_v = np.zeros((m, J, J), dtype=np.float64)
            row_sums = np.sum(H_diff, axis=2)
            H_full_v[row_idx, yc, yc] = np.sum(row_sums, axis=1)
            for r in range(jm1):
                o_r = others_mat[:, r]
                H_full_v[row_idx, yc, o_r] = -row_sums[:, r]
                H_full_v[row_idx, o_r, yc] = -row_sums[:, r]
                for s in range(jm1):
                    H_full_v[row_idx, o_r, others_mat[:, s]] = H_diff[:, r, s]
            hess_v[start:end] = H_full_v[:, :jm1, :jm1]

    if compute_hess:
        return total_ll, grad_v, hess_v
    return total_ll, grad_v


def _build_sparse_fe_design(
    sub: pd.DataFrame, rhs_vars: List[str], fe_vars: List[str]
) -> Tuple[sparse.csc_matrix, List[str], int]:
    """Build sparse CSC design matrix [Intercept, rhs_vars, FE_dummies] without dense FE expansion."""
    n = len(sub)
    x_main = sub[list(rhs_vars)].to_numpy(dtype=np.float64)
    col_names = ["Intercept"] + list(rhs_vars)
    k_main = 1 + len(rhs_vars)

    sparse_blocks = [sparse.csc_matrix(np.column_stack([np.ones(n, dtype=np.float64), x_main]))]
    row_arange = np.arange(n, dtype=np.int64)
    for fe_col in fe_vars:
        codes, uniques = pd.factorize(sub[fe_col], sort=True)
        codes = codes.astype(np.int64, copy=False)
        g = len(uniques)
        if g > 1:
            mask = codes > 0
            d_csc = sparse.csc_matrix(
                (np.ones(int(np.sum(mask)), dtype=np.float64), (row_arange[mask], codes[mask] - 1)),
                shape=(n, g - 1),
            )
            sparse_blocks.append(d_csc)
            col_names.extend([f"{fe_col}_{u}" for u in uniques[1:]])

    X_csc = sparse.hstack(sparse_blocks, format="csc")
    return X_csc, col_names, k_main


def fit_multinomial_probit_fe(
    df: pd.DataFrame,
    outcome_col: str,
    rhs_vars: List[str],
    fe_vars: Optional[List[str]] = None,
    cluster_var: Optional[str] = None,
    base_outcome: int = 4,
    nonbase_outcomes: Sequence[int] = (1, 2, 3),
    outcome_labels: Optional[Dict[int, str]] = None,
    n_quad: int = 15,
    drop_separated_fe: bool = True,
) -> Dict[str, Any]:
    """
    Estimate Multinomial Probit (`mprobit`) with Fixed Effects and cluster-robust standard errors
    using sparse-design Exact Damped Newton-Raphson and 1D Gauss-Hermite quadrature.
    Base category utility is normalized to 0; each choice equation has i.i.d. N(0, 1) latent shock.
    """
    fe_vars = list(fe_vars or [])
    all_outcomes = list(nonbase_outcomes) + [base_outcome]
    needed = list(dict.fromkeys([outcome_col] + list(rhs_vars) + fe_vars + ([cluster_var] if cluster_var else [])))
    sub = df[needed].dropna().copy()
    sub = sub[sub[outcome_col].isin(all_outcomes)].copy()

    if drop_separated_fe and len(fe_vars) > 0:
        for fe_col in fe_vars:
            nunique_y = sub.groupby(fe_col, observed=True)[outcome_col].transform("nunique")
            sub = sub[nunique_y > 1].copy()

    sub = sub.reset_index(drop=True)
    n = len(sub)
    jm1 = len(nonbase_outcomes)

    outcome_map = {val: idx for idx, val in enumerate(nonbase_outcomes)}
    outcome_map[base_outcome] = jm1
    y_idx = sub[outcome_col].map(outcome_map).to_numpy(dtype=np.int64)

    X_csc, col_names, k_main = _build_sparse_fe_design(sub, list(rhs_vars), fe_vars)
    X_dense = X_csc.toarray()
    K = X_dense.shape[1]

    # Gauss-Hermite nodes for N(0, 1): z = sqrt(2)*x_gh, weight = w_gh / sqrt(pi)
    gh_x, gh_raw_w = np.polynomial.hermite.hermgauss(n_quad)
    gh_z = np.sqrt(2.0) * gh_x
    gh_w = gh_raw_w / np.sqrt(np.pi)

    # Tiny boundary stabilization ONLY on FE dummy parameters (zero penalty on Intercept & rhs_vars!)
    fe_penalty_mask = np.zeros((K, jm1), dtype=np.float64)
    if K > k_main:
        fe_penalty_mask[k_main:, :] = 1e-4

    # Warm-start via closed-form ridge OLS on Gram matrix
    XtX_dense = (X_dense.T @ X_dense) + 1.0 * np.eye(K)
    B = np.zeros((K, jm1), dtype=np.float64)
    for m in range(jm1):
        ym = (y_idx == m).astype(np.float64)
        pm = max(float(np.mean(ym)), 0.01)
        target = special.ndtri(np.clip(pm, 0.005, 0.995)) * 1.15 + (ym - pm) / max(pm * (1.0 - pm), 0.04) * 0.22
        B[:, m] = np.linalg.solve(XtX_dense, X_dense.T @ target)

    dim = jm1 * K
    converged = False

    def eval_obj_grad_hess(B_mat: np.ndarray, need_hess: bool = False):
        V_mat = np.clip(X_dense @ B_mat, -12.0, 12.0)
        if need_hess:
            ll_val, gv, hv = _mprobit_loglik_and_grad_v(
                V_mat, y_idx, gh_z, gh_w, chunk_size=65_000, compute_hess=True
            )
        else:
            ll_val, gv = _mprobit_loglik_and_grad_v(
                V_mat, y_idx, gh_z, gh_w, chunk_size=65_000, compute_hess=False
            )
            hv = None
        pen_val = 0.5 * float(np.sum(fe_penalty_mask * (B_mat ** 2)))
        gB = -(X_dense.T @ gv) + fe_penalty_mask * B_mat
        return -ll_val + pen_val, gB, V_mat, gv, hv

    obj, grad_B, V_cur, grad_v_cur, H_v_cur = eval_obj_grad_hess(B, need_hess=True)

    for _ in range(12):
        grad_flat = grad_B.T.ravel()
        if np.max(np.abs(grad_B[:k_main, :])) < 1e-4 and np.max(np.abs(grad_flat)) < 1e-2:
            converged = True
            break

        if H_v_cur is None:
            _, _, _, grad_v_cur, H_v_cur = eval_obj_grad_hess(B, need_hess=True)

        H_full = np.zeros((dim, dim), dtype=np.float64)
        for m in range(jm1):
            for mp in range(m, jm1):
                w = H_v_cur[:, m, mp]
                blk = X_dense.T @ (w[:, None] * X_dense)
                if m == mp:
                    blk[np.arange(K), np.arange(K)] += fe_penalty_mask[:, m] + 1e-5
                r0, r1 = m * K, (m + 1) * K
                c0, c1 = mp * K, (mp + 1) * K
                H_full[r0:r1, c0:c1] = blk
                if m != mp:
                    H_full[c0:c1, r0:r1] = blk.T

        delta_flat = np.linalg.solve(H_full, grad_flat)
        delta_B = delta_flat.reshape((jm1, K)).T

        # Backtracking line search (gradient-only evaluations; Hessian computed only when accepted)
        alpha = 1.0
        accepted = False
        directional = float(np.sum(grad_flat * delta_flat))
        for _ls in range(8):
            B_try = B - alpha * delta_B
            obj_try, grad_try, V_try, gv_try, _ = eval_obj_grad_hess(B_try, need_hess=False)
            if obj_try <= obj - 1e-4 * alpha * max(directional, 0.0):
                B, obj, grad_B, V_cur, grad_v_cur, H_v_cur = B_try, obj_try, grad_try, V_try, gv_try, None
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        if alpha * np.max(np.abs(delta_B[:k_main, :])) < 1e-5:
            converged = True
            break

    # Final exact analytic Hessian at MLE for cluster-robust sandwich covariance
    V_hat = np.clip(X_dense @ B, -12.0, 12.0)
    ll_final, grad_v_hat, H_v = _mprobit_loglik_and_grad_v(
        V_hat, y_idx, gh_z, gh_w, chunk_size=65_000, compute_hess=True
    )

    H_full = np.zeros((dim, dim), dtype=np.float64)
    for m in range(jm1):
        for mp in range(m, jm1):
            w = H_v[:, m, mp]
            blk = X_dense.T @ (w[:, None] * X_dense)
            if m == mp and K > k_main:
                blk[k_main:, k_main:] += np.diag(fe_penalty_mask[k_main:, m])
            r0, r1 = m * K, (m + 1) * K
            c0, c1 = mp * K, (mp + 1) * K
            H_full[r0:r1, c0:c1] = blk
            if m != mp:
                H_full[c0:c1, r0:r1] = blk.T

    H_inv = np.linalg.pinv(H_full)

    if cluster_var is not None:
        c_codes, _ = pd.factorize(sub[cluster_var], sort=False)
        c_codes = c_codes.astype(np.int64, copy=False)
        G = int(c_codes.max() + 1)
        S = np.zeros((G, dim), dtype=np.float64)
        C_mat = sparse.csr_matrix(
            (np.ones(n, dtype=np.float64), (c_codes, np.arange(n))), shape=(G, n)
        )
        for m in range(jm1):
            S[:, m * K : (m + 1) * K] = (C_mat @ X_csc.multiply(grad_v_hat[:, m][:, None])).toarray()
        scale_c = float(G) / max(float(G - 1), 1.0)
        V_full = scale_c * (H_inv @ (S.T @ S) @ H_inv)
    else:
        G = None
        meat = np.zeros((dim, dim), dtype=np.float64)
        for m in range(jm1):
            for mp in range(m, jm1):
                w_sc = grad_v_hat[:, m] * grad_v_hat[:, mp]
                blk_m = (X_csc.T.multiply(w_sc) @ X_csc).toarray()
                r0, r1 = m * K, (m + 1) * K
                c0, c1 = mp * K, (mp + 1) * K
                meat[r0:r1, c0:c1] = blk_m
                if m != mp:
                    meat[c0:c1, r0:r1] = blk_m.T
        V_full = H_inv @ meat @ H_inv

    labels = [
        outcome_labels.get(out_val, f"Outcome_{out_val}") if outcome_labels else f"Outcome_{out_val}"
        for out_val in nonbase_outcomes
    ]
    focus_names = col_names[:k_main]
    params_mat = np.zeros((k_main, jm1), dtype=np.float64)
    bse_mat = np.zeros((k_main, jm1), dtype=np.float64)
    for m in range(jm1):
        params_mat[:, m] = B[:k_main, m]
        diag_v = np.maximum(np.diag(V_full[m * K : m * K + k_main, m * K : m * K + k_main]), 0.0)
        bse_mat[:, m] = np.sqrt(diag_v)

    t_mat = np.where(bse_mat > 0, params_mat / bse_mat, 0.0)
    p_mat = 2.0 * stats.norm.sf(np.abs(t_mat))

    # Also extract full (jm1 * k_main, jm1 * k_main) focus covariance block for cross-choice Wald tests
    focus_idx = []
    focus_multi_names = []
    for m, lbl in enumerate(labels):
        for j_col, fn in enumerate(focus_names):
            focus_idx.append(m * K + j_col)
            focus_multi_names.append(f"{lbl}:{fn}")
    V_focus = pd.DataFrame(
        V_full[np.ix_(focus_idx, focus_idx)], index=focus_multi_names, columns=focus_multi_names
    )

    return {
        "params": pd.DataFrame(params_mat, index=focus_names, columns=labels),
        "bse": pd.DataFrame(bse_mat, index=focus_names, columns=labels),
        "tvalues": pd.DataFrame(t_mat, index=focus_names, columns=labels),
        "pvalues": pd.DataFrame(p_mat, index=focus_names, columns=labels),
        "cov_focus": V_focus,
        "nobs": n,
        "loglik": ll_final,
        "converged": bool(converged or np.max(np.abs(grad_B[:k_main, :])) < 1e-3),
        "n_clusters": G,
        "fe_vars": fe_vars,
        "full_params": pd.DataFrame(B, index=col_names, columns=labels),
    }


def fit_binary_probit_fe(
    df: pd.DataFrame,
    dep_var: str,
    rhs_vars: List[str],
    fe_vars: Optional[List[str]] = None,
    cluster_var: Optional[str] = None,
) -> FERegressionResult:
    """
    Estimate closed-form Binary Probit with Fixed Effects and cluster-robust standard errors
    via sparse Exact Newton-Raphson (replicating Table 2 Footnote 1: 'results are similar with probit').
    """
    fe_vars = list(fe_vars or [])
    needed = list(dict.fromkeys([dep_var] + list(rhs_vars) + fe_vars + ([cluster_var] if cluster_var else [])))
    sub = df[needed].dropna().copy()
    for fe_col in fe_vars:
        nunique_y = sub.groupby(fe_col, observed=True)[dep_var].transform("nunique")
        sub = sub[nunique_y > 1].copy()
    sub = sub.reset_index(drop=True)
    n = len(sub)

    y = sub[dep_var].to_numpy(dtype=np.float64)
    X_csc, col_names, k_main = _build_sparse_fe_design(sub, list(rhs_vars), fe_vars)
    K = X_csc.shape[1]

    # Warm-start via linear probability model scaled to probit index
    p_bar = float(np.clip(np.mean(y), 0.01, 0.99))
    phi_bar = max(float(stats.norm.pdf(special.ndtri(p_bar))), 0.05)
    XtX = (X_csc.T @ X_csc).toarray() + 0.5 * np.eye(K)
    beta = np.linalg.solve(XtX, X_csc.T @ ((y - p_bar) / phi_bar))
    beta[0] += special.ndtri(p_bar)

    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    def probit_eval(b_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        eta = np.clip(X_csc @ b_vec, -12.0, 12.0)
        p = np.clip(special.ndtr(eta), 1e-15, 1.0 - 1e-15)
        phi = inv_sqrt_2pi * np.exp(-0.5 * (eta ** 2))
        ll = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        score_i = np.where(y > 0.5, phi / p, -phi / (1.0 - p))
        hess_w = score_i * (score_i + eta)
        return -ll, score_i, np.maximum(hess_w, 1e-12)

    neg_ll, score_i, hess_w = probit_eval(beta)
    for _ in range(20):
        grad = -(X_csc.T @ score_i)
        if np.max(np.abs(grad)) < 1e-7:
            break
        H = (X_csc.T.multiply(hess_w) @ X_csc).toarray()
        H[np.arange(K), np.arange(K)] += 1e-9
        delta = np.linalg.solve(H, grad)
        alpha = 1.0
        for _ls in range(10):
            b_try = beta - alpha * delta
            nll_try, sc_try, hw_try = probit_eval(b_try)
            if nll_try <= neg_ll + 1e-9:
                beta, neg_ll, score_i, hess_w = b_try, nll_try, sc_try, hw_try
                break
            alpha *= 0.5
        if alpha * np.max(np.abs(delta)) < 1e-8:
            break

    H_final = (X_csc.T.multiply(hess_w) @ X_csc).toarray()
    H_inv = np.linalg.pinv(H_final)

    if cluster_var is not None:
        c_codes, _ = pd.factorize(sub[cluster_var], sort=False)
        c_codes = c_codes.astype(np.int64, copy=False)
        G = int(c_codes.max() + 1)
        C_mat = sparse.csr_matrix((np.ones(n, dtype=np.float64), (c_codes, np.arange(n))), shape=(G, n))
        S = (C_mat @ X_csc.multiply(score_i[:, None])).toarray()
        scale_p = (float(G) / max(float(G - 1), 1.0)) * (float(n - 1) / max(float(n - K), 1.0))
        V_full = scale_p * (H_inv @ (S.T @ S) @ H_inv)
    else:
        G = None
        meat = (X_csc.T.multiply(score_i ** 2) @ X_csc).toarray()
        V_full = H_inv @ meat @ H_inv

    focus_names = col_names[:k_main]
    p_s = pd.Series(beta[:k_main], index=focus_names)
    cov_df = pd.DataFrame(V_full[:k_main, :k_main], index=focus_names, columns=focus_names)
    res_obj = FERegressionResult(
        params=p_s,
        cov_matrix=cov_df,
        nobs=n,
        rsquared=np.nan,
        rsquared_adj=np.nan,
        resid=np.array([]),
        k_fe=K - k_main,
        fe_vars=fe_vars,
        n_clusters=G,
        cov_type="cluster" if cluster_var else "HC1",
    )
    # Attach Average Marginal Effects (AME = mean(phi(X*beta)) * beta_j) for direct comparison with LPM OLS
    eta_hat = np.clip(X_csc @ beta, -12.0, 12.0)
    mean_phi = float(np.mean(inv_sqrt_2pi * np.exp(-0.5 * (eta_hat ** 2))))
    res_obj.ame = p_s * mean_phi
    res_obj.ame_bse = res_obj.bse * mean_phi
    return res_obj
