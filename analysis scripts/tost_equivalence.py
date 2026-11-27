"""Enriched vs non-enriched V-J groups: entropy and flexibility metrics, box plots, Cliff's delta, Mann-Whitney and TOST equivalence.

Metrics (H_MM = Miller-Madow corrected Shannon entropy):
KMER_BETA_ENTROPY   3-mer H_MM of CDR3b (trimmed)            VJ_ALPHA_ENTROPY    H_MM of the paired alpha V-J labels
FLEX                CDR3b position flexibility ratio         LEN_ALPHA_ENTROPY   H_MM of the paired CDR3a lengths
KMER_ALPHA_ENTROPY  3-mer H_MM of the paired CDR3a (same k and trimming as KMER_BETA_ENTROPY).

Cached tables carry a hash of their inputs (parameters and data) in the file name, so a cache is only reused for the same inputs.

One V-J group = one data point. Per epitope x metric x subsample size n:
- Cliff's delta = 2U/(n1 n2) - 1, enriched vs non-enriched, with percentile-bootstrap CIs over the V-J groups;
- two-sided Mann-Whitney U (difference);
- TOST on delta with margin +-0.33 (Romano et al. 2006: |delta| < 0.33 is at most a "small" effect): the p-value is the
  larger of the two one-sided bootstrap p-values (H0: delta <= -margin, H0: delta >= +margin; +1 smoothing).
Holm-Sidak across the epitopes within each source x n x metric, for both tests. The per-group tables are those of
equal_n_table (epitope and naive repertoire both subsampled to n TCRs, mean over n_draws draws);
the box plots are drawn by panel_figure, the sensitivity figure by plot_sensitivity.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import zlib
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

import cdr3_overall_flexibility_ratio as cdr3_flex
import kmer_cdr3_shannon_analysis as kd

KMER_BETA_ENTROPY = "kmer_trimmed_shannon_entropy_corrected"
VJ_ALPHA_ENTROPY = "paired_shannon_entropy_corrected"
LEN_ALPHA_ENTROPY = "paired_cdr3_len_shannon_entropy_corrected"
KMER_ALPHA_ENTROPY = "paired_cdr3a_kmer_trimmed_shannon_entropy_corrected"
ENTROPY_COLS = [KMER_BETA_ENTROPY, VJ_ALPHA_ENTROPY, LEN_ALPHA_ENTROPY, KMER_ALPHA_ENTROPY]
ROW_HEIGHT = 1.74        # inches per panel row
LABEL_SHIFT = 0.06       # inches each x tick label of a box pair is moved sideways (non-enriched left, enriched right)
GROUP_NAME = "β-VJ"      # what the groups are, in the "enriched" box label
MIN_GROUPS = 3          # fewer V-J groups than this in either arm: no test

MARGIN = 0.33                      # equivalence margin on Cliff's delta
ALPHA = 0.05
N_BOOT = 10_000                    # bootstrap resamples of the V-J groups
EQ_LABEL, NE_LABEL = "≈", "≉"      # equivalent (TOST) / not shown to be equivalent
KEYS = ["epitope", "trb_vj", "enrichment_group"]
GROUPS = ("Enriched", "Non-enriched")
FLEX = "overall_flexibility_ratio"

METRICS = {                        # column -> axis label of the sensitivity figure
    KMER_BETA_ENTROPY: "3-mer H_MM, CDR3β [2:-3]",
    VJ_ALPHA_ENTROPY: "H_MM, paired α-VJ",
    LEN_ALPHA_ENTROPY: "H_MM, paired CDR3α length",
    KMER_ALPHA_ENTROPY: "3-mer H_MM, CDR3α [2:-3]",
    FLEX: "CDR3β position flexibility ratio",     # epitope-specific only (the ratio is epitope / naive); last, so the seeds of the others stay
}
ROW_ORDER = (KMER_BETA_ENTROPY, FLEX, VJ_ALPHA_ENTROPY, LEN_ALPHA_ENTROPY, KMER_ALPHA_ENTROPY)   # order of the rows of the figures
YLABELS = {                        # column -> y label of the box plots
    KMER_BETA_ENTROPY: "Entropy $H_{MM}$ 3mer\nCDR3β [2 : -3]",
    FLEX: "CDR3β position\nflexibility ratio",
    VJ_ALPHA_ENTROPY: "Entropy $H_{MM}$\n(paired α-VJ)",
    LEN_ALPHA_ENTROPY: "Entropy $H_{MM}$\n(paired CDR3α-len)",
    KMER_ALPHA_ENTROPY: "Entropy $H_{MM}$ 3mer\nCDR3α [2 : -3]",
}


# ---------------------------------------------------------------------------------------------
# Per-group tables
# ---------------------------------------------------------------------------------------------
def corrected_entropy(values) -> float:
    return kd.corrected_shannon_entropy_from_values(list(values))


def paired_len_entropy(frame: pd.DataFrame) -> pd.DataFrame:
    """LEN_ALPHA_ENTROPY per epitope x V-J group from rows with annotated_specificity, trb_vj and cdr3a_aa_len."""
    return (
        frame.groupby(["annotated_specificity", "trb_vj"])["cdr3a_aa_len"].agg(corrected_entropy)
        .rename(LEN_ALPHA_ENTROPY).reset_index().rename(columns={"annotated_specificity": "epitope"})
    )


def alpha_kmer_entropy(frame: pd.DataFrame, k=3, trim_start=2, trim_end=3) -> pd.DataFrame:
    """3-mer H_MM of the paired CDR3a per epitope x V-J group (of the beta chain), same k and trimming as KMER_BETA_ENTROPY.

    Rows need annotated_specificity, trb_vj and cdr3a_aa.
    """
    return (
        frame.groupby(["annotated_specificity", "trb_vj"])["cdr3a_aa"]
        .agg(lambda s: corrected_entropy(kd.extract_kmers_from_sequences(s, k=k, start=trim_start, end=trim_end)))
        .rename(KMER_ALPHA_ENTROPY).reset_index().rename(columns={"annotated_specificity": "epitope"})
    )


def equal_n_table(obs, df_epi_rows, df_naive_rows, n0, k=3, trim_start=2, trim_end=3, n_draws=25, seed=0):
    """The four entropy columns (ENTROPY_COLS) with the epitope and the naive repertoire both subsampled to n0 rows (mean over n_draws draws).

    Only epitope x V-J groups with at least n0 rows in both repertoires are kept.
    """
    rng = np.random.default_rng(seed)
    epi = {key: g for key, g in df_epi_rows.groupby(["annotated_specificity", "trb_vj"])}
    nav = {vj: g for vj, g in df_naive_rows.groupby("trb_vj")}

    def panels(g, idx):
        kmers = lambda col: kd.extract_kmers_from_sequences(g[col].to_numpy()[idx], k=k, start=trim_start, end=trim_end)
        return [corrected_entropy(kmers("cdr3b_aa")), corrected_entropy(g["tra_vj"].to_numpy()[idx]),
                corrected_entropy(g["cdr3a_aa_len"].to_numpy()[idx]), corrected_entropy(kmers("cdr3a_aa"))]

    rows = []
    for r in obs.itertuples():
        e, nv = epi.get((r.epitope, r.trb_vj)), nav.get(r.trb_vj)
        if e is None or nv is None or len(e) < n0 or len(nv) < n0:
            continue
        ve = np.mean([panels(e, rng.choice(len(e), n0, replace=False)) for _ in range(n_draws)], axis=0)
        vn = np.mean([panels(nv, rng.choice(len(nv), n0, replace=False)) for _ in range(n_draws)], axis=0)
        row = dict(epitope=r.epitope, trb_vj=r.trb_vj, enrichment_group=r.enrichment_group, n_tcr=n0)
        row.update({c: v for c, v in zip(ENTROPY_COLS, ve)})
        row.update({f"{c}_naive": v for c, v in zip(ENTROPY_COLS, vn)})
        rows.append(row)
    return pd.DataFrame(rows)


_DATA_COLS = ["annotated_specificity", "trb_vj", "tra_vj", "cdr3b_aa", "cdr3a_aa", "cdr3a_aa_len"]


def _data(df: pd.DataFrame) -> pd.DataFrame:
    """The columns of a TCR table that enter any metric (for the cache hash)."""
    return df[[c for c in _DATA_COLS if c in df.columns]]


def _fingerprint(*parts) -> str:
    """Short hash of parameters (anything with a repr) and data frames. It is part of the cache file names, so a cache is only
    reused for the same parameters, labels and data."""
    h = hashlib.md5()
    for p in parts:
        h.update(pd.util.hash_pandas_object(p, index=False).to_numpy().tobytes() if isinstance(p, pd.DataFrame) else repr(p).encode())
    return h.hexdigest()[:8]


def _read_cache(path) -> pd.DataFrame:
    """The default fast csv parser can change the last bits of a float, which breaks exact ties in the rank tests."""
    return pd.read_csv(path, float_precision="round_trip")


def equal_n_per_group(obs, df_epi, df_bg, sizes, k=3, trim_start=2, trim_end=3, n_draws=100, seed=0, cache_dir=None):
    """Per-group table for every n of `sizes` (equal_n_table), epitope-specific and naive stacked (long format).

    Only V-J groups with at least n TCRs in the epitope and in the naive repertoire are kept, so both sources hold the same
    groups. Columns: source ("epitope-specific" / "naive"), n_sub, epitope, trb_vj, enrichment_group, n_tcr, one column per entropy
    and FLEX (flexibility ratio of the epitope TCRs against as many naive CDR3b of the same V-J and lengths; empty for source "naive",
    where it would be naive / naive). Cached per n in cache_dir as equal_n_n{n}_draws{n_draws}_<hash>.csv and
    equal_n_flex_n{n}_draws{n_draws}_<hash>.csv; the hash covers seed, k, trimming, the groups of obs and the data.
    """
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    naive_pools = {vj: g.cdr3b_aa.to_numpy() for vj, g in df_bg.groupby("trb_vj")}
    tag = _fingerprint(n_draws, seed, k, trim_start, trim_end, obs[KEYS], _data(df_epi), _data(df_bg))
    parts = []
    for n in sizes:
        cache = None if cache_dir is None else Path(cache_dir) / f"equal_n_n{n}_draws{n_draws}_{tag}.csv"
        if cache is not None and cache.exists():
            eq = _read_cache(cache)
        else:
            eq = equal_n_table(obs, df_epi, df_bg, n, k, trim_start, trim_end, n_draws=n_draws, seed=seed)
            if cache is not None:
                eq.to_csv(cache, index=False)
        flex_cache = None if cache_dir is None else Path(cache_dir) / f"equal_n_flex_n{n}_draws{n_draws}_{tag}.csv"
        flex = cdr3_flex.flexibility_equal_n_length_matched(eq[KEYS], df_epi, naive_pools, n, trim_start, trim_end,
                                                            n_draws=n_draws, seed=seed, cache=flex_cache)
        eq = eq.merge(flex[["epitope", "trb_vj", FLEX]], on=["epitope", "trb_vj"], how="left")
        for source, suffix in (("epitope-specific", ""), ("naive", "_naive")):
            part = (eq[KEYS + ["n_tcr"] + [c + suffix for c in ENTROPY_COLS]]
                    .rename(columns={c + suffix: c for c in ENTROPY_COLS}).assign(source=source, n_sub=n))
            part[FLEX] = eq[FLEX] if source == "epitope-specific" else np.nan
            parts.append(part)
    out = pd.concat(parts, ignore_index=True)[["source", "n_sub"] + KEYS + ["n_tcr"] + ENTROPY_COLS + [FLEX]]
    out[ENTROPY_COLS + [FLEX]] = out[ENTROPY_COLS + [FLEX]].round(10)     # exact ties for the rank tests, whatever the last bits of a value
    return out


# ---------------------------------------------------------------------------------------------
# Matched OLGA set (generated here if the csv is missing; needs the olga package, version 1.3.0 was used)
# ---------------------------------------------------------------------------------------------
OLGA_V_ALIAS = {"TRBV12-2+TRBV13-2": "TRBV13-2"}   # generation only, the data labels are not touched


def _olga_trb_generator(model_dir):
    """OLGA's mouse TRB model with V and J given instead of drawn.

    Draws D from P(D | J), then deletions, insertions and the productive-sequence check exactly as OLGA does (in frame, no stop codon,
    C ... F/W/V). V is independent of (D, J) in OLGA's model and every deletion depends only on its own gene, so fixing V and J is
    the exact V-J-conditional model. Returns (generator with try_once(v, j), V index by name, J index by name).
    """
    import olga.load_model as load_model
    import olga.sequence_generation as seq_gen
    from olga.sequence_generation import nt2aa, rnd_ins_seq

    class VJConditionalVDJ(seq_gen.SequenceGenerationVDJ):
        def __init__(self, generative_model, genomic_data):
            super().__init__(generative_model, genomic_data)
            pdj = np.asarray(generative_model.PDJ, dtype=float)       # shape (n_D, n_J)
            col = pdj.sum(axis=0, keepdims=True)
            self.CPD_given_J = (pdj / np.where(col > 0, col, 1)).cumsum(axis=0)

        def try_once(self, v, j, conserved_J_residues="FVW"):
            """One draw of the model given V=v, J=j; None if it is not productive."""
            rnd = np.random.random
            d = int(self.CPD_given_J[:, j].searchsorted(rnd()))
            del_v = self.given_V_CPdelV[v, :].searchsorted(rnd())
            del_j = self.given_J_CPdelJ[j, :].searchsorted(rnd())
            dd = self.given_D_CPdelDldelDr[d, :].searchsorted(rnd())
            del_dl, del_dr = dd // self.num_delDr_poss, dd % self.num_delDr_poss
            ins_vd = self.CinsVD.searchsorted(rnd())
            ins_dj = self.CinsDJ.searchsorted(rnd())

            v_seq, d_seq, j_seq = self.cutV_genomic_CDR3_segs[v], self.cutD_genomic_CDR3_segs[d], self.cutJ_genomic_CDR3_segs[j]
            if len(v_seq) <= max(del_v, 0) or len(d_seq) < del_dl + del_dr or len(j_seq) < del_j:
                return None
            v_seq, d_seq, j_seq = v_seq[: len(v_seq) - del_v], d_seq[del_dl: len(d_seq) - del_dr], j_seq[del_j:]
            if (len(v_seq) + len(d_seq) + len(j_seq) + ins_vd + ins_dj) % 3:
                return None
            nt = (v_seq + rnd_ins_seq(ins_vd, self.C_Rvd, self.C_first_nt_bias_insVD) + d_seq
                  + rnd_ins_seq(ins_dj, self.C_Rdj, self.C_first_nt_bias_insDJ)[::-1] + j_seq)
            aa = nt2aa(nt)
            return aa if "*" not in aa and aa[0] == "C" and aa[-1] in conserved_J_residues else None

    genomic = load_model.GenomicDataVDJ()
    genomic.load_igor_genomic_data(f"{model_dir}/model_params.txt", f"{model_dir}/V_gene_CDR3_anchors.csv", f"{model_dir}/J_gene_CDR3_anchors.csv")
    model = load_model.GenerativeModelVDJ()
    model.load_and_process_igor_model(f"{model_dir}/model_marginals.txt")
    return (VJConditionalVDJ(model, genomic),
            {g[0].split("*")[0]: i for i, g in enumerate(genomic.genV)},
            {g[0].split("*")[0]: i for i, g in enumerate(genomic.genJ)})


def olga_pool(gen, v, j, need, max_pool=5000, oversample=3):
    """Unique productive CDR3b of one V-J, by length: {length: [sequences]}.

    Draws until every length L in `need` has oversample * need[L] unique sequences, or max_pool productive sequences were drawn
    (lengths OLGA rarely makes for this V-J then stay short). need = {length: unique CDR3b we have to replace}.
    """
    pool, n_prod = {}, 0
    for t in range(2000 * max_pool):
        if t == 20_000 and not n_prod:
            break                                                  # the model cannot make this V-J productive
        aa = gen.try_once(v, j)
        if aa is None:
            continue
        n_prod += 1
        pool.setdefault(len(aa), {})[aa] = None                    # dict: unique, in draw order (a set would depend on PYTHONHASHSEED)
        if n_prod >= max_pool or all(len(pool.get(L, ())) >= oversample * n for L, n in need.items()):
            break
    return {L: list(s) for L, s in pool.items()}


def olga_matched_frame(df_epi, obs, model_dir, cache_dir, seed=0, max_pool=5000, oversample=3):
    """One OLGA CDR3b per row of df_epi, with an unpaired OLGA alpha chain; cached as olga_matched_frame.csv.gz in cache_dir.

    Every unique CDR3b of an epitope x V-J group (groups of obs) is replaced by a different OLGA CDR3b of the same V-J and length;
    repeats are kept, so group sizes, lengths and repeats match. Columns: annotated_specificity, trb_vj, cdr3b_aa, tra_vj,
    cdr3a_aa, cdr3a_aa_len. TCRs at a length OLGA did not make for their V-J are left out (unmatched).
    Pool per V-J: see olga_pool, at most max_pool sequences, so rarely used V-J are cheap. Reproducible: the pool of a V-J is
    seeded from `seed` and the V-J name (independent of the other V-J), the alpha chains and the matching from `seed`.
    model_dir: OLGA model folder of the TRB chain (patched: TRBJ1-6, TRBV31, TRBJ1-1); alpha: OLGA's default mouse_T_alpha.
    olga_matched_frame.json next to the csv holds a hash of seed, max_pool, oversample, the model files, the groups of obs and the data
    (not of the olga version, 1.3.0 was used, so a shipped frame is also used where another version would draw other sequences) and the
    settings in plain text. The csv is only reused if the hash matches, otherwise the frame is generated again and both files overwritten.
    """
    model_files = hashlib.md5(b"".join((Path(model_dir) / f).read_bytes() for f in
                                       ("model_params.txt", "model_marginals.txt", "V_gene_CDR3_anchors.csv", "J_gene_CDR3_anchors.csv"))).hexdigest()
    tag = _fingerprint(seed, max_pool, oversample, model_files, obs[["epitope", "trb_vj"]], _data(df_epi))
    cache, meta = Path(cache_dir) / "olga_matched_frame.csv.gz", Path(cache_dir) / "olga_matched_frame.json"
    if cache.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == tag:
        return pd.read_csv(cache)
    import olga
    import olga.load_model as load_model
    import olga.sequence_generation as seq_gen

    key = lambda vj: (OLGA_V_ALIAS.get(vj.split("_")[0], vj.split("_")[0]), vj.split("_")[1])
    groups = set(zip(obs.epitope, obs.trb_vj))
    uniq = df_epi.drop_duplicates(["annotated_specificity", "trb_vj", "cdr3b_aa"])
    uniq = uniq[[g in groups for g in zip(uniq.annotated_specificity, uniq.trb_vj)]]
    need = {}                                                      # V-J -> {length: most unique CDR3b any epitope has to replace}
    for (ep, vj, length), n in uniq.groupby(["annotated_specificity", "trb_vj", uniq.cdr3b_aa.str.len()]).size().items():
        d = need.setdefault(key(vj), {})
        d[length] = max(d.get(length, 0), n)

    gen, v_idx, j_idx = _olga_trb_generator(model_dir)
    pools = {}
    for (v, j), nd in need.items():
        np.random.seed((seed + zlib.crc32(f"{v}_{j}".encode())) % 2**32)     # OLGA draws from numpy's global generator
        pools[(v, j)] = olga_pool(gen, v_idx[v], j_idx[j], nd, max_pool, oversample) if v in v_idx and j in j_idx else {}

    rng = np.random.default_rng(seed)
    rows = []
    for (ep, vj), g in df_epi.groupby(["annotated_specificity", "trb_vj"]):
        if (ep, vj) not in groups:
            continue
        u = pd.Series(pd.unique(g.cdr3b_aa), dtype=object)
        swap = {}
        for length, seqs in u.groupby(u.str.len()):
            pool = pools[key(vj)].get(length, [])
            take = min(len(seqs), len(pool))
            swap.update(zip(seqs.iloc[:take], rng.choice(pool, take, replace=False)))
        rows += [(ep, vj, swap[s]) for s in g.cdr3b_aa if s in swap]
    frame = pd.DataFrame(rows, columns=["annotated_specificity", "trb_vj", "cdr3b_aa"])

    # alpha: one unpaired draw of OLGA's mouse alpha model per row (independent of beta, no selection)
    folder = os.path.join(os.path.dirname(olga.__file__), "default_models", "mouse_T_alpha")
    genomic = load_model.GenomicDataVJ()
    genomic.load_igor_genomic_data(f"{folder}/model_params.txt", f"{folder}/V_gene_CDR3_anchors.csv", f"{folder}/J_gene_CDR3_anchors.csv")
    model = load_model.GenerativeModelVJ()
    model.load_and_process_igor_model(f"{folder}/model_marginals.txt")
    alpha_gen = seq_gen.SequenceGenerationVJ(model, genomic)
    v_names, j_names = [g[0].split("*")[0] for g in genomic.genV], [g[0].split("*")[0] for g in genomic.genJ]
    np.random.seed(seed)
    draws = [alpha_gen.gen_rnd_prod_CDR3() for _ in range(len(frame))]      # (nt, aa, v index, j index)
    frame["tra_vj"] = [f"{v_names[d[2]]}_{j_names[d[3]]}" for d in draws]
    frame["cdr3a_aa"] = [d[1] for d in draws]
    frame["cdr3a_aa_len"] = frame.cdr3a_aa.str.len()

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    meta.write_text(json.dumps(dict(key=tag, seed=seed, max_pool=max_pool, oversample=oversample, model=Path(model_dir).name,
                                    olga_version=importlib.metadata.version("olga")), indent=1) + "\n")
    return frame


def raw_panels_vs_olga(obs, df_epi, df_olga, df_bg, df_enrich, epitopes, k=3, trim_start=2, trim_end=3, cache_dir=None):
    """Panels of all TCRs (no subsampling) for the epitope-specific data and for the matched OLGA set.

    df_olga: one OLGA CDR3b per row of df_epi (same V-J and length) with an OLGA alpha chain, the layout of df_epi.
    Returns one table, one row per epitope x V-J group of obs (KEYS, n_tcr): the entropy columns of the epitope-specific TCRs, the same
    columns of the OLGA set with the suffix _null, and the flexibility ratio (set / naive repertoire; FLEX and FLEX_null, empty for groups
    without enough sequences). The ratios are cached in cache_dir if given (flex_raw_*_<hash>.csv; the hash covers trimming, the
    sequences, the naive repertoire and the enrichment labels).
    """
    null, _ = kd.run_kmer_and_cdr3_shannon_for_epitopes(
        df_tcr=df_olga, df_enrich_all=df_enrich, epitopes=epitopes, enrich_col="trb_vj", paired_col="tra_vj", cdr3_col="cdr3b_aa",
        enrich_col_enrich="gene_recombination", epitope_col_tcr="annotated_specificity", epitope_col_enrich="epitope",
        group_col="enrichment_group", k=k, trim_start=trim_start, trim_end=trim_end)
    null = null.merge(paired_len_entropy(df_olga), on=["epitope", "trb_vj"], how="left")
    cols = [KMER_BETA_ENTROPY, VJ_ALPHA_ENTROPY, LEN_ALPHA_ENTROPY]
    panels = obs.merge(null[KEYS + cols].rename(columns={c: f"{c}_null" for c in cols}), on=KEYS, how="inner")
    panels = panels.drop(columns=[KMER_ALPHA_ENTROPY], errors="ignore")
    for suffix, rows in (("", df_epi), ("_null", df_olga)):       # CDR3a 3-mer of both sets
        alpha3 = alpha_kmer_entropy(rows, k, trim_start, trim_end).rename(columns={KMER_ALPHA_ENTROPY: KMER_ALPHA_ENTROPY + suffix})
        panels = panels.merge(alpha3, on=["epitope", "trb_vj"], how="left")

    for suffix, rows, name in (("", df_epi, "flex_raw_epitope"), ("_null", df_olga, "flex_raw_olga")):
        tag = _fingerprint(trim_start, trim_end, _data(rows), _data(df_bg), df_enrich[["epitope", "gene_recombination", "enrichment_group"]])
        cache = None if cache_dir is None else Path(cache_dir) / f"{name}_trim{trim_start}-{trim_end}_{tag}.csv"
        flex = cdr3_flex.flex_panel(cdr3_flex.flexibility_vs(rows, df_bg, df_enrich, equal_n=False, trim_start=trim_start, trim_end=trim_end, cache=cache))
        flex = flex.rename(columns={"_vj": "trb_vj", FLEX: FLEX + suffix})[KEYS + [FLEX + suffix]]
        panels = panels.merge(flex, on=KEYS, how="left", validate="one_to_one")
        panels[FLEX + suffix] = panels[FLEX + suffix].round(10)
    return panels[KEYS + ["n_tcr"] + ENTROPY_COLS + [c + "_null" for c in ENTROPY_COLS] + [FLEX, FLEX + "_null"]]


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def cliffs_delta(a, b):
    return np.sign(np.subtract.outer(a, b)).mean()


def bootstrap_delta(a, b, rng, n_boot=N_BOOT, margin=MARGIN, alpha=ALPHA, n_tests=3):
    """Cliff's delta of a vs b, its percentile-bootstrap CIs over the V-J groups, and the unadjusted Mann-Whitney and TOST p-values.

    CIs: ci90 / ci95 = nominal 1-2*alpha (TOST) / 1-alpha (difference); ci_sid_* = the same with the Sidak-adjusted level
    for n_tests tests (96.6 % / 98.3 % for three epitopes).
    """
    s = np.sign(np.subtract.outer(a, b))
    wa = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=n_boot) / len(a)     # multinomial weights = resampling the groups with replacement
    wb = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), size=n_boot) / len(b)
    boot = ((wa @ s) * wb).sum(axis=1)
    a_sid = 1 - (1 - alpha) ** (1 / n_tests)
    pct = lambda q: np.percentile(boot, q)
    p_low = (np.sum(boot <= -margin) + 1) / (n_boot + 1)       # H0: delta <= -margin
    p_up = (np.sum(boot >= margin) + 1) / (n_boot + 1)         # H0: delta >= +margin
    return dict(delta=s.mean(), ci90_lo=pct(100 * alpha), ci90_hi=pct(100 * (1 - alpha)), ci95_lo=pct(50 * alpha), ci95_hi=pct(100 - 50 * alpha),
                ci_sid_tost_lo=pct(100 * a_sid), ci_sid_tost_hi=pct(100 * (1 - a_sid)),
                ci_sid_diff_lo=pct(50 * a_sid), ci_sid_diff_hi=pct(100 - 50 * a_sid),
                p_mwu=mannwhitneyu(a, b).pvalue, p_tost=max(p_low, p_up))


def equivalence_stats(per_group, epitopes, sizes, metrics=METRICS, n_boot=N_BOOT, margin=MARGIN, alpha=ALPHA, seed=0):
    """Cliff's delta, CIs, p-values and calls per source x n x metric x epitope.

    per_group: long table with source, n_sub, epitope, enrichment_group and one column per metric (see equal_n_per_group).
    Holm-Sidak across the epitopes within each source x n x metric, for both tests. sig = adjusted Mann-Whitney p < alpha,
    equiv = adjusted TOST p < alpha. Fewer than MIN_GROUPS V-J groups in an arm: no statistics (calls False).
    """
    tables = dict(tuple(per_group.groupby("source", sort=False)))      # sources in order of first appearance
    rows = []
    for (si, (source, tab)), n, (mi, col), (ei, ep) in product(enumerate(tables.items()), sizes, enumerate(metrics), enumerate(epitopes)):
        if tab[col].isna().all():
            continue                                        # not defined for this source (flexibility ratio of the naive repertoire)
        d = tab[(tab.n_sub == n) & (tab.epitope == ep)].dropna(subset=[col])
        a, b = (d.loc[d.enrichment_group == g, col].to_numpy(float) for g in GROUPS)
        row = dict(source=source, n_sub=n, metric_col=col, epitope=ep, k_enr=len(a), k_non=len(b))
        if min(len(a), len(b)) >= MIN_GROUPS:
            row.update(bootstrap_delta(a, b, np.random.default_rng([seed, si, n, mi, ei]), n_boot, margin, alpha, len(epitopes)))
        rows.append(row)
    st = pd.DataFrame(rows)
    for p in ("p_mwu", "p_tost"):
        ok = st[p].notna()
        with np.errstate(divide="ignore"):                  # p = 1 gives log1p(-1); the adjusted p is correctly 1
            st.loc[ok, f"{p}_adj"] = st[ok].groupby(["source", "n_sub", "metric_col"])[p].transform(lambda s: multipletests(s, method="holm-sidak")[1])
    st["sig"], st["equiv"] = st.p_mwu_adj < alpha, st.p_tost_adj < alpha
    return st


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------
def _stars(series, epitopes):
    """Mann-Whitney Enriched vs Non-enriched per series and epitope, Holm-Sidak across epitopes within a series."""
    out = []
    for df, col, _ in series:
        p = []
        for ep in epitopes:
            d = df[df.epitope == ep]
            a = d.loc[d.enrichment_group == "Enriched", col].dropna()
            b = d.loc[d.enrichment_group == "Non-enriched", col].dropna()
            p.append(mannwhitneyu(a, b).pvalue if min(len(a), len(b)) > 2 else np.nan)
        adj = np.full(len(p), np.nan)
        ok = ~np.isnan(p)
        if ok.any():
            adj[ok] = multipletests(np.asarray(p)[ok], method="holm-sidak")[1]
        out.append([kd._p_to_label(x) for x in adj])
    return out


def panel_figure(rows: Sequence[dict], epitopes, colors, path, col_width=2.56, suptitle=None, bare_labels=False, column_titles=False, series_titles="all"):
    """One figure, one panel row per entry of rows, one column per epitope.

    Each row: dict(ylabel, series=[(df, value_col, label), ...]); df has columns epitope, enrichment_group, value_col.
    A series is drawn as a pair of boxes (Non-enriched grey, Enriched epitope colour) with the Holm-Sidak-corrected
    Mann-Whitney stars; later series are drawn lighter and to the right. Box labels show the number of V-J groups.
    A label may contain "{ep}", replaced by the epitope of its column. col_width: inches per epitope column.
    Optional row["equiv"] = [[label per epitope] per series]: the equivalence result, written after the stars in the same text ("ns, eq").
    Optional row["ymax"]: values above it are drawn as a triangle at ymax with their value; the boxes and tests still use all values.
    suptitle: one title above the whole figure. bare_labels: x tick labels are just "non-enriched" / "enriched" (no group counts).
    column_titles: the epitope is written once above each column (top row) instead of in every panel.
    series_titles: "all" = the label of every series above every panel; "top" = only above the first row, lifted so it reads as the
    title of the whole column (the epitope then belongs in the label, e.g. "{ep}"; no epitope tag in the panels).
    """
    fig, axes = plt.subplots(len(rows), len(epitopes), figsize=(col_width * len(epitopes), ROW_HEIGHT * len(rows)), squeeze=False)
    rng = np.random.default_rng(1)
    n_series = max(len(row["series"]) for row in rows)
    for r, row in enumerate(rows):
        stars = _stars(row["series"], epitopes)
        centre = 1.5 * (n_series - len(row["series"]))       # a row with fewer series sits in the middle of the panel
        ymax = row.get("ymax")                                # values above are drawn as a triangle at ymax with their value
        for c, ep in enumerate(epitopes):
            ax = axes[r, c]
            ticks, labels, shifts, tops = [], [], [], []
            allv =np.concatenate([df.loc[df.epitope == ep, col].dropna().to_numpy(float) for df, col, _ in row["series"]] or [[0.0]])
            if ymax is not None:
                allv = np.minimum(allv, ymax)
            lo, hi = (allv.min(), allv.max()) if allv.size else (0, 1)
            span = (hi - lo) or 1.0
            for s, (df, col, label) in enumerate(row["series"]):
                x0 = 1 + s * 3.0 + centre
                d = df[df.epitope == ep]
                vals = []
                for k, (grp, color) in enumerate((("Non-enriched", "darkgray"), ("Enriched", colors[ep]))):
                    v = d.loc[d.enrichment_group == grp, col].dropna().to_numpy(float)
                    vals.append(v)
                    if v.size == 0:
                        continue
                    ax.boxplot(v, positions=[x0 + k], widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=to_rgba(color, 0.0 if s == 0 else 0.22), edgecolor=color, linewidth=2),
                               whiskerprops=dict(color=color, linewidth=2), capprops=dict(color=color, linewidth=2),
                               medianprops=dict(color=color, linewidth=2))
                    jitter = rng.normal(x0 + k, 0.05, v.size)
                    inside = np.ones(v.size, bool) if ymax is None else v <= ymax
                    ax.scatter(jitter[inside], v[inside], s=7, alpha=0.7, color="black", linewidths=0, zorder=3)
                    for xj, vj in zip(jitter[~inside], v[~inside]):      # above the axis: triangle at the top, labelled with the value
                        ax.plot(xj, ymax, marker="^", ms=4, color="black", ls="none", zorder=3)
                        ax.annotate(f"{vj:.1f}", (xj, ymax), xytext=(3, 0), textcoords="offset points", fontsize=6, va="center")
                    ticks.append(x0 + k)
                    shifts.append(-LABEL_SHIFT if k == 0 else LABEL_SHIFT)
                    labels.append(("non-\nenriched" if k == 0 else "enriched") if bare_labels
                                  else ("non-\nenriched" if k == 0 else f"{GROUP_NAME}\nenriched") + f"\n(n={v.size})")
                top = max([v.max() if ymax is None else min(v.max(), ymax) for v in vals if v.size] or [hi]) + 0.04 * span
                tops.append(top)
                ax.plot([x0, x0, x0 + 1, x0 + 1], [top, top + 0.02 * span, top + 0.02 * span, top], color="black", linewidth=1)
                mark = f"{stars[s][c]}, {row['equiv'][s][c]}" if row.get("equiv") else stars[s][c]      # e.g. "ns, eq"
                ax.text(x0 + 0.5, top + 0.02 * span, mark, ha="center", va="bottom", fontsize=9)
                if series_titles == "all":
                    ax.text(x0 + 0.5, 1.0, label.replace("{ep}", ep), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5)
                elif r == 0:
                    ax.annotate(label.replace("{ep}", ep), (x0 + 0.5, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 10),
                                textcoords="offset points", ha="center", va="bottom", fontsize=9)
            if row.get("ref") is not None:
                ax.axhline(row["ref"], color="black", linestyle="--", linewidth=0.8)
            ax.set_ylim(min(lo, row.get("ref", lo)) - 0.06 * span, max(tops) + 0.16 * span)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, fontsize=7)
            for lab, dx in zip(ax.get_xticklabels(), shifts):   # push the two labels of a pair apart so they do not touch
                lab.set_transform(lab.get_transform() + ScaledTranslation(dx, 0, fig.dpi_scale_trans))
            ax.set_xlim(0.4, 1 + 3.0 * (n_series - 1) + 1.6)
            if series_titles == "top":
                pass        # the epitope is in the titles above the first row
            elif column_titles:
                if r == 0:      # lifted above the series labels, if there are any
                    ax.set_title(ep, fontsize=10, pad=14 if any(s[2] for s in row["series"]) else 6)
            elif not any("{ep}" in s[2] for s in row["series"]):   # the epitope is already in the label above the boxes otherwise
                ax.text(0.98, 0.03, ep, transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="y", labelsize=9)
            if c == 0:
                ax.set_ylabel(row["ylabel"], fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.show()


def raw_vs_olga_rows(panels, cdr3a_kmer=False):
    """Rows of panel_figure: epitope-specific vs matched OLGA, all TCRs (panels = raw_panels_vs_olga).

    cdr3a_kmer: also the CDR3α 3-mer row (not in the original submission, so off by default).
    """
    rows = [dict(ylabel=YLABELS[c], series=[(panels, c, "{ep}"), (panels, c + "_null", "matched OLGA")])
            for c in (KMER_BETA_ENTROPY, VJ_ALPHA_ENTROPY, LEN_ALPHA_ENTROPY) + ((KMER_ALPHA_ENTROPY,) if cdr3a_kmer else ())]
    rows.insert(1, dict(ylabel=YLABELS[FLEX], series=[(panels, FLEX, "{ep}"), (panels, FLEX + "_null", "matched OLGA")], ref=1.0))
    return rows


def n_rows(per_group, stats, n, epitopes, metrics=METRICS, flex_ymax=1.2, cdr3a_kmer=False):
    """Rows of panel_figure: epitope-specific and naive at one n; the text above each pair is '<stars>, ≈ / ≉' (TOST).

    flex_ymax: flexibility ratios above are marked by a triangle at the top with their value instead of stretching the axis
    (the tests are rank based, so how far they are does not matter); None = no limit.
    cdr3a_kmer: also the CDR3α 3-mer row (not in the original submission, so off by default).
    """
    idx = stats.set_index(["source", "n_sub", "metric_col", "epitope"])
    rows = []
    for col in (c for c in ROW_ORDER if c in metrics and (cdr3a_kmer or c != KMER_ALPHA_ENTROPY)):
        series, equiv = [], []
        for source, label in (("epitope-specific", "{ep}"), ("naive", "naive, {ep} VJ-matched")):
            tab = per_group[(per_group.source == source) & (per_group.n_sub == n)]
            if tab[col].isna().all():
                continue                                    # flexibility ratio: epitope-specific only (the ratio is epitope / naive)
            series.append((tab, col, label))
            equiv.append(["" if pd.isna(idx.loc[(source, n, col, ep), "p_tost_adj"]) else (EQ_LABEL if idx.loc[(source, n, col, ep), "equiv"] else NE_LABEL)
                          for ep in epitopes])
        rows.append(dict(ylabel=YLABELS[col], series=series, equiv=equiv, **({"ref": 1.0, "ymax": flex_ymax} if col == FLEX else {})))
    return rows


def plot_sensitivity(stats, epitopes, epitope_colors, path, metrics=METRICS, margin=MARGIN, alpha=ALPHA, ci="sidak", col_width=2.5, cdr3a_kmer=False,
                     xlabel=r"TCRs per group, subsampled ($n_{\mathrm{sub}}$)"):
    """Cliff's delta (enriched vs non-enriched) against n, epitope-specific (epitope colour) and naive (grey, offset to the right).

    Both bars are percentile-bootstrap CIs of delta over the V-J groups. Thick bar: the CI of the TOST (inside the grey band |delta| < margin =
    equivalent); thin bar: the CI at the level of the difference test.
    ci="nominal": 90 % / 95 %; "sidak": single-step Sidak CIs (96.6 % / 98.3 %). The markers use the Holm-Sidak calls, a step-down procedure
    with no fixed CI width; its first step is this Sidak level, so a few "equivalent" markers can have a CI slightly outside the band.
    Marker: filled = Mann-Whitney significant, open = not; cross = equivalent, circle = not shown to be equivalent.
    Numbers under each n: V-J groups, enriched over non-enriched. The n are nested (the groups at the largest n are a subset
    of those at the smallest), so read the figure as a sensitivity curve, not as separate tests.
    cdr3a_kmer: also the CDR3α 3-mer row (not in the original submission, so off by default).
    """
    metrics = {c: metrics[c] for c in ROW_ORDER if c in metrics and (cdr3a_kmer or c != KMER_ALPHA_ENTROPY)}
    sizes = sorted(stats.n_sub.unique())
    a_sid = 1 - (1 - alpha) ** (1 / len(epitopes))
    thick, thin = ((("ci90_lo", "ci90_hi", "90% bootstrap CI of δ (TOST)"), ("ci95_lo", "ci95_hi", "95% bootstrap CI of δ (difference)")) if ci == "nominal" else
                   (("ci_sid_tost_lo", "ci_sid_tost_hi", f"{100 * (1 - 2 * a_sid):.1f}% bootstrap CI of δ (TOST, Šidák)"),
                    ("ci_sid_diff_lo", "ci_sid_diff_hi", f"{100 * (1 - a_sid):.1f}% bootstrap CI of δ (difference, Šidák)")))

    def draw(ax, r, color, x):
        ax.vlines(x, r[thin[0]], r[thin[1]], color=color, lw=1.5)
        ax.vlines(x, r[thick[0]], r[thick[1]], color=color, lw=3.)
        for sig, eq in product((True, False), (True, False)):
            w = r[(r.sig == sig) & (r.equiv == eq)]
            ax.plot(x[w.index], w.delta, "X" if eq else "o", ms=7 if eq else 6, color=color, mfc=color if sig else "white", mew=1.2, ls="none", zorder=3)

    fig, axes = plt.subplots(len(metrics), len(epitopes), figsize=(col_width * len(epitopes), 2.0 * len(metrics)), sharex=True, squeeze=False)
    for i, (col, label) in enumerate(metrics.items()):
        for j, ep in enumerate(epitopes):
            ax = axes[i, j]
            ax.axhspan(-margin, margin, color="0.92", lw=0)
            ax.axhline(0, color="0.6", lw=0.8)
            has_naive = ((stats.source == "naive") & (stats.metric_col == col)).any()
            for source, off in (("epitope-specific", -0.75 if has_naive else 0.0), ("naive", 0.75)):     # without a naive series: centred
                r = stats[(stats.source == source) & (stats.metric_col == col) & (stats.epitope == ep)].dropna(subset=["delta"]).sort_values("n_sub")
                draw(ax, r, epitope_colors[ep] if source == "epitope-specific" else "0.5", r.n_sub + off)
            for rr in stats[(stats.source == "epitope-specific") & (stats.metric_col == col) & (stats.epitope == ep)].itertuples():
                ax.text(rr.n_sub, 0.03, f"{rr.k_enr}\n{rr.k_non}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", linespacing=0.9, fontsize=5.5, color="0.35")
            ax.set_ylim(-1.05, 1.05)
            ax.set_xticks(sizes)
            ax.set_xlim(sizes[0] - 3.5, sizes[-1] + 3.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(ep, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{label}\nCliff's δ (enr. vs non-enr.)", fontsize=7)
            if i == len(metrics) - 1:
                ax.set_xlabel(xlabel, fontsize=8)
    g = dict(color="0.3", ls="none", ms=5, mew=1.2)
    handles = [Line2D([], [], marker="X", label="significant, equivalent (small)", **g),
               Line2D([], [], marker="o", label="significant, not equivalent (relevant)", **g),
               Line2D([], [], marker="X", mfc="white", label="not significant, equivalent", **g),
               Line2D([], [], marker="o", mfc="white", label="not significant, not equivalent (inconclusive)", **g),
               *[Patch(color=epitope_colors[ep], label=ep) for ep in epitopes], Patch(color="0.5", label="naive, same n"),
               Line2D([], [], color="0.3", lw=3, label=thick[2]), Line2D([], [], color="0.3", lw=0.9, label=thin[2]),
               Patch(color="0.92", label=f"|δ| < {margin}")]      # filled column by column: markers | colours | bars and band
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":          # self-check: delta = 2U/(n1 n2) - 1 incl. ties; clear shift = significant, not equivalent; same distribution = equivalent
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 5, 30).astype(float), rng.integers(0, 5, 40).astype(float)
    assert np.isclose(cliffs_delta(a, b), 2 * mannwhitneyu(a, b).statistic / (len(a) * len(b)) - 1)
    far = bootstrap_delta(rng.normal(5, 1, 30), rng.normal(0, 1, 40), np.random.default_rng(1))
    assert far["delta"] == 1 and far["p_mwu"] < 1e-6 and far["p_tost"] > 0.5
    same = bootstrap_delta(rng.normal(0, 1, 200), rng.normal(0, 1, 200), np.random.default_rng(2))
    assert abs(same["delta"]) < MARGIN and same["p_tost"] < ALPHA
    print("ok")
