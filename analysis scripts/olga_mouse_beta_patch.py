import os

import numpy as np
import olga
import olga.generation_probability as gp
import olga.load_model as lm


def load_olga_mouse_beta_patch(
    fix_trbj16: bool = False,
    fix_trbv31: bool = False,
    fix_trbj11: bool = False,
) -> gp.GenerationProbabilityVDJ:
    """Loads OLGA's default mouse TRB model with optional in-memory fixes.

    Args:
        fix_trbj16: Makes TRBJ1-6 functional. The default model labels it ORF,
            so OLGA would drop it.
        fix_trbv31: Fixes the wrongly reversed TRBV31*01 sequence.
        fix_trbj11: Fills the zero entries of the TRBJ1-1 deletion table with
            the median of the other J genes.

    Returns:
        An olga.generation_probability.GenerationProbabilityVDJ.

    Example:
        model = load_olga_mouse_beta_patch(fix_trbj16=True, fix_trbv31=True, fix_trbj11=True)
        model.compute_aa_CDR3_pgen("CASSRTGEVFF")
    """
    folder = os.path.join(os.path.dirname(olga.__file__), 'default_models', 'mouse_T_beta')
    g = lm.GenomicDataVDJ(f'{folder}/model_params.txt', f'{folder}/V_gene_CDR3_anchors.csv', f'{folder}/J_gene_CDR3_anchors.csv')
    m = lm.GenerativeModelVDJ(f'{folder}/model_marginals.txt')

    if fix_trbv31:
        # OLGA stores the reverse complement of the sequence, fix with correct sequence from IMGT
        trbv31_fixed = (
            'GCTCAGACTATCCATCAATGGCCAGTTGCCGAGATCAAGGCTGTGGGCAGCCCACTGTCT'
            'CTGGGGTGTACCATAAAGGGGAAATCAAGCCCTAACCTCTACTGGTACTGGCAGGCCACA'
            'GGAGGCACCCTCCAGCAACTCTTCTACTCTATTACTGTTGGCCAGGTAGAGTCGGTGGTG'
            'CAACTGAACCTCTCAGCTTCCAGGCCGAAGGACGACCAATTCATCCTAAGCACGGAGAAG'
            'CTGCTTCTCAGCCACTCTGGCTTCTACCTCTGTGCCTGGAGTCT'
        )
        v = next(x for x in g.genV if x[0].startswith('TRBV31*'))
        anchor = len(v[2]) - len(v[1])
        v[1], v[2] = trbv31_fixed[anchor:], trbv31_fixed
        g.generate_cutV_genomic_CDR3_segs()

    if fix_trbj16:
        # J1-6 is wrongly labeled as ORF in OLGA, fix to F
        trbj16_anchor = 22
        j = next(x for x in g.genJ if x[0].startswith('TRBJ1-6*'))
        j[1] = j[2][:trbj16_anchor + 3]
        g.generate_cutJ_genomic_CDR3_segs()

    if fix_trbj11:
        # OLGA stores deletion probabilities for palindromes and >8nt as zero. Hacky fix by replacing the zero entries with median probabilities of other J genes. The other values from 0 to 8 deletions are from the original OLGA model.
        trbj11_median_filled = np.array([
            0, 0, 0.0472467892, 0.0472225069, 0.399975864, 0.145096129, 0.149067576, 0.04580426,
            0.0468281195, 0.0373919969, 0.031298027, 0.0340001231, 0.0104622058, 0.00244471252,
            0.00316168991, 0, 0, 0, 0, 0, 0, 0, 0,
        ])
        col = m.PdelJ_given_J[:, [x[0].split('*')[0] for x in g.genJ].index('TRBJ1-1')]      
        col[:] = trbj11_median_filled

    return gp.GenerationProbabilityVDJ(m, g)
