OLGA mouse TRB model (VDJ) with three fixes relative to OLGA's default `mouse_T_beta`:
 1. model_params.txt: TRBV31*01 stored reverse-complemented in the default model; replaced by its reverse complement.
 2. J_gene_CDR3_anchors.csv: TRBJ1-6*01 relabelled ORF -> F (OLGA otherwise drops it).
 3. model_marginals.txt: the TRBJ1-1 5' deletion row (j_5_del, first J gene) had probability 0 for palindromic additions and for
    8+ nt deleted; every zero entry now holds the median probability of the other 11 functional J genes at the same deletion
    length, and the row is rescaled to sum to 1. Everything else is identical to the default model.
Use:  olga-compute_pgen --set_custom_model_VDJ olga_mouse_T_beta_fixed/ -i seqs.tsv -o out.tsv
