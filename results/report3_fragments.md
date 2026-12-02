### Benchmark: mean AUROC over six organs, and paired mean ΔAUROC (PRISM size-matched minus model; for the reference row, full grid minus size-matched)

| Model | MGB (OOF) 6h | MGB (OOF) 24h | MIMIC-IV 6h | MIMIC-IV 24h | eICU-CRD 6h | eICU-CRD 24h | Δ MGB (OOF) 6h | Δ MGB (OOF) 24h | Δ MIMIC-IV 6h | Δ MIMIC-IV 24h | Δ eICU-CRD 6h | Δ eICU-CRD 24h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PRISM (size-matched) | 0.883 | 0.856 | 0.842 | 0.820 | 0.799 | 0.792 | ref | ref | ref | ref | ref | ref |
| PRISM (full grid, reference) | 0.912 | 0.883 | 0.877 | 0.848 | 0.861 | 0.835 | +0.029 [+0.026, +0.032] | +0.027 [+0.024, +0.030] | +0.036 [+0.030, +0.042] | +0.028 [+0.024, +0.033] | +0.062 [+0.052, +0.071] | +0.043 [+0.037, +0.049] |
| PRISM-features-LR | 0.878 | 0.846 | 0.794 | 0.776 | 0.750 | 0.754 | +0.005 [+0.001, +0.008] | +0.010 [+0.006, +0.014] | +0.048 [+0.037, +0.059] | +0.044 [+0.034, +0.054] | +0.049 [+0.036, +0.063] | +0.038 [+0.029, +0.048] |
| MEDS-Tab | 0.863 | 0.840 | 0.807 | 0.798 | 0.807 | 0.787 | +0.019 [+0.015, +0.025] | +0.015 [+0.011, +0.020] | +0.035 [+0.027, +0.043] | +0.022 [+0.015, +0.029] | -0.008 [-0.020, +0.005] | +0.006 [-0.003, +0.015] |
| ETHOS | 0.838 | 0.817 | 0.768 | 0.758 | 0.761 | 0.750 | +0.044 [+0.038, +0.050] | +0.038 [+0.033, +0.045] | +0.074 [+0.063, +0.085] | +0.062 [+0.053, +0.071] | +0.037 [+0.022, +0.053] | +0.042 [+0.032, +0.054] |
| GenHPF | 0.797 | 0.771 | 0.758 | 0.733 | 0.731 | 0.703 | +0.086 [+0.079, +0.092] | +0.085 [+0.078, +0.092] | +0.083 [+0.069, +0.097] | +0.088 [+0.076, +0.099] | +0.068 [+0.050, +0.085] | +0.089 [+0.075, +0.104] |
| CEHR-BERT | 0.765 | 0.752 | 0.515 | 0.513 | 0.656 | 0.645 | +0.117 [+0.109, +0.127] | +0.104 [+0.096, +0.112] | +0.326 [+0.308, +0.344] | +0.307 [+0.290, +0.325] | +0.142 [+0.122, +0.162] | +0.147 [+0.130, +0.164] |
| CEHR-GPT | 0.752 | 0.723 | 0.665 | 0.655 | 0.601 | 0.594 | +0.131 [+0.123, +0.140] | +0.133 [+0.125, +0.142] | +0.177 [+0.162, +0.192] | +0.165 [+0.151, +0.179] | +0.198 [+0.180, +0.218] | +0.198 [+0.182, +0.215] |
| Delphi-2M | 0.579 | 0.572 | 0.532 | 0.537 | 0.546 | 0.546 | +0.303 [+0.293, +0.314] | +0.284 [+0.272, +0.295] | +0.310 [+0.293, +0.327] | +0.283 [+0.266, +0.300] | +0.252 [+0.233, +0.273] | +0.246 [+0.229, +0.264] |
| Bag-of-codes | 0.638 | 0.612 | 0.530 | 0.530 | 0.556 | 0.558 | +0.245 [+0.234, +0.255] | +0.244 [+0.233, +0.257] | +0.311 [+0.294, +0.329] | +0.290 [+0.272, +0.307] | +0.243 [+0.224, +0.262] | +0.234 [+0.213, +0.256] |
| Single-measure LR | 0.807 | 0.784 | 0.783 | 0.760 | 0.786 | 0.773 | +0.076 [+0.071, +0.081] | +0.072 [+0.067, +0.077] | +0.059 [+0.050, +0.068] | +0.060 [+0.051, +0.068] | +0.013 [+0.003, +0.024] | +0.019 [+0.011, +0.028] |

### Benchmark: per-task AUROC

| Site | Horizon | Organ | PRISM (size-matched) | PRISM (full grid, reference) | PRISM-features-LR | MEDS-Tab | ETHOS | GenHPF | CEHR-BERT | CEHR-GPT | Delphi-2M | Bag-of-codes | Single-measure LR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MGB (OOF) | 6h | Respiratory | 0.715 | 0.763 | 0.698 | 0.711 | 0.690 | 0.676 | 0.680 | 0.669 | 0.543 | 0.571 | 0.581 |
| MGB (OOF) | 6h | Coagulation | 0.946 | 0.965 | 0.950 | 0.927 | 0.876 | 0.795 | 0.770 | 0.764 | 0.600 | 0.664 | 0.930 |
| MGB (OOF) | 6h | Hepatic | 0.914 | 0.956 | 0.943 | 0.918 | 0.803 | 0.762 | 0.731 | 0.682 | 0.565 | 0.655 | 0.916 |
| MGB (OOF) | 6h | Cardiovascular | 0.885 | 0.903 | 0.863 | 0.862 | 0.883 | 0.860 | 0.842 | 0.848 | 0.613 | 0.675 | 0.698 |
| MGB (OOF) | 6h | Neurologic | 0.872 | 0.905 | 0.842 | 0.865 | 0.872 | 0.878 | 0.805 | 0.824 | 0.522 | 0.587 | 0.748 |
| MGB (OOF) | 6h | Renal | 0.964 | 0.979 | 0.973 | 0.896 | 0.906 | 0.811 | 0.765 | 0.723 | 0.633 | 0.676 | 0.968 |
| MGB (OOF) | 24h | Respiratory | 0.701 | 0.742 | 0.693 | 0.699 | 0.703 | 0.679 | 0.685 | 0.665 | 0.545 | 0.567 | 0.574 |
| MGB (OOF) | 24h | Coagulation | 0.944 | 0.954 | 0.940 | 0.926 | 0.860 | 0.799 | 0.782 | 0.762 | 0.597 | 0.648 | 0.918 |
| MGB (OOF) | 24h | Hepatic | 0.917 | 0.946 | 0.911 | 0.885 | 0.796 | 0.737 | 0.730 | 0.652 | 0.536 | 0.615 | 0.917 |
| MGB (OOF) | 24h | Cardiovascular | 0.821 | 0.849 | 0.807 | 0.808 | 0.833 | 0.805 | 0.791 | 0.784 | 0.585 | 0.624 | 0.669 |
| MGB (OOF) | 24h | Neurologic | 0.805 | 0.844 | 0.776 | 0.798 | 0.818 | 0.815 | 0.751 | 0.749 | 0.534 | 0.555 | 0.685 |
| MGB (OOF) | 24h | Renal | 0.947 | 0.962 | 0.948 | 0.926 | 0.895 | 0.788 | 0.771 | 0.726 | 0.635 | 0.660 | 0.941 |
| MIMIC-IV | 6h | Respiratory | 0.734 | 0.774 | 0.687 | 0.598 | 0.622 | 0.698 | 0.499 | 0.632 | 0.521 | 0.526 | 0.565 |
| MIMIC-IV | 6h | Coagulation | 0.904 | 0.943 | 0.884 | 0.918 | 0.822 | 0.790 | 0.541 | 0.726 | 0.563 | 0.596 | 0.915 |
| MIMIC-IV | 6h | Hepatic | 0.859 | 0.895 | 0.795 | 0.880 | 0.775 | 0.683 | 0.550 | 0.682 | 0.497 | 0.555 | 0.899 |
| MIMIC-IV | 6h | Cardiovascular | 0.793 | 0.841 | 0.744 | 0.749 | 0.763 | 0.784 | 0.469 | 0.706 | 0.535 | 0.448 | 0.642 |
| MIMIC-IV | 6h | Neurologic | 0.812 | 0.842 | 0.754 | 0.754 | 0.773 | 0.799 | 0.502 | 0.638 | 0.522 | 0.499 | 0.719 |
| MIMIC-IV | 6h | Renal | 0.947 | 0.970 | 0.899 | 0.941 | 0.852 | 0.798 | 0.532 | 0.605 | 0.552 | 0.558 | 0.958 |
| MIMIC-IV | 24h | Respiratory | 0.716 | 0.734 | 0.670 | 0.681 | 0.646 | 0.672 | 0.512 | 0.622 | 0.511 | 0.532 | 0.558 |
| MIMIC-IV | 24h | Coagulation | 0.915 | 0.941 | 0.875 | 0.916 | 0.826 | 0.790 | 0.526 | 0.718 | 0.571 | 0.579 | 0.904 |
| MIMIC-IV | 24h | Hepatic | 0.865 | 0.891 | 0.795 | 0.858 | 0.763 | 0.668 | 0.528 | 0.655 | 0.514 | 0.564 | 0.886 |
| MIMIC-IV | 24h | Cardiovascular | 0.751 | 0.786 | 0.721 | 0.702 | 0.722 | 0.728 | 0.479 | 0.655 | 0.542 | 0.421 | 0.615 |
| MIMIC-IV | 24h | Neurologic | 0.744 | 0.786 | 0.736 | 0.716 | 0.741 | 0.757 | 0.509 | 0.614 | 0.525 | 0.527 | 0.679 |
| MIMIC-IV | 24h | Renal | 0.930 | 0.953 | 0.864 | 0.916 | 0.850 | 0.780 | 0.527 | 0.667 | 0.561 | 0.558 | 0.922 |
| eICU-CRD | 6h | Respiratory | 0.662 | 0.689 | 0.629 | 0.616 | 0.598 | 0.571 | 0.558 | 0.542 | 0.544 | 0.515 | 0.586 |
| eICU-CRD | 6h | Coagulation | 0.900 | 0.940 | 0.879 | 0.920 | 0.806 | 0.742 | 0.692 | 0.607 | 0.554 | 0.596 | 0.911 |
| eICU-CRD | 6h | Hepatic | 0.820 | 0.895 | 0.831 | 0.877 | 0.717 | 0.668 | 0.636 | 0.583 | 0.558 | 0.579 | 0.880 |
| eICU-CRD | 6h | Cardiovascular | 0.725 | 0.850 | 0.641 | 0.773 | 0.808 | 0.817 | 0.696 | 0.693 | 0.533 | 0.512 | 0.691 |
| eICU-CRD | 6h | Neurologic | 0.757 | 0.842 | 0.635 | 0.728 | 0.780 | 0.782 | 0.676 | 0.636 | 0.542 | 0.500 | 0.696 |
| eICU-CRD | 6h | Renal | 0.928 | 0.952 | 0.885 | 0.927 | 0.859 | 0.807 | 0.680 | 0.543 | 0.549 | 0.632 | 0.951 |
| eICU-CRD | 24h | Respiratory | 0.645 | 0.669 | 0.620 | 0.633 | 0.608 | 0.580 | 0.599 | 0.549 | 0.542 | 0.550 | 0.584 |
| eICU-CRD | 24h | Coagulation | 0.911 | 0.936 | 0.882 | 0.912 | 0.801 | 0.735 | 0.674 | 0.619 | 0.558 | 0.582 | 0.906 |
| eICU-CRD | 24h | Hepatic | 0.839 | 0.893 | 0.836 | 0.874 | 0.742 | 0.673 | 0.660 | 0.585 | 0.546 | 0.553 | 0.880 |
| eICU-CRD | 24h | Cardiovascular | 0.722 | 0.799 | 0.641 | 0.672 | 0.755 | 0.765 | 0.657 | 0.636 | 0.535 | 0.505 | 0.670 |
| eICU-CRD | 24h | Neurologic | 0.718 | 0.780 | 0.701 | 0.716 | 0.752 | 0.724 | 0.626 | 0.593 | 0.536 | 0.518 | 0.665 |
| eICU-CRD | 24h | Renal | 0.919 | 0.936 | 0.844 | 0.913 | 0.845 | 0.741 | 0.653 | 0.584 | 0.560 | 0.640 | 0.932 |

### Benchmark: cells where the second model is significantly better (BH q < 0.05 within family)

| Family | Site | A | B | Organ | Horizon | AUROC A | AUROC B | Δ A−B [95% CI] | q |
|---|---|---|---|---|---|---|---|---|---|
| benchmark | MGB (OOF) | PRISM (size-matched) | ETHOS | Cardiovascular | 24h | 0.821 | 0.833 | -0.011 [-0.019, -0.004] | 0.002 |
| benchmark | MGB (OOF) | PRISM (size-matched) | ETHOS | Neurologic | 24h | 0.805 | 0.818 | -0.013 [-0.025, -0.002] | 0.023 |
| head | MGB (OOF) | PRISM (size-matched) | PRISM-features-LR | Hepatic | 6h | 0.914 | 0.943 | -0.029 [-0.044, -0.014] | 0.000 |
| head | MGB (OOF) | PRISM (size-matched) | PRISM-features-LR | Renal | 6h | 0.964 | 0.973 | -0.009 [-0.016, -0.003] | 0.007 |
| representation | MGB (OOF) | PRISM-features-LR | ETHOS | Respiratory | 24h | 0.693 | 0.703 | -0.010 [-0.020, -0.001] | 0.034 |
| representation | MGB (OOF) | PRISM-features-LR | ETHOS | Cardiovascular | 6h | 0.863 | 0.883 | -0.020 [-0.027, -0.014] | 0.000 |
| representation | MGB (OOF) | PRISM-features-LR | ETHOS | Cardiovascular | 24h | 0.807 | 0.833 | -0.026 [-0.033, -0.018] | 0.000 |
| representation | MGB (OOF) | PRISM-features-LR | ETHOS | Neurologic | 6h | 0.842 | 0.872 | -0.030 [-0.040, -0.020] | 0.000 |
| representation | MGB (OOF) | PRISM-features-LR | ETHOS | Neurologic | 24h | 0.776 | 0.818 | -0.042 [-0.054, -0.030] | 0.000 |
| representation | MGB (OOF) | PRISM-features-LR | GenHPF | Neurologic | 6h | 0.842 | 0.878 | -0.036 [-0.046, -0.027] | 0.000 |
| representation | MGB (OOF) | PRISM-features-LR | GenHPF | Neurologic | 24h | 0.776 | 0.815 | -0.039 [-0.049, -0.029] | 0.000 |
| representation | MIMIC-IV | PRISM-features-LR | GenHPF | Cardiovascular | 6h | 0.744 | 0.784 | -0.040 [-0.066, -0.016] | 0.000 |
| representation | MIMIC-IV | PRISM-features-LR | GenHPF | Neurologic | 6h | 0.754 | 0.799 | -0.045 [-0.067, -0.022] | 0.000 |
| representation | MIMIC-IV | PRISM-features-LR | GenHPF | Neurologic | 24h | 0.736 | 0.757 | -0.021 [-0.040, -0.004] | 0.014 |
| lab | MIMIC-IV | PRISM (size-matched) | Single-measure LR | Hepatic | 6h | 0.859 | 0.899 | -0.040 [-0.075, -0.007] | 0.045 |
| benchmark | eICU-CRD | PRISM (size-matched) | ETHOS | Cardiovascular | 6h | 0.725 | 0.808 | -0.083 [-0.113, -0.050] | 0.000 |
| benchmark | eICU-CRD | PRISM (size-matched) | ETHOS | Cardiovascular | 24h | 0.722 | 0.755 | -0.032 [-0.058, -0.007] | 0.019 |
| benchmark | eICU-CRD | PRISM (size-matched) | ETHOS | Neurologic | 24h | 0.718 | 0.752 | -0.034 [-0.058, -0.012] | 0.003 |
| benchmark | eICU-CRD | PRISM (size-matched) | GenHPF | Cardiovascular | 6h | 0.725 | 0.817 | -0.092 [-0.124, -0.059] | 0.000 |
| benchmark | eICU-CRD | PRISM (size-matched) | GenHPF | Cardiovascular | 24h | 0.722 | 0.765 | -0.043 [-0.071, -0.019] | 0.000 |
| benchmark | eICU-CRD | PRISM (size-matched) | MEDS-Tab | Coagulation | 6h | 0.900 | 0.920 | -0.020 [-0.035, -0.005] | 0.005 |
| benchmark | eICU-CRD | PRISM (size-matched) | MEDS-Tab | Hepatic | 6h | 0.820 | 0.877 | -0.057 [-0.109, -0.003] | 0.046 |
| benchmark | eICU-CRD | PRISM (size-matched) | MEDS-Tab | Hepatic | 24h | 0.839 | 0.874 | -0.035 [-0.070, -0.001] | 0.050 |
| benchmark | eICU-CRD | PRISM (size-matched) | MEDS-Tab | Cardiovascular | 6h | 0.725 | 0.773 | -0.049 [-0.080, -0.015] | 0.005 |
| representation | eICU-CRD | PRISM-features-LR | ETHOS | Cardiovascular | 6h | 0.641 | 0.808 | -0.167 [-0.205, -0.131] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | ETHOS | Cardiovascular | 24h | 0.641 | 0.755 | -0.114 [-0.148, -0.082] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | ETHOS | Neurologic | 6h | 0.635 | 0.780 | -0.146 [-0.187, -0.107] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | ETHOS | Neurologic | 24h | 0.701 | 0.752 | -0.051 [-0.075, -0.029] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | GenHPF | Cardiovascular | 6h | 0.641 | 0.817 | -0.177 [-0.215, -0.140] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | GenHPF | Cardiovascular | 24h | 0.641 | 0.765 | -0.125 [-0.159, -0.091] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | GenHPF | Neurologic | 6h | 0.635 | 0.782 | -0.147 [-0.186, -0.111] | 0.000 |
| representation | eICU-CRD | PRISM-features-LR | CEHR-BERT | Cardiovascular | 6h | 0.641 | 0.696 | -0.055 [-0.102, -0.011] | 0.012 |
| representation | eICU-CRD | PRISM-features-LR | CEHR-GPT | Cardiovascular | 6h | 0.641 | 0.693 | -0.052 [-0.100, -0.005] | 0.037 |
| lab | eICU-CRD | PRISM (size-matched) | Single-measure LR | Hepatic | 6h | 0.820 | 0.880 | -0.060 [-0.109, -0.016] | 0.013 |
| lab | eICU-CRD | PRISM (size-matched) | Single-measure LR | Hepatic | 24h | 0.839 | 0.880 | -0.041 [-0.068, -0.014] | 0.007 |
| lab | eICU-CRD | PRISM (size-matched) | Single-measure LR | Renal | 6h | 0.928 | 0.951 | -0.023 [-0.040, -0.008] | 0.004 |
| lab | eICU-CRD | PRISM (size-matched) | Single-measure LR | Renal | 24h | 0.919 | 0.932 | -0.014 [-0.025, -0.004] | 0.009 |

### C1 to C7: mean AUROC over organs (difference from C1 on the same organs), mean AUPRC at 24 h, totals over the 72 tasks (C6: 12 respiratory tasks)

| Variant | Site | AUROC 6 h | AUROC 24 h | AUROC 48 h | AUROC 72 h | AUPRC 24 h | Σ at-risk n | Σ positives |
|---|---|---|---|---|---|---|---|---|
| C1 | MGB (OOF) | 0.912 (+0.000) | 0.885 (+0.000) | 0.873 (+0.000) | 0.868 (+0.000) | 0.423 | 49,099,773 | 3,393,295 |
| C1 | MIMIC-IV | 0.877 (+0.000) | 0.851 (+0.000) | 0.841 (+0.000) | 0.835 (+0.000) | 0.339 | 50,639,991 | 3,715,608 |
| C1 | eICU-CRD | 0.868 (+0.000) | 0.837 (+0.000) | 0.820 (+0.000) | 0.814 (+0.000) | 0.279 | 77,299,074 | 4,837,496 |
| C2 | MGB (OOF) | 0.912 (+0.000) | 0.886 (+0.001) | 0.876 (+0.003) | 0.872 (+0.004) | 0.432 | 48,182,680 | 3,393,295 |
| C2 | MIMIC-IV | 0.877 (+0.000) | 0.853 (+0.001) | 0.844 (+0.003) | 0.840 (+0.004) | 0.349 | 49,762,589 | 3,715,608 |
| C2 | eICU-CRD | 0.868 (+0.000) | 0.839 (+0.001) | 0.822 (+0.002) | 0.817 (+0.003) | 0.285 | 76,156,769 | 4,837,496 |
| C2x | MGB (OOF) | 0.912 (+0.001) | 0.887 (+0.002) | 0.876 (+0.003) | 0.872 (+0.004) | 0.425 | 47,034,793 | 3,202,311 |
| C2x | MIMIC-IV | 0.876 (-0.001) | 0.850 (-0.001) | 0.841 (-0.001) | 0.835 (+0.000) | 0.316 | 45,863,548 | 3,060,666 |
| C2x | eICU-CRD | 0.868 (+0.000) | 0.839 (+0.001) | 0.822 (+0.002) | 0.817 (+0.003) | 0.285 | 76,094,484 | 4,829,615 |
| C3 | MGB (OOF) | 0.893 (-0.019) | 0.821 (-0.064) | 0.801 (-0.072) | 0.791 (-0.076) | 0.389 | 49,099,773 | 4,291,032 |
| C3 | MIMIC-IV | 0.845 (-0.031) | 0.802 (-0.049) | 0.785 (-0.057) | 0.776 (-0.060) | 0.328 | 50,639,991 | 4,551,832 |
| C3 | eICU-CRD | 0.867 (-0.001) | 0.783 (-0.054) | 0.757 (-0.063) | 0.747 (-0.067) | 0.271 | 77,299,074 | 5,978,637 |
| C4 | MGB (OOF) | 0.911 (-0.001) | 0.877 (-0.008) | 0.852 (-0.021) | 0.836 (-0.032) | 0.466 | 33,995,313 | 3,393,295 |
| C4 | MIMIC-IV | 0.876 (-0.001) | 0.843 (-0.009) | 0.822 (-0.019) | 0.808 (-0.027) | 0.381 | 35,046,625 | 3,715,608 |
| C4 | eICU-CRD | 0.866 (-0.002) | 0.828 (-0.009) | 0.799 (-0.021) | 0.781 (-0.033) | 0.327 | 50,284,711 | 4,837,496 |
| C5 | MGB (OOF) | 0.929 (+0.017) | 0.900 (+0.015) | 0.883 (+0.010) | 0.874 (+0.006) | 0.451 | 38,176,981 | 1,778,866 |
| C5 | MIMIC-IV | 0.890 (+0.013) | 0.859 (+0.008) | 0.843 (+0.002) | 0.834 (-0.001) | 0.340 | 40,687,342 | 2,163,767 |
| C5 | eICU-CRD | 0.877 (+0.009) | 0.843 (+0.006) | 0.822 (+0.002) | 0.812 (-0.001) | 0.278 | 66,598,218 | 3,036,869 |
| C6 | MGB (OOF) | 0.717 (-0.045) | 0.674 (-0.074) | 0.660 (-0.098) | 0.667 (-0.099) | 0.622 | 387,091 | 177,058 |
| C6 | MIMIC-IV | 0.692 (-0.077) | 0.647 (-0.082) | 0.628 (-0.107) | 0.637 (-0.102) | 0.620 | 283,617 | 130,902 |
| C6 | eICU-CRD | 0.732 (+0.036) | 0.684 (+0.009) | 0.666 (-0.013) | 0.669 (-0.014) | 0.627 | 467,402 | 162,030 |
| C7 | MGB (OOF) | 0.893 (-0.019) | 0.870 (-0.015) | 0.860 (-0.013) | 0.855 (-0.012) | 0.390 | 20,574,585 | 1,487,326 |
| C7 | MIMIC-IV | 0.871 (-0.006) | 0.847 (-0.004) | 0.837 (-0.004) | 0.832 (-0.003) | 0.350 | 31,772,578 | 2,353,438 |
| C7 | eICU-CRD | 0.865 (-0.003) | 0.836 (-0.002) | 0.817 (-0.003) | 0.813 (-0.001) | 0.296 | 8,640,765 | 563,186 |

### C7 sepsis subgroup, full-grid models on full grids

| Site | Organ | AUROC 6 h [95% CI] | AUPRC 6 h | n 6 h | pos 6 h | AUROC 24 h [95% CI] | AUPRC 24 h | n 24 h | pos 24 h | AUROC 72 h [95% CI] | AUPRC 72 h | n 72 h | pos 72 h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MGB (OOF) | Respiratory | 0.727 [0.721, 0.733] | 0.238 | 129,039 | 12,861 | 0.723 [0.717, 0.730] | 0.498 | 129,059 | 36,909 | 0.750 [0.742, 0.758] | 0.702 | 129,063 | 58,574 |
| MGB (OOF) | Coagulation | 0.965 [0.963, 0.967] | 0.246 | 405,286 | 3,483 | 0.953 [0.951, 0.956] | 0.423 | 412,543 | 11,373 | 0.932 [0.927, 0.935] | 0.481 | 413,436 | 21,835 |
| MGB (OOF) | Hepatic | 0.963 [0.958, 0.967] | 0.171 | 280,678 | 1,190 | 0.950 [0.945, 0.955] | 0.275 | 287,348 | 4,020 | 0.921 [0.912, 0.929] | 0.326 | 290,593 | 8,215 |
| MGB (OOF) | Cardiovascular | 0.849 [0.844, 0.854] | 0.253 | 298,917 | 8,797 | 0.806 [0.801, 0.812] | 0.305 | 299,070 | 23,317 | 0.792 [0.785, 0.799] | 0.405 | 299,132 | 42,105 |
| MGB (OOF) | Neurologic | 0.873 [0.868, 0.878] | 0.338 | 180,730 | 5,824 | 0.823 [0.817, 0.829] | 0.366 | 181,107 | 15,255 | 0.802 [0.794, 0.810] | 0.446 | 181,254 | 26,492 |
| MGB (OOF) | Renal | 0.979 [0.977, 0.980] | 0.313 | 400,925 | 3,135 | 0.966 [0.964, 0.968] | 0.477 | 404,561 | 10,370 | 0.935 [0.931, 0.939] | 0.496 | 405,053 | 20,894 |
| MIMIC-IV | Respiratory | 0.720 [0.716, 0.724] | 0.341 | 197,063 | 25,623 | 0.704 [0.699, 0.708] | 0.557 | 197,113 | 67,885 | 0.732 [0.726, 0.738] | 0.742 | 197,129 | 100,487 |
| MIMIC-IV | Coagulation | 0.962 [0.960, 0.964] | 0.236 | 669,334 | 5,588 | 0.953 [0.951, 0.955] | 0.396 | 681,137 | 17,800 | 0.936 [0.933, 0.939] | 0.469 | 682,243 | 32,433 |
| MIMIC-IV | Hepatic | 0.925 [0.918, 0.931] | 0.132 | 234,907 | 1,781 | 0.918 [0.913, 0.924] | 0.251 | 240,587 | 5,920 | 0.893 [0.886, 0.900] | 0.312 | 247,013 | 11,362 |
| MIMIC-IV | Cardiovascular | 0.828 [0.823, 0.833] | 0.092 | 590,557 | 8,090 | 0.775 [0.769, 0.781] | 0.139 | 590,874 | 23,475 | 0.751 [0.744, 0.757] | 0.200 | 591,185 | 45,139 |
| MIMIC-IV | Neurologic | 0.823 [0.818, 0.827] | 0.227 | 304,748 | 10,026 | 0.779 [0.774, 0.784] | 0.303 | 304,847 | 28,205 | 0.765 [0.758, 0.771] | 0.402 | 304,860 | 48,511 |
| MIMIC-IV | Renal | 0.968 [0.967, 0.970] | 0.289 | 623,379 | 5,800 | 0.953 [0.950, 0.955] | 0.453 | 631,020 | 19,802 | 0.916 [0.913, 0.920] | 0.474 | 631,818 | 39,443 |
| eICU-CRD (treatment-table proxy) | Respiratory | 0.657 [0.649, 0.664] | 0.234 | 50,451 | 6,894 | 0.633 [0.623, 0.642] | 0.514 | 50,474 | 19,736 | 0.665 [0.654, 0.676] | 0.705 | 50,494 | 28,376 |
| eICU-CRD (treatment-table proxy) | Coagulation | 0.965 [0.961, 0.969] | 0.289 | 163,480 | 1,388 | 0.949 [0.944, 0.954] | 0.407 | 167,093 | 4,808 | 0.919 [0.912, 0.926] | 0.452 | 168,786 | 8,893 |
| eICU-CRD (treatment-table proxy) | Hepatic | 0.925 [0.909, 0.941] | 0.114 | 66,138 | 321 | 0.909 [0.895, 0.924] | 0.172 | 67,524 | 1,142 | 0.883 [0.863, 0.901] | 0.243 | 69,119 | 2,263 |
| eICU-CRD (treatment-table proxy) | Cardiovascular | 0.866 [0.857, 0.875] | 0.075 | 194,857 | 1,534 | 0.806 [0.794, 0.818] | 0.106 | 194,875 | 4,048 | 0.757 [0.741, 0.773] | 0.130 | 194,881 | 7,393 |
| eICU-CRD (treatment-table proxy) | Neurologic | 0.819 [0.809, 0.829] | 0.128 | 84,512 | 2,083 | 0.774 [0.763, 0.785] | 0.223 | 84,796 | 6,184 | 0.759 [0.747, 0.770] | 0.321 | 84,916 | 11,047 |
| eICU-CRD (treatment-table proxy) | Renal | 0.958 [0.954, 0.962] | 0.187 | 150,745 | 1,120 | 0.943 [0.937, 0.948] | 0.355 | 153,658 | 3,958 | 0.893 [0.883, 0.903] | 0.365 | 154,725 | 7,446 |

### Full-grid PRISM: mean AUROC over organs by horizon

| Horizon (h) | MGB (OOF) | MIMIC-IV | eICU-CRD |
|---|---|---|---|
| 6 | 0.912 | 0.877 | 0.868 |
| 12 | 0.899 | 0.862 | 0.852 |
| 18 | 0.89 | 0.855 | 0.841 |
| 24 | 0.885 | 0.851 | 0.837 |
| 30 | 0.881 | 0.848 | 0.833 |
| 36 | 0.878 | 0.846 | 0.829 |
| 42 | 0.875 | 0.843 | 0.824 |
| 48 | 0.873 | 0.841 | 0.82 |
| 54 | 0.872 | 0.839 | 0.819 |
| 60 | 0.87 | 0.838 | 0.817 |
| 66 | 0.869 | 0.836 | 0.815 |
| 72 | 0.868 | 0.835 | 0.814 |

### Full-grid PRISM, MGB (OOF): AUROC by organ and horizon

| Horizon (h) | Respiratory | Coagulation | Hepatic | Cardiovascular | Neurologic | Renal |
|---|---|---|---|---|---|---|
| 6 | 0.763 | 0.961 | 0.958 | 0.904 | 0.907 | 0.978 |
| 12 | 0.749 | 0.957 | 0.956 | 0.877 | 0.878 | 0.975 |
| 18 | 0.744 | 0.953 | 0.949 | 0.86 | 0.862 | 0.97 |
| 24 | 0.748 | 0.95 | 0.946 | 0.85 | 0.853 | 0.965 |
| 30 | 0.75 | 0.946 | 0.942 | 0.843 | 0.847 | 0.959 |
| 36 | 0.752 | 0.944 | 0.937 | 0.837 | 0.842 | 0.954 |
| 42 | 0.755 | 0.941 | 0.933 | 0.834 | 0.838 | 0.95 |
| 48 | 0.758 | 0.938 | 0.928 | 0.832 | 0.836 | 0.946 |
| 54 | 0.76 | 0.936 | 0.926 | 0.83 | 0.834 | 0.943 |
| 60 | 0.763 | 0.934 | 0.924 | 0.828 | 0.833 | 0.94 |
| 66 | 0.765 | 0.931 | 0.921 | 0.827 | 0.831 | 0.937 |
| 72 | 0.766 | 0.929 | 0.919 | 0.825 | 0.83 | 0.935 |

### Full-grid PRISM, MIMIC-IV: AUROC by organ and horizon

| Horizon (h) | Respiratory | Coagulation | Hepatic | Cardiovascular | Neurologic | Renal |
|---|---|---|---|---|---|---|
| 6 | 0.768 | 0.94 | 0.918 | 0.841 | 0.826 | 0.967 |
| 12 | 0.738 | 0.946 | 0.917 | 0.81 | 0.799 | 0.964 |
| 18 | 0.723 | 0.946 | 0.917 | 0.794 | 0.79 | 0.958 |
| 24 | 0.729 | 0.942 | 0.916 | 0.784 | 0.783 | 0.953 |
| 30 | 0.728 | 0.943 | 0.915 | 0.778 | 0.78 | 0.946 |
| 36 | 0.731 | 0.941 | 0.912 | 0.774 | 0.776 | 0.941 |
| 42 | 0.732 | 0.938 | 0.907 | 0.77 | 0.774 | 0.936 |
| 48 | 0.735 | 0.936 | 0.904 | 0.768 | 0.773 | 0.933 |
| 54 | 0.736 | 0.934 | 0.901 | 0.765 | 0.772 | 0.927 |
| 60 | 0.738 | 0.931 | 0.898 | 0.765 | 0.77 | 0.925 |
| 66 | 0.739 | 0.929 | 0.895 | 0.762 | 0.769 | 0.921 |
| 72 | 0.74 | 0.927 | 0.893 | 0.762 | 0.769 | 0.92 |

### Full-grid PRISM, eICU-CRD: AUROC by organ and horizon

| Horizon (h) | Respiratory | Coagulation | Hepatic | Cardiovascular | Neurologic | Renal |
|---|---|---|---|---|---|---|
| 6 | 0.697 | 0.944 | 0.915 | 0.861 | 0.84 | 0.95 |
| 12 | 0.674 | 0.941 | 0.91 | 0.836 | 0.808 | 0.941 |
| 18 | 0.664 | 0.938 | 0.909 | 0.815 | 0.788 | 0.933 |
| 24 | 0.675 | 0.934 | 0.905 | 0.802 | 0.778 | 0.931 |
| 30 | 0.674 | 0.933 | 0.903 | 0.792 | 0.772 | 0.924 |
| 36 | 0.677 | 0.929 | 0.899 | 0.782 | 0.766 | 0.918 |
| 42 | 0.679 | 0.924 | 0.892 | 0.777 | 0.761 | 0.912 |
| 48 | 0.68 | 0.921 | 0.886 | 0.77 | 0.757 | 0.906 |
| 54 | 0.682 | 0.919 | 0.889 | 0.769 | 0.754 | 0.904 |
| 60 | 0.682 | 0.916 | 0.883 | 0.764 | 0.754 | 0.901 |
| 66 | 0.684 | 0.914 | 0.882 | 0.761 | 0.751 | 0.897 |
| 72 | 0.682 | 0.911 | 0.88 | 0.761 | 0.754 | 0.894 |

### Full grid: PRISM minus single-measure LR

| Site | Organ | Horizon | PRISM | Single-measure | Δ [95% CI] | q |
|---|---|---|---|---|---|---|
| MGB (OOF) | Respiratory | 6h | 0.763 | 0.583 | +0.179 [+0.175, +0.184] | 0.000 |
| MGB (OOF) | Respiratory | 24h | 0.748 | 0.587 | +0.161 [+0.156, +0.166] | 0.000 |
| MGB (OOF) | Coagulation | 6h | 0.961 | 0.926 | +0.035 [+0.034, +0.037] | 0.000 |
| MGB (OOF) | Coagulation | 24h | 0.950 | 0.913 | +0.037 [+0.035, +0.039] | 0.000 |
| MGB (OOF) | Hepatic | 6h | 0.958 | 0.920 | +0.039 [+0.034, +0.044] | 0.000 |
| MGB (OOF) | Hepatic | 24h | 0.946 | 0.919 | +0.026 [+0.023, +0.029] | 0.000 |
| MGB (OOF) | Cardiovascular | 6h | 0.904 | 0.694 | +0.211 [+0.207, +0.214] | 0.000 |
| MGB (OOF) | Cardiovascular | 24h | 0.850 | 0.663 | +0.187 [+0.184, +0.191] | 0.000 |
| MGB (OOF) | Neurologic | 6h | 0.907 | 0.749 | +0.158 [+0.155, +0.162] | 0.000 |
| MGB (OOF) | Neurologic | 24h | 0.853 | 0.689 | +0.164 [+0.159, +0.168] | 0.000 |
| MGB (OOF) | Renal | 6h | 0.978 | 0.969 | +0.008 [+0.007, +0.010] | 0.000 |
| MGB (OOF) | Renal | 24h | 0.965 | 0.944 | +0.021 [+0.019, +0.022] | 0.000 |
| MGB (OOF) | Mean | 6h | 0.912 | 0.807 | +0.105 [+0.104, +0.107] |  |
| MGB (OOF) | Mean | 24h | 0.885 | 0.786 | +0.099 [+0.098, +0.101] |  |
| MIMIC-IV | Respiratory | 6h | 0.768 | 0.599 | +0.170 [+0.166, +0.174] | 0.000 |
| MIMIC-IV | Respiratory | 24h | 0.729 | 0.586 | +0.144 [+0.140, +0.148] | 0.000 |
| MIMIC-IV | Coagulation | 6h | 0.940 | 0.916 | +0.024 [+0.022, +0.025] | 0.000 |
| MIMIC-IV | Coagulation | 24h | 0.942 | 0.911 | +0.032 [+0.030, +0.033] | 0.000 |
| MIMIC-IV | Hepatic | 6h | 0.918 | 0.911 | +0.007 [+0.002, +0.011] | 0.000 |
| MIMIC-IV | Hepatic | 24h | 0.916 | 0.897 | +0.020 [+0.016, +0.023] | 0.000 |
| MIMIC-IV | Cardiovascular | 6h | 0.841 | 0.636 | +0.205 [+0.199, +0.210] | 0.000 |
| MIMIC-IV | Cardiovascular | 24h | 0.784 | 0.610 | +0.173 [+0.168, +0.178] | 0.000 |
| MIMIC-IV | Neurologic | 6h | 0.826 | 0.714 | +0.112 [+0.108, +0.117] | 0.000 |
| MIMIC-IV | Neurologic | 24h | 0.783 | 0.666 | +0.117 [+0.113, +0.122] | 0.000 |
| MIMIC-IV | Renal | 6h | 0.967 | 0.958 | +0.009 [+0.007, +0.010] | 0.000 |
| MIMIC-IV | Renal | 24h | 0.953 | 0.931 | +0.023 [+0.021, +0.024] | 0.000 |
| MIMIC-IV | Mean | 6h | 0.877 | 0.789 | +0.088 [+0.086, +0.089] |  |
| MIMIC-IV | Mean | 24h | 0.851 | 0.767 | +0.085 [+0.083, +0.086] |  |
| eICU-CRD | Respiratory | 6h | 0.697 | 0.594 | +0.103 [+0.100, +0.106] | 0.000 |
| eICU-CRD | Respiratory | 24h | 0.675 | 0.586 | +0.088 [+0.085, +0.092] | 0.000 |
| eICU-CRD | Coagulation | 6h | 0.944 | 0.916 | +0.028 [+0.026, +0.029] | 0.000 |
| eICU-CRD | Coagulation | 24h | 0.934 | 0.904 | +0.030 [+0.029, +0.032] | 0.000 |
| eICU-CRD | Hepatic | 6h | 0.915 | 0.904 | +0.010 [+0.005, +0.015] | 0.000 |
| eICU-CRD | Hepatic | 24h | 0.905 | 0.892 | +0.014 [+0.010, +0.018] | 0.000 |
| eICU-CRD | Cardiovascular | 6h | 0.861 | 0.698 | +0.163 [+0.158, +0.167] | 0.000 |
| eICU-CRD | Cardiovascular | 24h | 0.802 | 0.663 | +0.139 [+0.134, +0.144] | 0.000 |
| eICU-CRD | Neurologic | 6h | 0.840 | 0.707 | +0.133 [+0.129, +0.137] | 0.000 |
| eICU-CRD | Neurologic | 24h | 0.778 | 0.679 | +0.098 [+0.095, +0.103] | 0.000 |
| eICU-CRD | Renal | 6h | 0.950 | 0.942 | +0.008 [+0.007, +0.010] | 0.000 |
| eICU-CRD | Renal | 24h | 0.931 | 0.919 | +0.011 [+0.010, +0.013] | 0.000 |
| eICU-CRD | Mean | 6h | 0.868 | 0.793 | +0.074 [+0.073, +0.076] |  |
| eICU-CRD | Mean | 24h | 0.837 | 0.774 | +0.064 [+0.062, +0.065] |  |

### Full grid: SOFA-feature ablation (all features minus no-SOFA refit)

| Site | Organ | Horizon | All features | No SOFA features | Δ [95% CI] | q |
|---|---|---|---|---|---|---|
| MGB (OOF) | Respiratory | 6h | 0.763 | 0.754 | +0.008 [+0.007, +0.009] | 0.000 |
| MGB (OOF) | Respiratory | 24h | 0.748 | 0.739 | +0.008 [+0.007, +0.009] | 0.000 |
| MGB (OOF) | Coagulation | 6h | 0.961 | 0.961 | -0.000 [-0.001, +0.000] | 0.574 |
| MGB (OOF) | Coagulation | 24h | 0.950 | 0.949 | +0.000 [-0.000, +0.001] | 0.080 |
| MGB (OOF) | Hepatic | 6h | 0.958 | 0.956 | +0.002 [-0.000, +0.005] | 0.080 |
| MGB (OOF) | Hepatic | 24h | 0.946 | 0.945 | +0.000 [-0.001, +0.001] | 0.529 |
| MGB (OOF) | Cardiovascular | 6h | 0.904 | 0.901 | +0.004 [+0.003, +0.004] | 0.000 |
| MGB (OOF) | Cardiovascular | 24h | 0.850 | 0.846 | +0.004 [+0.003, +0.005] | 0.000 |
| MGB (OOF) | Neurologic | 6h | 0.907 | 0.904 | +0.003 [+0.003, +0.004] | 0.000 |
| MGB (OOF) | Neurologic | 24h | 0.853 | 0.849 | +0.004 [+0.003, +0.004] | 0.000 |
| MGB (OOF) | Renal | 6h | 0.978 | 0.978 | -0.000 [-0.001, +0.001] | 0.705 |
| MGB (OOF) | Renal | 24h | 0.965 | 0.964 | +0.001 [+0.000, +0.001] | 0.007 |
| MIMIC-IV | Respiratory | 6h | 0.768 | 0.760 | +0.009 [+0.008, +0.010] | 0.000 |
| MIMIC-IV | Respiratory | 24h | 0.729 | 0.721 | +0.009 [+0.008, +0.010] | 0.000 |
| MIMIC-IV | Coagulation | 6h | 0.940 | 0.931 | +0.009 [+0.008, +0.009] | 0.000 |
| MIMIC-IV | Coagulation | 24h | 0.942 | 0.942 | +0.000 [-0.000, +0.001] | 0.080 |
| MIMIC-IV | Hepatic | 6h | 0.918 | 0.915 | +0.003 [+0.000, +0.006] | 0.053 |
| MIMIC-IV | Hepatic | 24h | 0.916 | 0.916 | +0.001 [-0.001, +0.002] | 0.451 |
| MIMIC-IV | Cardiovascular | 6h | 0.841 | 0.832 | +0.009 [+0.008, +0.010] | 0.000 |
| MIMIC-IV | Cardiovascular | 24h | 0.784 | 0.775 | +0.009 [+0.007, +0.010] | 0.000 |
| MIMIC-IV | Neurologic | 6h | 0.826 | 0.826 | +0.000 [-0.001, +0.002] | 0.862 |
| MIMIC-IV | Neurologic | 24h | 0.783 | 0.780 | +0.003 [+0.002, +0.004] | 0.000 |
| MIMIC-IV | Renal | 6h | 0.967 | 0.967 | -0.000 [-0.001, +0.001] | 0.520 |
| MIMIC-IV | Renal | 24h | 0.953 | 0.953 | -0.000 [-0.001, +0.000] | 0.375 |
| eICU-CRD | Respiratory | 6h | 0.697 | 0.679 | +0.017 [+0.016, +0.019] | 0.000 |
| eICU-CRD | Respiratory | 24h | 0.675 | 0.656 | +0.019 [+0.016, +0.022] | 0.000 |
| eICU-CRD | Coagulation | 6h | 0.944 | 0.939 | +0.005 [+0.004, +0.005] | 0.000 |
| eICU-CRD | Coagulation | 24h | 0.934 | 0.934 | +0.000 [-0.000, +0.001] | 0.332 |
| eICU-CRD | Hepatic | 6h | 0.915 | 0.912 | +0.003 [-0.001, +0.006] | 0.141 |
| eICU-CRD | Hepatic | 24h | 0.905 | 0.899 | +0.006 [+0.004, +0.008] | 0.000 |
| eICU-CRD | Cardiovascular | 6h | 0.861 | 0.836 | +0.025 [+0.023, +0.027] | 0.000 |
| eICU-CRD | Cardiovascular | 24h | 0.802 | 0.773 | +0.029 [+0.027, +0.032] | 0.000 |
| eICU-CRD | Neurologic | 6h | 0.840 | 0.840 | -0.000 [-0.002, +0.001] | 0.862 |
| eICU-CRD | Neurologic | 24h | 0.778 | 0.773 | +0.005 [+0.004, +0.006] | 0.000 |
| eICU-CRD | Renal | 6h | 0.950 | 0.949 | +0.002 [+0.000, +0.003] | 0.016 |
| eICU-CRD | Renal | 24h | 0.931 | 0.932 | -0.001 [-0.001, -0.000] | 0.000 |

### Full grid: position-feature ablation (with minus without)

| Site | Organ | Horizon | With | Without | Δ [95% CI] | q |
|---|---|---|---|---|---|---|
| MGB (OOF) | Respiratory | 6h | 0.763 | 0.762 | +0.000 [-0.001, +0.001] | 0.892 |
| MGB (OOF) | Respiratory | 24h | 0.748 | 0.747 | +0.001 [+0.000, +0.001] | 0.016 |
| MGB (OOF) | Coagulation | 6h | 0.961 | 0.961 | +0.000 [-0.000, +0.001] | 0.696 |
| MGB (OOF) | Coagulation | 24h | 0.950 | 0.949 | +0.000 [+0.000, +0.001] | 0.016 |
| MGB (OOF) | Hepatic | 6h | 0.958 | 0.958 | -0.000 [-0.003, +0.002] | 0.892 |
| MGB (OOF) | Hepatic | 24h | 0.946 | 0.945 | +0.000 [-0.001, +0.001] | 0.675 |
| MGB (OOF) | Cardiovascular | 6h | 0.904 | 0.904 | +0.000 [+0.000, +0.001] | 0.072 |
| MGB (OOF) | Cardiovascular | 24h | 0.850 | 0.849 | +0.001 [+0.000, +0.001] | 0.048 |
| MGB (OOF) | Neurologic | 6h | 0.907 | 0.907 | +0.000 [-0.000, +0.001] | 0.718 |
| MGB (OOF) | Neurologic | 24h | 0.853 | 0.852 | +0.001 [+0.000, +0.002] | 0.016 |
| MGB (OOF) | Renal | 6h | 0.978 | 0.977 | +0.000 [-0.000, +0.001] | 0.542 |
| MGB (OOF) | Renal | 24h | 0.965 | 0.964 | +0.000 [-0.000, +0.001] | 0.384 |
| MGB (OOF) | Mean | 6h | 0.912 | 0.912 | +0.000 [-0.000, +0.001] |  |
| MGB (OOF) | Mean | 24h | 0.885 | 0.884 | +0.001 [+0.000, +0.001] |  |
| MIMIC-IV | Respiratory | 6h | 0.768 | 0.767 | +0.001 [+0.001, +0.002] | 0.000 |
| MIMIC-IV | Respiratory | 24h | 0.729 | 0.727 | +0.003 [+0.002, +0.003] | 0.000 |
| MIMIC-IV | Coagulation | 6h | 0.940 | 0.937 | +0.003 [+0.002, +0.004] | 0.000 |
| MIMIC-IV | Coagulation | 24h | 0.942 | 0.943 | -0.000 [-0.001, -0.000] | 0.012 |
| MIMIC-IV | Hepatic | 6h | 0.918 | 0.909 | +0.009 [+0.005, +0.013] | 0.000 |
| MIMIC-IV | Hepatic | 24h | 0.916 | 0.917 | -0.001 [-0.002, +0.000] | 0.209 |
| MIMIC-IV | Cardiovascular | 6h | 0.841 | 0.840 | +0.001 [+0.000, +0.002] | 0.062 |
| MIMIC-IV | Cardiovascular | 24h | 0.784 | 0.783 | +0.001 [-0.000, +0.001] | 0.132 |
| MIMIC-IV | Neurologic | 6h | 0.826 | 0.826 | +0.001 [-0.000, +0.002] | 0.328 |
| MIMIC-IV | Neurologic | 24h | 0.783 | 0.783 | +0.000 [-0.000, +0.001] | 0.328 |
| MIMIC-IV | Renal | 6h | 0.967 | 0.966 | +0.001 [-0.000, +0.002] | 0.187 |
| MIMIC-IV | Renal | 24h | 0.953 | 0.952 | +0.001 [+0.000, +0.001] | 0.000 |
| MIMIC-IV | Mean | 6h | 0.877 | 0.874 | +0.003 [+0.002, +0.003] |  |
| MIMIC-IV | Mean | 24h | 0.851 | 0.851 | +0.001 [+0.000, +0.001] |  |
| eICU-CRD | Respiratory | 6h | 0.697 | 0.692 | +0.005 [+0.004, +0.006] | 0.000 |
| eICU-CRD | Respiratory | 24h | 0.675 | 0.674 | +0.000 [-0.001, +0.003] | 0.833 |
| eICU-CRD | Coagulation | 6h | 0.944 | 0.940 | +0.004 [+0.003, +0.005] | 0.000 |
| eICU-CRD | Coagulation | 24h | 0.934 | 0.934 | +0.000 [-0.000, +0.000] | 0.926 |
| eICU-CRD | Hepatic | 6h | 0.915 | 0.909 | +0.006 [+0.002, +0.009] | 0.004 |
| eICU-CRD | Hepatic | 24h | 0.905 | 0.908 | -0.002 [-0.004, -0.001] | 0.004 |
| eICU-CRD | Cardiovascular | 6h | 0.861 | 0.857 | +0.004 [+0.003, +0.005] | 0.000 |
| eICU-CRD | Cardiovascular | 24h | 0.802 | 0.802 | -0.000 [-0.001, +0.001] | 0.806 |
| eICU-CRD | Neurologic | 6h | 0.840 | 0.841 | -0.001 [-0.002, -0.000] | 0.038 |
| eICU-CRD | Neurologic | 24h | 0.778 | 0.777 | +0.001 [-0.000, +0.002] | 0.198 |
| eICU-CRD | Renal | 6h | 0.950 | 0.946 | +0.004 [+0.003, +0.005] | 0.000 |
| eICU-CRD | Renal | 24h | 0.931 | 0.931 | +0.000 [-0.000, +0.001] | 0.806 |
| eICU-CRD | Mean | 6h | 0.868 | 0.864 | +0.003 [+0.003, +0.004] |  |
| eICU-CRD | Mean | 24h | 0.837 | 0.838 | -0.000 [-0.001, +0.000] |  |

### Full grid: enrichment at 24 h against generic and organ-specific rules (stays)

| Site | Organ | Arm | Rule | Comparator | Flagged | PPV | Sensitivity | NNS | Fold (95% CI) | Sens. attained |
|---|---|---|---|---|---|---|---|---|---|---|
| MGB (OOF) | Respiratory | comparator | SOFA>=2 | SOFA>=2 | 43,200 | 38.7% | 65.4% | 2.6 |  |  |
| MGB (OOF) | Respiratory | oof | PRISM (matched sensitivity) | SOFA>=2 | 33,620 | 49.8% | 65.5% | 2.0 | 1.29 (1.28–1.30) | True |
| MGB (OOF) | Respiratory | comparator | qSOFA>=2 | qSOFA>=2 | 36,607 | 37.1% | 53.0% | 2.7 |  |  |
| MGB (OOF) | Respiratory | comparator | subscore=1 | subscore=1 | 45,390 | 38.4% | 68.1% | 2.6 |  |  |
| MGB (OOF) | Respiratory | oof | PRISM (matched sensitivity) | subscore=1 | 36,347 | 48.0% | 68.2% | 2.1 | 1.25 (1.24–1.26) | True |
| MGB (OOF) | Coagulation | comparator | SOFA>=2 | SOFA>=2 | 76,364 | 6.0% | 51.6% | 16.7 |  |  |
| MGB (OOF) | Coagulation | oof | PRISM (matched sensitivity) | SOFA>=2 | 10,967 | 42.0% | 52.0% | 2.4 | 7.02 (6.84–7.19) | True |
| MGB (OOF) | Coagulation | comparator | qSOFA>=2 | qSOFA>=2 | 67,610 | 5.9% | 45.1% | 16.9 |  |  |
| MGB (OOF) | Coagulation | comparator | subscore=1 | subscore=1 | 29,509 | 16.8% | 55.9% | 6.0 |  |  |
| MGB (OOF) | Coagulation | oof | PRISM (matched sensitivity) | subscore=1 | 13,845 | 35.8% | 56.0% | 2.8 | 2.13 (2.10–2.18) | True |
| MGB (OOF) | Hepatic | comparator | SOFA>=2 | SOFA>=2 | 58,946 | 2.6% | 56.6% | 38.0 |  |  |
| MGB (OOF) | Hepatic | oof | PRISM (matched sensitivity) | SOFA>=2 | 9,983 | 15.6% | 56.7% | 6.4 | 5.92 (5.74–6.10) | True |
| MGB (OOF) | Hepatic | comparator | qSOFA>=2 | qSOFA>=2 | 51,409 | 2.6% | 48.3% | 38.8 |  |  |
| MGB (OOF) | Hepatic | comparator | subscore=1 | subscore=1 | 11,239 | 12.0% | 49.1% | 8.3 |  |  |
| MGB (OOF) | Hepatic | oof | PRISM (matched sensitivity) | subscore=1 | 5,508 | 24.5% | 49.3% | 4.1 | 2.05 (1.97–2.13) | True |
| MGB (OOF) | Cardiovascular | comparator | SOFA>=2 | SOFA>=2 | 77,322 | 26.8% | 84.6% | 3.7 |  |  |
| MGB (OOF) | Cardiovascular | oof | PRISM (matched sensitivity) | SOFA>=2 | 61,807 | 33.5% | 84.6% | 3.0 | 1.25 (1.25–1.26) | True |
| MGB (OOF) | Cardiovascular | comparator | qSOFA>=2 | qSOFA>=2 | 64,262 | 21.4% | 56.2% | 4.7 |  |  |
| MGB (OOF) | Cardiovascular | comparator | subscore=1 | subscore=1 | 61,845 | 30.3% | 76.5% | 3.3 |  |  |
| MGB (OOF) | Cardiovascular | oof | PRISM (matched sensitivity) | subscore=1 | 39,083 | 48.1% | 76.7% | 2.1 | 1.59 (1.57–1.60) | True |
| MGB (OOF) | Neurologic | comparator | SOFA>=2 | SOFA>=2 | 57,036 | 19.5% | 76.4% | 5.1 |  |  |
| MGB (OOF) | Neurologic | oof | PRISM (matched sensitivity) | SOFA>=2 | 38,780 | 28.7% | 76.5% | 3.5 | 1.47 (1.46–1.48) | True |
| MGB (OOF) | Neurologic | comparator | qSOFA>=2 | qSOFA>=2 | 48,839 | 16.8% | 56.2% | 6.0 |  |  |
| MGB (OOF) | Neurologic | comparator | subscore=1 | subscore=1 | 28,969 | 16.8% | 33.4% | 6.0 |  |  |
| MGB (OOF) | Neurologic | oof | PRISM (matched sensitivity) | subscore=1 | 6,776 | 75.2% | 35.0% | 1.3 | 4.49 (4.37–4.62) | True |
| MGB (OOF) | Renal | comparator | SOFA>=2 | SOFA>=2 | 73,996 | 3.2% | 47.1% | 30.8 |  |  |
| MGB (OOF) | Renal | oof | PRISM (matched sensitivity) | SOFA>=2 | 4,764 | 53.7% | 50.1% | 1.9 | 16.53 (15.89–17.20) | True |
| MGB (OOF) | Renal | comparator | qSOFA>=2 | qSOFA>=2 | 66,202 | 3.3% | 43.1% | 30.1 |  |  |
| MGB (OOF) | Renal | comparator | subscore=1 | subscore=1 | 26,670 | 10.0% | 52.3% | 10.0 |  |  |
| MGB (OOF) | Renal | oof | PRISM (matched sensitivity) | subscore=1 | 5,350 | 50.4% | 52.8% | 2.0 | 5.04 (4.87–5.22) | True |
| MGB (OOF) | Renal | comparator | KDIGO creatinine | KDIGO creatinine | 15,545 | 11.5% | 35.2% | 8.7 |  |  |
| MGB (OOF) | Renal | oof | PRISM (matched sensitivity) | KDIGO creatinine | 3,358 | 61.3% | 40.4% | 1.6 | 5.32 (5.09–5.55) | True |
| MIMIC-IV | Respiratory | comparator | SOFA>=2 | SOFA>=2 | 56,904 | 43.5% | 55.4% | 2.3 |  |  |
| MIMIC-IV | Respiratory | transported | PRISM (matched sensitivity) | SOFA>=2 | 34,768 | 72.6% | 56.4% | 1.4 | 1.67 (1.65–1.68) | True |
| MIMIC-IV | Respiratory | transported | PRISM (MGB threshold) | SOFA>=2 | 55,418 | 61.2% | 75.8% | 1.6 | 1.40 (1.39–1.42) | True |
| MIMIC-IV | Respiratory | comparator | qSOFA>=2 | qSOFA>=2 | 45,104 | 39.2% | 39.5% | 2.6 |  |  |
| MIMIC-IV | Respiratory | comparator | subscore=1 | subscore=1 | 54,371 | 41.1% | 49.9% | 2.4 |  |  |
| MIMIC-IV | Respiratory | transported | PRISM (matched sensitivity) | subscore=1 | 30,411 | 74.6% | 50.7% | 1.3 | 1.82 (1.80–1.84) | True |
| MIMIC-IV | Respiratory | transported | PRISM (MGB threshold) | subscore=1 | 59,694 | 58.7% | 78.3% | 1.7 | 1.43 (1.42–1.44) | True |
| MIMIC-IV | Coagulation | comparator | SOFA>=2 | SOFA>=2 | 79,825 | 5.4% | 48.4% | 18.5 |  |  |
| MIMIC-IV | Coagulation | transported | PRISM (matched sensitivity) | SOFA>=2 | 14,088 | 30.9% | 48.7% | 3.2 | 5.70 (5.56–5.85) | True |
| MIMIC-IV | Coagulation | transported | PRISM (MGB threshold) | SOFA>=2 | 8,560 | 40.6% | 38.9% | 2.5 | 7.50 (7.27–7.72) | True |
| MIMIC-IV | Coagulation | comparator | qSOFA>=2 | qSOFA>=2 | 68,438 | 4.8% | 37.0% | 20.7 |  |  |
| MIMIC-IV | Coagulation | comparator | subscore=1 | subscore=1 | 30,377 | 16.3% | 55.3% | 6.1 |  |  |
| MIMIC-IV | Coagulation | transported | PRISM (matched sensitivity) | subscore=1 | 43,103 | 11.5% | 55.3% | 8.7 | 0.70 (0.69–0.71) | True |
| MIMIC-IV | Coagulation | transported | PRISM (MGB threshold) | subscore=1 | 11,280 | 35.6% | 44.9% | 2.8 | 2.19 (2.14–2.24) | True |
| MIMIC-IV | Hepatic | comparator | SOFA>=2 | SOFA>=2 | 48,127 | 2.8% | 53.2% | 35.3 |  |  |
| MIMIC-IV | Hepatic | transported | PRISM (matched sensitivity) | SOFA>=2 | 10,596 | 12.9% | 53.3% | 7.8 | 4.55 (4.39–4.72) | True |
| MIMIC-IV | Hepatic | transported | PRISM (MGB threshold) | SOFA>=2 | 7,060 | 17.2% | 47.2% | 5.8 | 6.05 (5.80–6.33) | True |
| MIMIC-IV | Hepatic | comparator | qSOFA>=2 | qSOFA>=2 | 39,848 | 2.4% | 37.8% | 41.1 |  |  |
| MIMIC-IV | Hepatic | comparator | subscore=1 | subscore=1 | 10,123 | 13.3% | 52.6% | 7.5 |  |  |
| MIMIC-IV | Hepatic | transported | PRISM (matched sensitivity) | subscore=1 | 10,596 | 12.9% | 53.3% | 7.8 | 0.97 (0.94–1.00) | True |
| MIMIC-IV | Hepatic | transported | PRISM (MGB threshold) | subscore=1 | 3,943 | 24.9% | 38.2% | 4.0 | 1.86 (1.79–1.95) | True |
| MIMIC-IV | Cardiovascular | comparator | SOFA>=2 | SOFA>=2 | 76,889 | 7.3% | 59.2% | 13.8 |  |  |
| MIMIC-IV | Cardiovascular | transported | PRISM (matched sensitivity) | SOFA>=2 | 47,901 | 11.8% | 60.1% | 8.5 | 1.63 (1.61–1.65) | True |
| MIMIC-IV | Cardiovascular | transported | PRISM (MGB threshold) | SOFA>=2 | 51,677 | 11.1% | 61.1% | 9.0 | 1.54 (1.52–1.55) | True |
| MIMIC-IV | Cardiovascular | comparator | qSOFA>=2 | qSOFA>=2 | 65,757 | 7.0% | 49.0% | 14.2 |  |  |
| MIMIC-IV | Cardiovascular | comparator | subscore=1 | subscore=1 | 64,007 | 7.4% | 50.5% | 13.4 |  |  |
| MIMIC-IV | Cardiovascular | transported | PRISM (matched sensitivity) | subscore=1 | 29,242 | 16.4% | 50.9% | 6.1 | 2.21 (2.16–2.26) | True |
| MIMIC-IV | Cardiovascular | transported | PRISM (MGB threshold) | subscore=1 | 24,100 | 18.0% | 46.1% | 5.6 | 2.42 (2.37–2.48) | True |
| MIMIC-IV | Neurologic | comparator | SOFA>=2 | SOFA>=2 | 66,114 | 10.8% | 60.2% | 9.3 |  |  |
| MIMIC-IV | Neurologic | transported | PRISM (matched sensitivity) | SOFA>=2 | 46,490 | 15.5% | 60.8% | 6.4 | 1.44 (1.42–1.45) | True |
| MIMIC-IV | Neurologic | transported | PRISM (MGB threshold) | SOFA>=2 | 30,443 | 22.1% | 56.7% | 4.5 | 2.05 (2.02–2.08) | True |
| MIMIC-IV | Neurologic | comparator | qSOFA>=2 | qSOFA>=2 | 54,161 | 11.5% | 52.3% | 8.7 |  |  |
| MIMIC-IV | Neurologic | comparator | subscore=1 | subscore=1 | 35,464 | 14.0% | 41.9% | 7.1 |  |  |
| MIMIC-IV | Neurologic | transported | PRISM (matched sensitivity) | subscore=1 | 14,555 | 35.0% | 43.0% | 2.9 | 2.50 (2.44–2.55) | True |
| MIMIC-IV | Neurologic | transported | PRISM (MGB threshold) | subscore=1 | 1,088 | 77.7% | 7.1% | 1.3 | 5.54 (5.31–5.76) | True |
| MIMIC-IV | Renal | comparator | SOFA>=2 | SOFA>=2 | 75,890 | 3.7% | 45.6% | 27.0 |  |  |
| MIMIC-IV | Renal | transported | PRISM (matched sensitivity) | SOFA>=2 | 6,062 | 47.9% | 47.0% | 2.1 | 12.91 (12.42–13.41) | True |
| MIMIC-IV | Renal | transported | PRISM (MGB threshold) | SOFA>=2 | 3,601 | 58.7% | 34.2% | 1.7 | 15.81 (15.15–16.48) | True |
| MIMIC-IV | Renal | comparator | qSOFA>=2 | qSOFA>=2 | 66,182 | 3.7% | 39.8% | 26.9 |  |  |
| MIMIC-IV | Renal | comparator | subscore=1 | subscore=1 | 31,353 | 10.2% | 51.9% | 9.8 |  |  |
| MIMIC-IV | Renal | transported | PRISM (matched sensitivity) | subscore=1 | 8,383 | 38.3% | 52.0% | 2.6 | 3.74 (3.63–3.86) | True |
| MIMIC-IV | Renal | transported | PRISM (MGB threshold) | subscore=1 | 4,500 | 55.1% | 40.2% | 1.8 | 5.39 (5.20–5.59) | True |
| MIMIC-IV | Renal | comparator | KDIGO creatinine | KDIGO creatinine | 17,318 | 12.1% | 34.0% | 8.2 |  |  |
| MIMIC-IV | Renal | transported | PRISM (matched sensitivity) | KDIGO creatinine | 3,949 | 57.2% | 36.6% | 1.7 | 4.72 (4.51–4.91) | True |
| MIMIC-IV | Renal | transported | PRISM (MGB threshold) | KDIGO creatinine | 2,066 | 65.0% | 21.7% | 1.5 | 5.36 (5.10–5.61) | True |
| eICU-CRD | Respiratory | comparator | SOFA>=2 | SOFA>=2 | 95,357 | 44.3% | 65.3% | 2.3 |  |  |
| eICU-CRD | Respiratory | transported | PRISM (matched sensitivity) | SOFA>=2 | 79,092 | 53.9% | 65.9% | 1.9 | 1.22 (1.21–1.22) | True |
| eICU-CRD | Respiratory | transported | PRISM (MGB threshold) | SOFA>=2 | 81,703 | 53.2% | 67.2% | 1.9 | 1.20 (1.20–1.21) | True |
| eICU-CRD | Respiratory | comparator | qSOFA>=2 | qSOFA>=2 | 66,309 | 42.8% | 43.9% | 2.3 |  |  |
| eICU-CRD | Respiratory | comparator | subscore=1 | subscore=1 | 96,467 | 44.6% | 66.5% | 2.2 |  |  |
| eICU-CRD | Respiratory | transported | PRISM (matched sensitivity) | subscore=1 | 81,693 | 53.2% | 67.2% | 1.9 | 1.19 (1.19–1.20) | True |
| eICU-CRD | Respiratory | transported | PRISM (MGB threshold) | subscore=1 | 90,994 | 51.0% | 71.8% | 2.0 | 1.14 (1.14–1.15) | True |
| eICU-CRD | Coagulation | comparator | SOFA>=2 | SOFA>=2 | 143,423 | 4.4% | 49.0% | 22.7 |  |  |
| eICU-CRD | Coagulation | transported | PRISM (matched sensitivity) | SOFA>=2 | 21,937 | 29.3% | 49.8% | 3.4 | 6.64 (6.50–6.79) | True |
| eICU-CRD | Coagulation | transported | PRISM (MGB threshold) | SOFA>=2 | 14,384 | 37.6% | 41.9% | 2.7 | 8.53 (8.31–8.74) | True |
| eICU-CRD | Coagulation | comparator | qSOFA>=2 | qSOFA>=2 | 105,197 | 4.5% | 36.7% | 22.2 |  |  |
| eICU-CRD | Coagulation | comparator | subscore=1 | subscore=1 | 48,494 | 14.6% | 54.9% | 6.8 |  |  |
| eICU-CRD | Coagulation | transported | PRISM (matched sensitivity) | subscore=1 | 42,365 | 16.4% | 53.8% | 6.1 | 1.12 (1.11–1.14) | False |
| eICU-CRD | Coagulation | transported | PRISM (MGB threshold) | subscore=1 | 19,101 | 32.1% | 47.5% | 3.1 | 2.20 (2.16–2.24) | True |
| eICU-CRD | Hepatic | comparator | SOFA>=2 | SOFA>=2 | 95,379 | 1.7% | 51.5% | 60.0 |  |  |
| eICU-CRD | Hepatic | transported | PRISM (matched sensitivity) | SOFA>=2 | 19,586 | 8.1% | 51.5% | 12.3 | 4.87 (4.71–5.03) | True |
| eICU-CRD | Hepatic | transported | PRISM (MGB threshold) | SOFA>=2 | 13,019 | 11.1% | 46.8% | 9.0 | 6.66 (6.41–6.94) | True |
| eICU-CRD | Hepatic | comparator | qSOFA>=2 | qSOFA>=2 | 67,265 | 1.8% | 38.2% | 57.1 |  |  |
| eICU-CRD | Hepatic | comparator | subscore=1 | subscore=1 | 18,316 | 8.1% | 47.9% | 12.4 |  |  |
| eICU-CRD | Hepatic | transported | PRISM (matched sensitivity) | subscore=1 | 14,196 | 10.4% | 47.9% | 9.6 | 1.29 (1.25–1.33) | True |
| eICU-CRD | Hepatic | transported | PRISM (MGB threshold) | subscore=1 | 6,947 | 16.4% | 37.0% | 6.1 | 2.03 (1.94–2.13) | True |
| eICU-CRD | Cardiovascular | comparator | SOFA>=2 | SOFA>=2 | 153,207 | 5.4% | 68.0% | 18.6 |  |  |
| eICU-CRD | Cardiovascular | transported | PRISM (matched sensitivity) | SOFA>=2 | 89,048 | 9.3% | 68.2% | 10.8 | 1.73 (1.71–1.74) | True |
| eICU-CRD | Cardiovascular | transported | PRISM (MGB threshold) | SOFA>=2 | 151,768 | 5.9% | 73.4% | 17.1 | 1.09 (1.08–1.10) | True |
| eICU-CRD | Cardiovascular | comparator | qSOFA>=2 | qSOFA>=2 | 113,317 | 5.3% | 49.8% | 18.8 |  |  |
| eICU-CRD | Cardiovascular | comparator | subscore=1 | subscore=1 | 127,804 | 6.0% | 63.8% | 16.5 |  |  |
| eICU-CRD | Cardiovascular | transported | PRISM (matched sensitivity) | subscore=1 | 72,364 | 10.8% | 64.3% | 9.3 | 1.78 (1.76–1.80) | True |
| eICU-CRD | Cardiovascular | transported | PRISM (MGB threshold) | subscore=1 | 79,870 | 10.0% | 66.3% | 10.0 | 1.66 (1.64–1.68) | True |
| eICU-CRD | Neurologic | comparator | SOFA>=2 | SOFA>=2 | 101,569 | 8.5% | 57.4% | 11.8 |  |  |
| eICU-CRD | Neurologic | transported | PRISM (matched sensitivity) | SOFA>=2 | 41,533 | 20.8% | 57.8% | 4.8 | 2.46 (2.43–2.50) | True |
| eICU-CRD | Neurologic | transported | PRISM (MGB threshold) | SOFA>=2 | 79,321 | 12.2% | 64.6% | 8.2 | 1.44 (1.42–1.46) | True |
| eICU-CRD | Neurologic | comparator | qSOFA>=2 | qSOFA>=2 | 73,050 | 8.5% | 41.4% | 11.8 |  |  |
| eICU-CRD | Neurologic | comparator | subscore=1 | subscore=1 | 45,416 | 13.3% | 40.3% | 7.5 |  |  |
| eICU-CRD | Neurologic | transported | PRISM (matched sensitivity) | subscore=1 | 18,490 | 32.7% | 40.4% | 3.1 | 2.46 (2.41–2.52) | True |
| eICU-CRD | Neurologic | transported | PRISM (MGB threshold) | subscore=1 | 3,280 | 54.3% | 11.9% | 1.8 | 4.09 (3.95–4.25) | True |
| eICU-CRD | Renal | comparator | SOFA>=2 | SOFA>=2 | 134,679 | 2.9% | 48.9% | 34.9 |  |  |
| eICU-CRD | Renal | transported | PRISM (matched sensitivity) | SOFA>=2 | 17,533 | 22.2% | 49.2% | 4.5 | 7.74 (7.53–7.95) | True |
| eICU-CRD | Renal | transported | PRISM (MGB threshold) | SOFA>=2 | 7,490 | 35.7% | 33.9% | 2.8 | 12.45 (12.03–12.91) | True |
| eICU-CRD | Renal | comparator | qSOFA>=2 | qSOFA>=2 | 100,251 | 3.1% | 39.4% | 32.2 |  |  |
| eICU-CRD | Renal | comparator | subscore=1 | subscore=1 | 54,948 | 7.7% | 53.8% | 12.9 |  |  |
| eICU-CRD | Renal | transported | PRISM (matched sensitivity) | subscore=1 | 39,804 | 10.7% | 53.9% | 9.4 | 1.38 (1.36–1.40) | True |
| eICU-CRD | Renal | transported | PRISM (MGB threshold) | subscore=1 | 9,250 | 32.6% | 38.2% | 3.1 | 4.22 (4.09–4.36) | True |
| eICU-CRD | Renal | comparator | KDIGO creatinine | KDIGO creatinine | 18,990 | 11.6% | 28.0% | 8.6 |  |  |
| eICU-CRD | Renal | transported | PRISM (matched sensitivity) | KDIGO creatinine | 5,754 | 39.2% | 28.6% | 2.6 | 3.37 (3.24–3.52) | True |
| eICU-CRD | Renal | transported | PRISM (MGB threshold) | KDIGO creatinine | 4,369 | 42.2% | 23.3% | 2.4 | 3.62 (3.47–3.79) | True |
