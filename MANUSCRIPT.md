# Manuscript correspondence

*CRISafe shows how pooling across guides can reverse rankings of CRISPR–Cas9 off-target predictors*

Li Zhen, Yongyin Liu, Yiyu Liu, Yufei Wang, Hongwei Shao, Wenfeng Zhang

The software reference in the manuscript is [3288ef8](https://github.com/SixEternals/CRiSafe/tree/3288ef80bd8415fad987524cdc90178b701474b2). The source for the summary below is the manuscript and its supplementary workbooks. The files distributed here do not reproduce every analysis.

## Reference comparison

Tables 2 and 3 cover 15 configurations on 954,326 held-out records, including 3,057 observed positives in 72 guide groups. The legacy comparison combined 12 CSV rows and two export summaries. Table 3 adds Plain-CNN to that set. Full CRISafe leads in reference AUROC and macro recall at 100, 200 and 500. Plain-CNN leads in pooled AP (0.5413 versus 0.5313) and micro recall at 500 (83.97% versus 81.49%). Table 5 compares these two implementations.

## Three-run comparison

Table 6 reports means over three runs per model. The reference run is one of those runs. The additional CRISafe repeat at seed 42 (AP 0.5161) is excluded from the means. The three-run results describe repeated training on one test set.

| Model | Pooled AP | Macro R@100 | Macro R@200 | Macro R@500 | Micro R@500 |
|---|---:|---:|---:|---:|---:|
| CRISafe | 0.5300 | 76.09% | 87.29% | 95.01% | 82.75% |
| Plain-CNN | 0.5069 | 73.70% | 83.99% | 92.87% | 83.22% |
| CRISPR-Net (v2) | 0.5075 | 73.11% | 82.06% | 90.84% | 80.24% |

## Ranking scope and supplementary evidence

Figure 3 describes the current 15-configuration evaluation. Figure 4 examines ranking scope. Figure 5 compares reference AP and macro recall at 500. Older script names have been retained for traceability. See the [panel and table locations](figures/README.md#checking-figures-4-and-5) for the exact S14 cells and Table 3 columns. These are checks of summary values in the author-held files. The software alone cannot reproduce either figure in full.

## Where the supplementary tables are held

The authors hold the following five Excel files in the manuscript submission package. They have not published the workbooks with this software. There is no public workbook link in this version. The upstream dataset DOI does not resolve to these files.

| Author-held file | Scope |
|---|---|
| `Supplementary_Table_S11.xlsx` | Twelve metrics for nine training runs and the exclusion of the separate repeat |
| `Supplementary_Table_S12.xlsx` | Five configurations. The two-branch NoPAM mean AP is 0.5074 and full CRISafe averages 0.5300 |
| `Supplementary_Table_S13.xlsx` | Paired comparisons, recall differences and guide omissions |
| `Supplementary_Table_S14.xlsx` | Ranking scopes for the two single branches and their joint configuration. RNA-FM minus pairing changes from +0.0558 pooled to −0.2195 within guides |
| `Supplementary_Table_S15.xlsx` | Nine reference configurations, including seven external comparators, full CRISafe and Plain-CNN |

The repository contains no training checkpoints. Its two per-record exports cover the CRISafe and Plain-CNN reference runs only. No per-record output is available here for the additional repeat at seed 42.
