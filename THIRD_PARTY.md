# Third-party notices

The root [MIT licence](LICENSE) covers the authors' original code. The upstream notices below travel with the corresponding material. Source code, datasets and model weights have separate terms.

## Source files and adaptations

| Upstream source examined | Local files and relationship | Notice |
|---|---|---|
| [CCLMoff · 77d7acd8d1](https://github.com/duwa2/CCLMoff/tree/77d7acd8d19629fb22d2ed15ab83d947d81eac6a) | baselines/internal/cclmoff_reimpl/preprocess.py matches the upstream file after line-ending normalization. dataloader.py and my_model.py contain matching portions in locally modified files. The surrounding evaluation and export files are project-specific. | [MIT · original notice retained](LICENSES/CCLMoff.txt) |
| [CRISPR-Net · 0843c485b1](https://github.com/JasonLinjc/CRISPR-Net/tree/0843c485b1d476f899bedb93a7dd2df42547c1e1) | baselines/external/crispr_net/encoding.py shares an encoding table with code/Encoder_sgRNA_off.py. The table is credited here as adapted material. This finding does not extend to the entire model. | [MIT · Copyright (c) 2020 Jiecong Lin](LICENSES/CRISPR-Net.txt) |
| [AttnToCrispr · 937b397547](https://github.com/qiaoliuhub/AttnToCrispr/tree/937b397547a0bab9306893524134e1086e238dc0) | baselines/external/attentocrispr/ implements the upstream design locally, with attention_model.py identified as a reference. The upstream code informed this implementation. No entire upstream file or distinctive verbatim block was identified in the comparison. The notice is retained for attribution. | [MIT · Copyright (c) 2019 Qiao](LICENSES/AttnToCrispr.txt) |

## Other comparisons

These entries identify the sources examined. A local reimplementation can follow an upstream design without redistributing the upstream package. Absence of an exact match is limited evidence and cannot establish independent authorship.

| Reference | Relationship to this repository |
|---|---|
| [CRISPR-BERT · 5e1e2e21f5](https://github.com/BrokenStringx/CRISPR-BERT/tree/5e1e2e21f52dff0fa97d83c4b536ba42eec0e576) | Local implementation in baselines/external/crispr_bert. No distinctive copied block identified. |
| [CRISPR-DIPOFF · b2d0f0e672](https://github.com/tzpranto/CRISPR-DIPOFF/tree/b2d0f0e672ce3ac63d2932dad26e74c4a68d7634) | Local implementation in baselines/external/crispr_dipoff. Common framework setup statements elsewhere are insufficient to establish copying. |
| [CRISPR-IP · d2b91c8d3a](https://github.com/BioinfoVirgo/CRISPR-IP/tree/d2b91c8d3a757171311f5b2af4bb89b5f6c8e1df) | Local implementation in baselines/external/crispr_ip. The link identifies the source reviewed, not a version pinned by the local configuration. |
| [CRISPR-DNT · 7c8465c468](https://github.com/gzrgzx/CrisprDNT/tree/7c8465c468d935fd757bbd225c622a6f7d347852) | Design reference for the local Transformer comparison. No distinctive copied block identified. |
| [DeepCRISPR · ac94e010de](https://github.com/bm2-lab/DeepCRISPR/tree/ac94e010de0f411f3931ccbebf16013b44d00e70) | Local implementation in baselines/external/deepcrispr. The [source repository](https://github.com/bm2-lab/DeepCRISPR) uses Apache-2.0. The historical identifier differs from the inspected revision. See the provenance note below. |

No explicit distribution licence was identified in the inspected CRISPR-BERT, CRISPR-DIPOFF, CRISPR-IP or CrisprDNT trees. The project does not grant rights to their upstream source. These links attribute design references.

The LSTM comparison is a local baseline. Its provenance record identifies no corresponding official code distribution. The RNA-FM-only comparison uses an external encoder dependency.

### DeepCRISPR revision provenance

| Evidence | Full Git commit identifier | Interpretation |
|---|---|---|
| [Historical configuration](baselines/external/deepcrispr/config.yaml) | `ac94e012128e7a4a65b34b7da8b30e23e369cb08` | Preserved verbatim. This identifier did not resolve in the retained upstream clone or on GitHub at review. |
| [Upstream revision inspected](https://github.com/bm2-lab/DeepCRISPR/commit/ac94e010de0f411f3931ccbebf16013b44d00e70) | `ac94e010de0f411f3931ccbebf16013b44d00e70` | Matches the retained clone record and the upstream master branch at review. |

The two identifiers share only the seven-character prefix `ac94e01`. The second identifies the source inspected for attribution. The available evidence does not establish the exact revision consulted during the historical implementation. The benchmark used a local reimplementation.

## Dependencies and model resources

- [RNA-FM · 348951516e](https://github.com/ml4bio/RNA-FM/tree/348951516e0963d22bbb33b3c9fc18c89081d38e) is used as an external dependency. Its [software licence](https://github.com/ml4bio/RNA-FM/blob/348951516e0963d22bbb33b3c9fc18c89081d38e/LICENSE) covers upstream code. This release does not include its source distribution or weights.
- The frozen Nucleotide Transformer comparison uses an external model through Transformers. The [model card](https://huggingface.co/InstaDeepAI/nucleotide-transformer-500m-human-ref) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No model weights are bundled.

## Dataset attribution

weian Du (2024). *CCLMoff: A CRISPR/Cas9 System Off-target Prediction Tool Using Language Model*. Figshare. [Version 2](https://doi.org/10.6084/m9.figshare.27080566.v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The grouped split and the two reference exports retain identifiers and sequence information from the source. The project selected records, grouped and reformatted source fields, then added annotations and predictions. See [DATA.md](DATA.md) for the exact scope. The CCLMoff code notice above and the dataset licence are distinct.
