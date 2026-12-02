# GRACE: Supplementary Material

This directory contains the supplementary material for **“GRACE: Graph-based Relational Alignment of Claims and Evidence for Fact Verification”** by Tiago Rios da Rocha, João Cesar Netto, and Karin Becker.

[Read the supplementary material (PDF)](GRACE%20-%20Supplementary%20Material.pdf)

## Appendix A — Case studies of claim–evidence alignment

Three examples from the internal test partitions illustrate how relations in the evidence can jointly support a claim, leave a condition unresolved, or conflict with it.

| Case | Dataset | Evidence situation | GRACE prediction |
| --- | --- | --- | --- |
| (a) Joint support across two passages | HoVer | A shared entity connects the two relations needed to support the claim. | Supported |
| (b) Unresolved place of death | HoVer | The evidence contains related geographic information but leaves the claimed place of death unresolved. | Not supported |
| (c) Conflicting evidence about a founder | FactKG | The evidence conflicts with the claimed founder. A plausible match elsewhere in the graph concerns a different entity. | Not supported |

**Table 1** reports the reference label, GRACE prediction, and saved support scores for seeds 7, 21, and 42. All three runs produce the prediction shown for each case at a threshold of 0.5. The diagram annotations reflect the authors’ interpretation of the graphs. Attributing a prediction to a particular alignment or to the learned null alternative would require inspecting the corresponding intermediate model outputs.

## Appendix B — KGAT-style and GMN-style baselines

This appendix documents the two graph-based baselines evaluated on the same claim and evidence graph exports as GRACE. It describes their inputs, attention mechanisms, and classification layers, and explains how each implementation differs from its source architecture.

| Baseline | Mechanism evaluated | Main differences from the original |
| --- | --- | --- |
| **KGAT-style** | Evidence triples exchange information through attention. The claim then weights the updated triple representations for classification. | The implementation uses scaled dot-product attention over triple vectors in place of KGAT’s Gaussian kernels over tokens. It makes one prediction after pooling the vectors. Original KGAT combines label probabilities predicted at individual nodes. |
| **GMN-style** | Claim and evidence nodes attend to one another in both directions. The model pools the updated node representations to predict factual support. | Incident predicates contribute to the initial node representations. Subsequent layers exchange messages across the two graphs. The original GMN also propagates messages along edges within each graph at every update and uses the resulting graph representations to estimate similarity. |

The comparison examines three ways to use the graph pair for verification: aggregating evidence for the claim as a whole (KGAT-style), matching nodes across graphs (GMN-style), and aligning individual claim relations with candidate evidence relations (GRACE). The reported scores apply to the implementations evaluated under the GRACE protocol.

[View the baseline implementations](../experiments/comparison/literature_baselines.py)

## Citation

Please cite the main GRACE paper when referring to this supplementary material.
