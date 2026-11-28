# GRACE: Supplementary Material

This repository contains the supplementary material for **“GRACE: Graph-based Relational Alignment of Claims and Evidence for Fact Verification.”** It complements the main paper with case studies illustrating how claims and evidence can be represented as graphs for fact verification.

**Authors:** Tiago Rios da Rocha, João Cesar Netto, and Karin Becker.

## Read the supplementary material

Open [GRACE - Supplementar Material.pdf](GRACE%20-%20Supplementar%20Material.pdf) to read the complete document.

The PDF examines three records from internal test partitions. For each case, it presents the claim and evidence graphs, discusses the relevant relations, and reports GRACE's predicted label and saved support scores for seeds 7, 21, and 42. The prediction threshold is 0.5.

| Case | Dataset | Evidence situation |
| --- | --- | --- |
| (a) Joint support across two passages | HoVer | Two relations in separate passages connect through a shared entity. |
| (b) Related evidence leaves a condition unresolved | HoVer | Related geographic evidence does not establish the claimed place of death. |
| (c) Contradictory evidence and a plausible match for another entity | FactKG | Evidence conflicts with the claimed founder, while a plausible local match appears in a different component. |

The document also discusses what these examples can and cannot establish about the model's behavior. The saved claim-level scores establish the reported predictions; attributing a prediction to particular alignments or to the null alternative would require inspecting the relevant intermediate computations.

## Relationship to the main paper

The case studies complement the main paper's description and evaluation of GRACE. The diagrams depict the authors' interpretation of the claim and evidence graphs; their markings should not be interpreted as causal explanations of the model's predictions.

## Citation

The supplementary material accompanies the main GRACE paper. Please cite the main paper when referring to this work.
