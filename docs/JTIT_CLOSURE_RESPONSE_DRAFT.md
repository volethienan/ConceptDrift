# Draft response updates for reviewer closure

Working draft based on the current implementation. This file has not been sent to anyone. It does not claim all scientific limitations are resolved.

## Reviewer 1

1. **Code access.** The accompanying anonymous artifact provides implementation, stream builders, per-run snapshots and the table regeneration scripts. Checksums and regeneration checks are included. Actual attachment/access in the journal system remains to be confirmed at submission.
2. **Stream versus time series.** Section 5.1 specifies sequential flow classification under partial delayed feedback, rather than forecasting a traffic value. Temporal dependence remains relevant and is respected in the evaluation and scope of inference.
3. **Evaluation protocol.** Section 5.4 specifies prediction before update, delayed label availability and common suffix scoring. The new fixed-acquisition timing pilot uses the same query IDs, noisy verdicts and delayed queries across availability arms. It is a mechanism experiment distinct from adaptive purity.
4. **Development and held-out.** Table 2 and the limitations distinguish configuration selection, later post-review sensitivity and genuinely new confirmation. The present local pilot uses development captures only.
5. **Related work.** Section 2 distinguishes delayed-label learning, active labelling and cluster triage. The accidental phrase “random percentage points” has been corrected. Native baseline fidelity remains bounded by documented adaptations.
6. **Reference methods and contribution.** Same-access comparisons isolate verification policies on the same ER backbone; E6 suffix reversal isolates added alerts without changing queries/updates. E7 is now explicitly described as an acquisition-plus-timing policy comparison. SOTA adapters provide context, not certified native reproductions.
7. **Repetition.** The abstract and conclusions summarize the question, principal trade-off and limits. Detailed sweeps remain in the supplement.
8. **Research questions and insight.** RQ1–RQ3 appear in the introduction. The scientific interpretation is a conditional FPR–recall trade-off under limited early verification, rather than universal superiority of a new autonomous NIDS.
9. **Technical-report presentation.** Results should be read in terms of early access, propagation and acceptance-rule effects. The closure revision adds descriptive source/stream sensitivity. Long historical numerical discussions remain candidates for further condensation.

**Statistical suggestion.** A new supplementary reanalysis reports source effects, stream-effect ranges and leave-one-source-out sensitivity for the principal E6/E7 contrasts. These are descriptive on the observed captures. The unexplained “posterior 1.0” equivalence claim has been removed. Seed replication is not represented as independent deployment replication. New independent captures and analyst observations are not supplied by the current pilot.

## Reviewer 2

1. **Window, budget, delay and fast availability.** The supplementary sweeps disclose the available conditions and missing cells. The local closure pilot does not relabel post-review sweeps as untouched confirmation.
2. **Fast-label feasibility.** E6 includes nonzero prefix-to-suffix availability. The revision expressly states that this is simulated by flow position. Real analyst turnaround, queueing and flow-completion availability remain unmeasured; a real operational claim is not made.
3. **Heterogeneous cost.** The cost cap and actual verdict counts are reported. The closure pilot includes a conservative cost-aware adaptive-K variant. Simulated boundary cost is not represented as measured human effort.
4. **Unreported sweeps and AI-assisted numbers.** Nine E6/E7 and sweep/family tables have been regenerated from bundled snapshots. A numerical-prose inventory and snapshot receipts identify claims that still require separate semantic checking; inventory membership does not certify a claim.
5. **Fixed K.** Existing K sensitivity and the adaptive feature-only rule are retained. The pilot compares the previous adaptive rule, conservative cost-aware K and fixed K=8 under a common protocol. The result will be reported even if adaptive K is worse.
6. **Rare attacks.** The reported failures are retained. A development-only 2×2 pilot tests size-stratified scheduling and a four-cost-unit discovery reserve without lowering r=4. Analyst discovery is separated from unqueried predictive recall. No rare-attack improvement is claimed before independent evaluation.
7. **Runtime and hardware.** E6 hardware/timing and local-pilot environment are recorded separately. Computer runtime excludes analyst work and cannot establish the latter's feasibility.

**Presentation suggestions 1–10.** The revised abstract uses supervised detection and fewer principal results; same-window and certification are defined; the introduction focuses on motivation and RQs; all 71 available main-table half-ranges are reconstructed from the archived summary, with unchanged F1/FPR means and aligned decimal positions. A canonical source produces the updated anonymous manuscript and supplement. Full-page visual verification, decimal alignment and the remaining prose/figure checks must be recorded from the final build; generating a PDF alone is not that verification.

## Finalization boundary

The 44-run pilot completed; its snapshot validates eight matched acquisition pairs. Uniform fixed-query timing differences were +18.13/+5.44 Macro-F1 points on NF-CSE/NF-ToN; feature-stratified timing differences were +6.41/+1.88. Combined coverage changes gave +0.70/-2.21, so no stable rare-attack improvement is claimed. The supplement reports these development-only findings. Verify final section/page pointers before submission. Before submission, confirm the journal received the matching PDFs, response and anonymous archive. Human-analyst evidence, new capture confirmation and native adapter reproduction remain separate obligations; this response must not state those were performed.
