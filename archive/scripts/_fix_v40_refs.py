"""One-shot v4.0 cross-reference + audit-terminology sweep (task 7).

Every (old, new) pair must match exactly once in docs/design/legacy_5g/paper_manuscript_draft.md.
Chinese NOTE comments, the header changelog, and file paths
(reproduction/assumptions.py, extensions/legacy_5g/tools/run_templateB_repro.py) are intentionally
left untouched.
"""
import io
import sys

MANU = "docs/design/legacy_5g/paper_manuscript_draft.md"

REPL = [
    # ---- I-D: audit wording ----
    ("We organise the related literature along the six lines that this audit\ntouches; the paper's increment over each line is stated at the end of the\nparagraph (full entries in References).",
     "We organise the related literature along six lines; the paper's increment\nover each line is stated at the end of the paragraph (full entries in\nReferences)."),
    ("the first conserved-load, phase-controlled audit showing that\nthe",
     "the first conserved-load, phase-controlled study showing that\nthe"),
    ("uRLLC/IIoT follow the reproduced CMA-PPO pattern.  *Increment:* rather than",
     "uRLLC/IIoT follow the CMA-PPO pattern of the platform class under study.\n*Increment:* rather than"),
    ("*Increment:* the audit protocol itself — generator conservation, phase",
     "*Increment:* the evaluation protocol itself — generator conservation, phase"),
    # ---- II: audit wording + stale section refs ----
    ("The audited system is the reproduction of a 5G-TSN uplink that couples (i) a",
     "The system under evaluation is a 5G-TSN uplink that couples (i) a"),
    ("reproduction's period mix.  Two device-population profiles (\"light\"/\"heavy\")",
     "platform's period mix.  Two device-population profiles (\"light\"/\"heavy\")"),
    ("are exercised; all physical-layer parameters and every registered reproduction\nassumption are tabulated",
     "are exercised; all physical-layer parameters and every registered assumption\nare tabulated"),
    ("The original reproduced claim — \"structure-blindness\" loses\n45--58% of successful flows when 75% of devices are periodic — was made on a\nmixed-traffic extension of this system and is the object of the audit.",
     "The motivating claim — \"structure-blindness\" loses\n45--58% of successful flows when 75% of devices are periodic — was made on a\nmixed-traffic extension of this platform; Section I-B shows it confounds load\nwith phase, and this paper re-establishes the phenomenon under conserved load\nand controlled phase."),
    ("per subframe for the reproduction mix), not `1/E[period]` = 0.5; the mismatch",
     "per subframe for the study mix), not `1/E[period]` = 0.5; the mismatch"),
    ("The audit therefore uses a conserved-load generator (`budget_constant`,",
     "We therefore use a conserved-load generator (`budget_constant`,"),
    ("enforced structurally (per-cell arrival audit; per-block `mean_per_sf` within",
     "enforced structurally (per-cell arrival checks; per-block `mean_per_sf` within"),
    ("single slot used by the original reproduction (worst-case alignment);",
     "single slot of the original claim's generator (worst-case alignment);"),
    ("the configuration in which the reproduced loss",
     "the configuration in which the reported loss"),
    ("- Agent track (Section IV): `ctrl` (production CMA-PPO trained on event",
     "- Agent track (Section VI-D): `ctrl` (production CMA-PPO trained on event"),
    ("  {R174/R175}.  In template B the learning layer is an ablative component.",
     "  {R174/R175}.  The learning layer is an ablative component (Section I-C,\n  contribution 4)."),
    ("where available; (ii) audit\narrival counts are equal",
     "where available; (ii)\narrival counts are equal"),
    ("the 5-seed mean audit\ndeviation stays within",
     "the 5-seed mean\ndeviation stays within"),
    # ---- III: audit wording + P2/C2' refs ----
    ("The two alternative access schemes of the reproduced literature — SCG-GF-NOMA",
     "The two alternative access schemes of the prior literature — SCG-GF-NOMA"),
    ("replay as the audit chain {R178}.",
     "replay as the evaluation chain {R178}."),
    ("seeds and e2e replay as the audit chain {R179}.  Three overlay modes bracket",
     "seeds and e2e replay as the evaluation chain {R179}.  Three overlay modes bracket"),
    ("the aligned domain (Section VI, P2 note)\nis the case where that freedom is unavailable",
     "the aligned domain (Section VII-B, P2 note)\nis the case where that freedom is unavailable"),
    ("SRp is the constrained-domain medicine — is the paper's positive mechanism\nclaim C2'.",
     "SRp is the constrained-domain medicine — is the paper's title-level mechanism\nclaim (Section I-C, contribution 2)."),
    # ---- IV: stale refs ----
    ("dedicated-grant profile at pure periodicity (Section III-E) point to the same",
     "dedicated-grant profile at pure periodicity (Section III-D) point to the same"),
    ("that an isochronous TSN control plane cannot\nexecute (Section VII-F).",
     "that an isochronous TSN control plane cannot\nexecute (Section VII-B)."),
    ("The C2' claim is therefore stated for the constructive class-balanced phase:",
     "The mechanism claim is therefore stated for the constructive class-balanced\nphase:"),
    ("(Section VII-D; R185).  R182e verifies the",
     "(Section VII-B; R185).  R182e verifies the"),
    ("  churn operation of the Section III-F streams (Section VII-D).",
     "  churn operation of the Section IV streams (Section VII-B)."),
    ("  O(N) phase-table rewrite (Section VII-D).",
     "  O(N) phase-table rewrite (Section VII-B)."),
    ("  TSN-side spread (Section VI-B); the balanced tables avoid the slot-0",
     "  TSN-side spread (Section VI-C); the balanced tables avoid the slot-0"),
    ("  (the reproduced stagger, {1,2,5} -> {0,1,2}).  The class-grouped slot",
     "  (the class stagger, {1,2,5} -> {0,1,2}).  The class-grouped slot"),
    ("  On the reproduced census the class-grouped peak is 1.94x the balanced",
     "  On the study census the class-grouped peak is 1.94x the balanced"),
    ("The mechanism claim of\nC2' is therefore stated for arbitrary slot counts, period censuses and\nnumberings, with the e2e dominance anchored at K = 4 (Tables III.4, V.3);",
     "The mechanism claim is\ntherefore stated for arbitrary slot counts, period censuses and\nnumberings, with the e2e dominance anchored at K = 4 (Tables IV.1, VI.3);"),
    # ---- V: stale refs + table renumber (III.5/III.6 -> V.1/V.2) ----
    ("level (6632 / 6787).  Section III-E showed that *more* decodes buy nothing;",
     "level (6632 / 6787).  Section III-D showed that *more* decodes buy nothing;"),
    ("a freshness-aware EDF injection (f-EDF), zero signalling, gateway-local\n(Section VII-D).",
     "a freshness-aware EDF injection (f-EDF), zero signalling, gateway-local\n(Section VII-B)."),
    ("Table III.5 -- f-EDF on the production heavy scenarios (agent track,",
     "Table V.1 -- f-EDF on the production heavy scenarios (agent track,"),
    ("(i) The ordering gains of Tables III.5 and\nIII.6 are the *entire* recoverable ordering loss",
     "(i) The ordering gains of Tables V.1 and\nV.2 are the *entire* recoverable ordering loss"),
    ("**Composition with ABP (two orthogonal layers).**  Table III.6 crosses the",
     "**Composition with ABP (two orthogonal layers).**  Table V.2 crosses the"),
    ("registered rows of Tables III.1/III.4; R189).",
     "registered rows of Tables III.1/IV.1; R189)."),
    ("Table III.6 -- phase x injection-order factorial at phi=0.75 (e2e,",
     "Table V.2 -- phase x injection-order factorial at phi=0.75 (e2e,"),
    # ---- VI: stale refs + audit wording ----
    ("R189; +702+-28 / +696+-39 on top of ABP, zero signalling (Sec. III-G) |",
     "R189; +702+-28 / +696+-39 on top of ABP, zero signalling (Sec. V) |"),
    ("  zero, R182; Section III-F).",
     "  zero, R182; Section IV)."),
    ("instance of that spreading (Section III-F): at phi=1.0 it reads 4523+-100 /",
     "instance of that spreading (Section IV): at phi=1.0 it reads 4523+-100 /"),
    ("{R149/R151\naudit-before}); the deployable lever",
     "{R149/R151,\nlegacy controls}); the deployable lever"),
    ("The reproduced production stack is a CMA-PPO scheduler trained on event traffic",
     "The production stack of the platform under study is a CMA-PPO scheduler\ntrained on event traffic"),
    ("reproduced study: `d7b`, a periodic-feature CMA-PPO (21-dim, the extra feature",
     "platform study: `d7b`, a periodic-feature CMA-PPO (21-dim, the extra feature"),
    ("  row (5-seed paired, Section V) beats the aligned production agent by",
     "  row (5-seed paired, Section VI-A) beats the aligned production agent by"),
    ("Reported honestly: under template B the learning layer is an ablative\ncomponent (contribution C3'), the SRp mechanism is the positive claim, and no",
     "Reported honestly: the learning layer is an ablative component (Section I-C,\ncontribution 4), the deterministic mechanism is the positive claim, and no"),
    ("The audit additionally stress-tests two repairs proposed for the reproduced\nlink under industrial blockage (audit-before controls, flagged as such; the",
     "We additionally stress-test two repairs proposed for the platform's\nlink under industrial blockage (legacy controls, flagged as such; the"),
    ("3GPP TR 38.901 O2I blockage modeling) — the audit value is that the two\nheadline failure modes of the reproduced system (mixed-traffic alignment and",
     "3GPP TR 38.901 O2I blockage modeling) — the value is that the two\nheadline failure modes of the platform (mixed-traffic alignment and"),
    # ---- VI-F / VII: stale refs ----
    ("not a learned policy (C5').  Outside the aligned domain\n(phase spreading available) the rule simply spreads (Section III-C and\nVII-F).",
     "not a learned policy (Section I-C, contribution 6).  Outside the aligned\ndomain (phase spreading available) the rule simply spreads (Sections III-B\nand VII-B)."),
    ("The total per-slot balance identity (P1, Section III-F) holds",
     "The total per-slot balance identity (P1, Section IV) holds"),
    ("adversarial numbering, Section III-F), not the deployment action.",
     "adversarial numbering, Section IV), not the deployment action."),
    ("- In the aligned domain (periodic bursts must stay aligned; Section VI, P2\n  note) the deployable mechanism is the arrival-balanced phase ABP:",
     "- In the aligned domain (periodic bursts must stay aligned; Section VII-B, P2\n  note) the deployable mechanism is the arrival-balanced phase ABP:"),
    ("  collapse, and the bridge-local f-EDF injection (Section III-G, zero",
     "  collapse, and the bridge-local f-EDF injection (Section V, zero"),
    ("- The learning layer adds <=+4.3% at this point (Section IV-A) and is",
     "- The learning layer adds <=+4.3% at this point (Section VI-D) and is"),
    ("The audited \"class stagger\" is a placement decision on *transmit timing* of",
     "The \"class stagger\" is a placement decision on *transmit timing* of"),
    ("and the P5 census re-index trigger (Section III-F).  The regime boundary\n(Section VI) remains a function of the configurable share.  This is the P2\nnote of Section III-C: the aligned domain is a deployment choice (e.g. all",
     "and the P5 census re-index trigger (Section IV).  The regime boundary\n(Section VI-C) remains a function of the configurable share.  This is the P2\nnote of Section III-B: the aligned domain is a deployment choice (e.g. all"),
    ("  operation of the Section III-F streams, with the per-op maintenance",
     "  operation of the Section IV streams, with the per-op maintenance"),
    ("- **f-EDF injection (C8, bridge-local):**",
     "- **f-EDF injection (bridge-local, Section V):**"),
    ("  baseline gains under it too, Section III-G).",
     "  baseline gains under it too, Section V)."),
    ("  dimension); training cost is the reproduced recipe (~1.2 h/model on the",
     "  dimension); training cost is the platform recipe (~1.2 h/model on the"),
    ("- **Audit probes:** every probe is a read-only replay overlay; the complete",
     "- **Probes:** every probe is a read-only replay overlay; the complete"),
    ("Section III-E gives the quantitative answer to this question.  Deterministic",
     "Section III-D gives the quantitative answer to this question.  Deterministic"),
    ("helps (events), with the boundary quantified in Sections V and VI.",
     "helps (events), with the boundary quantified in Section VI."),
    ("The random-offset rows in Sections III and V are an upper-bound probe, not a",
     "The random-offset rows in Sections III, IV and VI are an upper-bound probe, not a"),
    ("dominating the class-grouped SRp (+1121+-42 / +988+-36 at phi=0.75).  This\nis why C2' is claimed for the deterministic arrival-balanced phase:",
     "dominating the class-grouped SRp (+1121+-42 / +988+-36 at phi=0.75).  This\nis why the title-level claim is made for the deterministic arrival-balanced\nphase:"),
    # ---- VII-C / VIII: audit wording + stale refs ----
    ("2. **The SINR threshold abstraction.**  The physical layer is the reproduced",
     "2. **The SINR threshold abstraction.**  The physical layer is the platform's"),
    ("   robust to this abstraction only within the reproduced parameter set.",
     "   robust to this abstraction only within the studied parameter set."),
    ("   inside the no-cliff band (Section VI-B).",
     "   inside the no-cliff band (Section VI-C)."),
    ("   almost exclusively (stale-dominated evictions; audit-before {R149/R151});",
     "   almost exclusively (stale-dominated evictions; legacy {R149/R151});"),
    ("7. **Reproduction scope.**  The audit targets the reproduced platform and its\n   generator; the protocol (conservation, phase control, identity, paired\n   CI, e2e accounting) generalises, the quantitative regime boundary is\n   specific to this parameter set.",
     "7. **Scope.**  The study targets a specific 5G-TSN platform and its\n   generator; the protocol (conservation, phase control, identity, paired\n   CI, e2e accounting) generalises, the quantitative regime boundary is\n   specific to this parameter set."),
    ("reproduced \"periodicity blindness\" loss of the GB-enhanced MCG dissolves into\ntwo auditable effects: a +6.4~+25.0% load drift and a slot-0 phase-alignment",
     "reported \"periodicity blindness\" loss of the GB-enhanced MCG dissolves into\ntwo effects: a +6.4~+25.0% load drift and a slot-0 phase-alignment"),
    ("simultaneously, so the bridge no-loss condition of Section III-F holds",
     "simultaneously, so the bridge no-loss condition of Section IV holds"),
    ("and the dedicated-grant audit shows that knowing the periodic table is",
     "and the dedicated-grant analysis shows that knowing the periodic table is"),
    ("The contribution is an audited mechanism family with\na stated boundary, an honest bounded-learning result, and a reusable audit\nprotocol for mixed-traffic scheduling claims.",
     "The contribution is a mechanism family with\na stated boundary, an honest bounded-learning result, and a reusable\nevaluation protocol for mixed-traffic scheduling claims."),
]


def main() -> int:
    text = io.open(MANU, encoding="utf-8").read()
    fails = []
    for i, (old, new) in enumerate(REPL, 1):
        n = text.count(old)
        if n != 1:
            fails.append("R%d: expected 1 match, got %d for: %r" % (i, n, old[:70]))
            continue
        text = text.replace(old, new)
    if fails:
        for f in fails:
            print("FAIL " + f)
        return 1
    io.open(MANU, "w", encoding="utf-8", newline="").write(text)
    print("applied %d replacements, all unique" % len(REPL))
    return 0


if __name__ == "__main__":
    sys.exit(main())
