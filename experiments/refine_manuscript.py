
from src.config import ROOT_DIR


NEW_SECTION = """## 6.7 Qualitative Evidence Analysis

Six illustrative held-out claims were examined
after the primary evaluation to investigate potential
failure mechanisms. These examples were purposively
selected and are not statistically representative.

### Evidence Localization

For claim 50, concerning AIRE expression in skin
tumors, the annotated supporting document was
successfully retrieved. However, initial document-level
classification predicted REFUTES.

Additional sentence-level verification identified
the annotated supporting sentence with a support
score of 0.9490, producing the correct benchmark label.

This example illustrates how finer-grained evidence
processing may recover information missed during
document-level inference.

### Competing Evidence Signals

For claim 70, concerning PPM1D activation and
suppression of p53 function, additional verification
identified annotated supporting evidence.

However, the maximum support and refutation scores
were 0.9796 and 0.9675, respectively.

These competing scores illustrate a limitation of
maximum-score aggregation, which selects the strongest
score without explicitly representing ambiguity
between competing evidence signals.

### False Contradiction

For claim 132, concerning aspirin and PGE2 production,
additional verification incorrectly changed the
benchmark-consistent NO_INFORMATION prediction
to REFUTES.

The selected sentence discussed the role of PGE2
in tumor progression but did not establish a
contradictory relationship between aspirin and
PGE2 production.

Despite this, the model assigned a refutation
score of 0.9885.

This example illustrates how topically related
information may be incorrectly interpreted as
contradictory evidence.

### Scientific Scope and Context

For claim 597, concerning decreasing cervical
cancer incidence, additional verification changed
an initially correct SUPPORTS prediction to REFUTES.

The selected evidence discussed unchanged incidence
for a particular cancer subtype, whereas other
annotated evidence described declining incidence.

This example suggests that differences in scientific
scope and population context may contribute to
incorrect sentence-level inference.

### Complex Evidence Interpretation

For claim 3, concerning rare genetic variants,
the annotated document was successfully retrieved,
but both verification stages predicted NO_INFORMATION.

The relationship between the claim and its annotated
evidence involves indirect scientific reasoning.

This example demonstrates that retrieving an
annotated document does not necessarily ensure
successful claim classification.

### Potential Missed Verification Opportunities

For claim 49, concerning ADAR1 and Dicer interactions,
initial classification predicted NO_INFORMATION.

Additional verification identified an annotated
two-sentence evidence window and produced the
benchmark-consistent SUPPORTS label with a
support score of 0.8736.

This example illustrates the potential benefit
of additional verification for certain initially
incorrect predictions.

### Interpretation

The inspected examples suggest several potential
failure mechanisms:

- Failure to identify localized supporting evidence.
- Competing support and contradiction scores.
- Incorrect interpretation of related information.
- Loss of scientific scope and contextual information.
- Difficulty interpreting indirect scientific evidence.

These observations are exploratory and do not
establish the frequency or causal contribution of
individual failure mechanisms.

The examples are interpreted relative to SciFact
annotations rather than as independent assessments
of scientific truth.

"""


def main():

    path = (
        ROOT_DIR
        / "manuscript"
        / "06_discussion.md"
    )

    content = path.read_text(
        encoding="utf-8"
    )

    start_heading = "## 6.7 "
    end_heading = "## 6.8 "

    start = content.find(start_heading)

    if start == -1:
        raise ValueError(
            "Section 6.7 was not found."
        )

    end = content.find(
        end_heading,
        start
    )

    if end == -1:
        raise ValueError(
            "Section 6.8 was not found."
        )

    backup_dir = ROOT_DIR / "notes"

    backup_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    backup = (
        backup_dir
        / "discussion_before_refinement.md"
    )

    if not backup.exists():

        backup.write_text(
            content,
            encoding="utf-8"
        )

    updated = (
        content[:start]
        + NEW_SECTION
        + content[end:]
    )

    path.write_text(
        updated,
        encoding="utf-8"
    )

    print("Section 6.7 successfully updated.")
    print("Original discussion backed up.")
    print("Experimental results remain unchanged.")


if __name__ == "__main__":
    main()
