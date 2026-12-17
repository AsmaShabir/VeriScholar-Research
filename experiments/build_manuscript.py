
import re

from src.config import ROOT_DIR


MANUSCRIPT_DIR = ROOT_DIR / "manuscript"


SECTIONS = [
    "00_abstract.md",
    "01_introduction.md",
    "02_related_work.md",
    "03_methodology.md",
    "04_experimental_setup.md",
    "05_results.md",
    "06_discussion.md",
    "07_limitations.md",
    "08_conclusion.md",
    "09_references.md",
]



def main():

    sections = []

    for filename in SECTIONS:

        path = MANUSCRIPT_DIR / filename

        if not path.exists():

            raise FileNotFoundError(path)

        content = path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:

            raise ValueError(
                f"Empty manuscript section: {filename}"
            )

        # Update figure paths because the combined
        # manuscript is saved in the project root.

        content = content.replace(
            "../figures/",
            "figures/"
        )

        sections.append(content)

        print(f"Added: {filename}")

    manuscript = "\n\n".join(sections) + "\n"

    output = ROOT_DIR / "research_paper.md"

    output.write_text(
        manuscript,
        encoding="utf-8"
    )

    words = len(
        re.findall(r"\b[\w-]+\b", manuscript)
    )

    print("\nMANUSCRIPT ASSEMBLED")

    print(f"File: {output}")

    print(f"Approximate word count: {words:,}")

    print(f"Sections: {len(SECTIONS)}")


if __name__ == "__main__":
    main()
