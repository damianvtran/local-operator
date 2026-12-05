"""One shared prompt; only the trailing target changes between records."""

from pathlib import Path

from .corpus import FIELDS, Row, canonical

SCHEMA: Row = {k: {"type": ["string", "null"]} for k in FIELDS}
for key in ("project_name", "category"):
    SCHEMA[key] = {"type": "string"}
SCHEMA.update(
    initial_release_year={"type": ["integer", "null"]},
    is_actively_maintained={"type": ["boolean", "null"]},
    supported_platforms={
        "type": ["array", "null"],
        "uniqueItems": True,
        "items": {"enum": ["linux", "macos", "windows"]},
    },
    field_sources={
        "type": "object",
        "additionalProperties": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
)
for key, values in [
    ("governance_model", "foundation community corporate bdfl"),
    ("deprecation_status", "active maintenance-only deprecated archived"),
]:
    SCHEMA[key]["enum"] = [*values.split(), None]
SCHEMA["latest_release_date"]["pattern"] = r"^\d{4}-\d{2}(-\d{2})?$"
OUTPUT_SCHEMA = dict(
    type="object", properties=SCHEMA, required=list(SCHEMA), additionalProperties=False
)
DESCRIPTIONS = (
    "Human-readable upstream project name, not a related extension or distribution filename.",
    "Infrastructure category explicitly assigned to this project; use the catalog vocabulary.",
    "Declared SPDX identifier or explicit closed distribution designation, not a dependency "
    "license.",
    "Implementation language of the core project, not its build scripts, examples or client "
    "bindings.",
    "Latest published upstream release tag normalized as a version, retaining prerelease "
    "qualifiers.",
    "Publication date of that same release, retaining month-only precision where applicable.",
    "Calendar year of the first public upstream release, not the earliest visible mirror upload.",
    "Current upstream decision-making model, classified by final authority over technical changes.",
    "Whether upstream explicitly continues maintenance; false requires affirmative evidence.",
    "Current project lifecycle, not the status of one old release channel or a downstream fork.",
    "Published name of the organization currently charged with maintenance, distinct from "
    "sponsors.",
    "Mailbox explicitly designated to receive security reports; general support does not qualify.",
    "Sorted unique operating systems in the stated upstream support or test matrix.",
    "Officially named replacement project, not a list of unendorsed migration alternatives.",
    "For each non-null property, absolute URLs returned by successful fetches supporting "
    "that value.",
)
for key, description in zip((*FIELDS, "field_sources"), DESCRIPTIONS, strict=True):
    SCHEMA[key]["description"] = description


def example(slug: str, evidence: str, values: list[object], pages: list[str]) -> str:
    # Examples use different source documents from the measured corpus. Keep the
    # reference answers valid against the same schema as an actual record.
    answer = dict(zip(FIELDS, values, strict=True))
    base = "https://catalog.example.test/projects/example-" + slug
    sources = {
        field: [base + suffix]
        for field, value, suffix in zip(FIELDS, values, pages, strict=True)
        if value is not None
    }
    return f"### Worked example: example-{slug}\n{evidence}\n\n" + canonical(
        dict(**answer, field_sources=sources)
    )


PREFIX = (
    Path(__file__).with_name("extraction-guide.md").read_text(encoding="utf-8").rstrip()
    + "\n\n## Output schema\n"
    + canonical(OUTPUT_SCHEMA)
    + "\n\n"
    + "\n\n".join(
        [
            example(
                "alpha",
                "The overview identifies Example Alpha as a Rust storage engine under MIT, "
                "first released in 2018. Its ledger publishes 3.1.0 on 2025-02-11. "
                "Governance says the Alpha Foundation directs the project, actively "
                "maintains it, receives reports at security@example-alpha.example.test, and "
                "tests Linux and macOS.",
                [
                    "Example Alpha",
                    "storage",
                    "MIT",
                    "Rust",
                    "3.1.0",
                    "2025-02-11",
                    2018,
                    "foundation",
                    True,
                    "active",
                    "Alpha Foundation",
                    "security@example-alpha.example.test",
                    ["linux", "macos"],
                    None,
                ],
                [""] * 4 + ["/releases"] * 2 + [""] + ["/governance"] * 7,
            ),
            example(
                "beta",
                "Example Beta is a Go RPC toolkit under Apache-2.0. The README badge says "
                "active. The final ledger dates 1.9.2 to 2024-09 without a day. The official "
                "archive notice says maintenance ended and designates Example Delta as its "
                "replacement. It names no current owner or contact.",
                [
                    "Example Beta",
                    "rpc",
                    "Apache-2.0",
                    "Go",
                    "1.9.2",
                    "2024-09",
                    None,
                    None,
                    False,
                    "archived",
                    None,
                    None,
                    None,
                    "Example Delta",
                ],
                [""] * 4 + ["/releases"] * 2 + [""] + ["/governance"] * 7,
            ),
            example(
                "gamma",
                "Example Gamma's overview identifies a closed commercial database "
                "distributed under a proprietary license. The vendor controls changes. The "
                "download form asks for a platform but does not publish a support matrix; "
                "its sales address is not a security mailbox. No release ledger or "
                "maintenance commitment is available.",
                [
                    "Example Gamma",
                    "database",
                    "Proprietary",
                    None,
                    None,
                    None,
                    None,
                    "corporate",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                [""] * 14,
            ),
        ]
    )
    + "\n\nReturn only the complete JSON object for the target below. Omit the examples."
)


def prompt(record: Row) -> str:
    return (
        PREFIX
        + f"\n---\n\n## Target Record\nRecord ID: {record['id']}\nProject Name: {record['name']}"
        f"\nHint: {record['hint']}"
    )
