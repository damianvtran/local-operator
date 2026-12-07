"""Frozen fictional software directory. No network or random generator is involved."""

import hashlib
import json
from typing import Any

BASE = "https://catalog.example.test"
NAMES = """Ternweld Alderquill Basaltreed Cinderloom Driftbract Emberthimble Fjordstitch
Garnetwake Hazelwisp Ironskein Junipernib Kestrelweft Larchweir Mallowspur Nacrelatch
Ochrebraid Pumicetrellis Quartzbud Rookspindle Slatefrond Tallowcrest Umberflume
Violetshard Willowcrimp Xylorill Yarrowbolt Zincplait Amberthatch Birchgreave Coralshuttle
Dunemarrow Elmspoke Flintwhorl Glazeknot Heathprism Ivyclamp Jasperthrum""".split()
CATEGORIES = ("database", "messaging", "storage", "rpc", "observability", "build-tool")
DESIGNS = (
    "Partitions the journal by key range. Readers pin a snapshot while writers append row batches.",
    "Routes envelopes into partition queues. Consumers acknowledge a contiguous offset per shard.",
    "Stores immutable segments by digest. A compact manifest maps logical names to sealed blocks.",
    "Compiles service descriptors into dispatch tables. Transports negotiate framing on connect.",
    "Coalesces incoming samples into time buckets. Query nodes read sealed windows asynchronously.",
    "Builds a task graph from input digests. Workers publish reusable outputs after validation.",
)
FIELDS: tuple[str, ...] = tuple(
    """project_name category license_spdx primary_language latest_release_version
latest_release_date initial_release_year governance_model is_actively_maintained deprecation_status
primary_maintainer_org security_contact supported_platforms successor_project""".split()
)
Row = dict[str, Any]
PageMap = dict[str, dict[str, str]]


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def portal(
    title: str, body: str, category: str, *, policy: bool = False, concise: bool = False
) -> str:
    project = title.split(" — ")[0]
    if "Release ledger" in title:
        guide = f"""### Upgrading a pinned installation

The first row is the current edition of {project}. Read down to the tag in the deployment
manifest; the rows between the two describe the changes that need testing. Patch archives are
complete distributions rather than deltas. Unpack the new archive alongside the running copy,
not on top of it: stale extensions can otherwise survive an upgrade and mask a missing module.

Before changing the active link, point the candidate at a copy of the existing configuration
and record its inspection output. Compare the reported input format with the previous reader.
Where an upgrade rebuilds an index, reserve space for both generations until the old readers
have drained. A successful cold start is not a substitute for opening an existing snapshot.

### Archive mirrors

Mirror dates describe replication, not publication. A file can move to a new mirror years
after its release. The release table retains the precision of the original announcement; the
package service lists artifact digests so sites can verify a transfer without inventing a date.
Keep the old executable and its manifest together until a rollback test has passed."""
    elif "Governance" in title:
        guide = f"""### How changes reach the tree

For {project}, start a proposal by describing a downstream use case, the existing behavior,
and the smallest interface that would support the change. Format changes need examples that
an older reader can open as well as examples it must reject. A patch that changes only a
fixture should say which format or release first introduced that fixture.

Review decisions attach to the proposed behavior rather than the directory where a patch first
landed. When a change crosses a package boundary, include the affected package's test command
and a description of the rollback. Keep feature discussion separate from the release checklist:
a merged patch is not a promise that a new distribution will be cut.

### Reporting defects

Use a minimal input and the full tag from the release ledger. For sensitive defects use the
private channel if one is published above; do not attach keys or a production state directory
to an issue. An archive notice takes precedence over historical contribution instructions.
The availability of old packages is not a commitment to accept patches for them."""
    elif "Overview" in title:
        guide = f"""### First run: inspect before starting a writer

In an empty directory, unpack {project} and run the inspection command above. Inspect prints
the resolved configuration without starting background workers. Relative paths in an imported
manifest resolve from the manifest directory, not from the shell that launched the command.
Record the effective working directory before comparing results between a service and a shell.

### Data path and recovery

{DESIGNS[CATEGORIES.index(category)]} An operation is not published until its descriptor has
been recorded. If a process exits between staging and publication, an incomplete object may
remain on disk; it must not appear in a subsequent reader's view. Preserve the staging tree
when reporting such a failure so it is possible to distinguish an interrupted write from a
reader opening the wrong generation.

### What to keep in a deployment bundle

Keep the unpacked executable separate from writable state. Pin the package digest in the
bundle alongside the configuration used by the inspection command. Two environments with the
same release tag can still read different manifests, so compare the resolved inputs before
investigating a difference in behavior as a scheduling problem."""
    else:
        guide = f"""### Finding the right {category} package

Each row links to a canonical project page rather than a download redirect. Follow the release
link when looking for a particular artifact; a project's documentation can change after a tag
has been published. In a deployment manifest, keep the upstream project identifier separate
from a mirror or extension name. Forks may begin with the same sources but take independent
patches, and similarly named generators may not understand the same input format.

### Comparing entries

Read the upstream overview for the interface boundary, then check the release ledger for the
format revision deployed downstream. Directory placement describes what an installation does,
not which package manager supplies it. A compatibility extension appears in search alongside
the upstream project so that an exact name is not enough on its own to identify an artifact.

### Submitting a directory correction

Include the canonical project path and the upstream bulletin that supports the correction.
Moving an entry between categories does not rename old releases. A replacement project gets
its own entry, and the old entry keeps linking to its original tags for reproducible builds."""
    slug = project.lower().split()[0]
    path = "/projects/" + slug
    links = [
        ("Home", "/"),
        ("Catalog", "/catalog"),
        ("Categories", "/categories"),
        ("Security Advisories", "/security"),
        ("Licenses", "/licenses"),
        ("Maintainers", "/maintainers"),
        ("Submit Project", "/submit"),
        ("API Docs", "/docs/api"),
        ("Status", "/status"),
        ("Sign in", "/login"),
    ]
    if policy and "Governance" in title:
        links += [("Project overview", path), ("Release history", path + "#releases")]
    elif policy:
        links.append(("Governance & security", path + "/governance"))
    if concise:
        guide = ""
    else:
        guide = guide.split("\n\n### ", 1)[0]
    nav = "\n".join(f"* [{label}]({url})" for label, url in links)
    docs = "https://docs.catalog.example.test/handbook"
    badges = "\n".join(
        f"![{label}](https://badges.catalog.example.test/{key}/{slug}.svg)"
        for key, label in (
            ("ci", "Build Status"),
            ("coverage", "Coverage"),
            ("downloads", "Downloads"),
            ("docs", "Docs"),
        )
    )
    return f"""# Package Atlas | {title}
{nav}

**Browse** › [Infrastructure](/categories) › [{category}](/directory/{category}) › {title}

{badges}

{body}

{guide}

### Reader notes

Tag ordering follows [SemVer](/standards/semver). Artifact times belong to the mirror,
not the release announcement [[1]](#ref-1). Consult [Docs]({docs}/archives "Documentation")
for unpacking a signed archive. The [license index](/licenses) explains common expressions,
but only an upstream distribution notice or package manifest establishes a project license.

### References

1. [Catalog publication manual]({docs}/publications "Interpreting release metadata")
2. [Snapshot formats]({docs}/formats "Registry and directory exports")

Package Atlas Documentation · Offline edition
* [Terms of use](/about/terms)
* [Accessibility](/about/accessibility)
* [Report a correction](/handbook/corrections)
* [Download catalog snapshot](/downloads/catalog)
"""


def build_corpus() -> tuple[list[Row], PageMap, dict[str, Row]]:
    records: list[Row] = []
    pages: PageMap = {}
    truth: dict[str, Row] = {}
    for i, name in enumerate(NAMES):
        slug, rid = name.lower(), f"proj-{i:03}"
        category = CATEGORIES[i % len(CATEGORIES)]
        archived, commercial, sparse = 13 <= i <= 24, 25 <= i <= 30, i >= 31
        stratum = (
            "warmup"
            if not i
            else (
                "active-oss"
                if i <= 12
                else "legacy-archived" if archived else "commercial-or-sparse"
            )
        )
        records.append(dict(id=rid, name=name, slug=slug, hint=category, stratum=stratum))
        path = f"/projects/{slug}"
        root = BASE + path
        policy = root + "/governance"
        has_policy = not (commercial or sparse)
        has_registry = i <= 12 or commercial
        registry = f"https://registry.example.test/api/v1/packages/{slug}.json"
        version, date = f"{2 + i % 4}.{i % 9}.1", f"2025-{1 + i % 12:02}" + ("-17" if i % 2 else "")
        status = ("archived" if i % 2 else "deprecated") if archived else "active"
        vals: list[Any] = [
            name,
            category,
            (
                ("BSL-1.1" if i % 2 else "Proprietary")
                if commercial
                else ("MIT", "Apache-2.0", "MPL-2.0")[i % 3]
            ),
            ("Rust", "Go", "C++", "Python", "Zig")[i % 5],
            version,
            date,
            None if sparse or commercial else 2010 + i % 10,
            (
                None
                if sparse
                else (
                    "corporate"
                    if commercial
                    else ("community", "foundation", "bdfl", "corporate")[i % 4]
                )
            ),
            not archived,
            status,
            None if sparse else f"{name} Systems Guild",
            None if sparse or commercial else f"security@{slug}.example.test",
            None if sparse else ["linux", ("macos" if i % 2 else "windows")],
            NAMES[i - 12] if archived and i % 3 else None,
        ]
        obj: Row = dict(zip(FIELDS, vals, strict=True))
        sources = [root] * 7 + [policy if has_policy else root] * 7
        labels = (
            "Project",
            "Directory category",
            "Distribution license",
            "Implementation",
            "Current tag",
            "Publication date",
            "First published",
            "Stewardship model",
            "Accepting active development",
            "Lifecycle",
            "Maintained by",
            "Security mailbox",
            "Tested platforms",
            "Recommended replacement",
        )
        facts: dict[str, str] = dict.fromkeys(sources, "")
        refs: dict[str, list[str]] = {}
        for key, label, value, url in zip(FIELDS, labels, vals, sources, strict=True):
            if value is None:
                continue
            if i <= 12 and key in ("license_spdx", "supported_platforms"):
                # Distribution facts are published by the registry, not the editorial portal.
                continue
            text = fact_text(value)
            facts[url] += f"- {label}: {text}\n"
            refs[key] = [url]
        nav = "| Documentation | Stewardship |\n|---|---|\n"
        nav += "| Project overview | " + (
            f"[Governance & Security]({path}/governance) |" if has_policy else "Product summary |"
        )
        if has_registry:
            nav += f"\n\n[Registry manifest]({registry})"
            if i <= 12:
                nav += " lists the distribution license and supported platform targets."
        ledger = "| Tag | Published | Release note |\n|---|---|---|\n"
        for k, note in enumerate(
            (
                "Directory snapshot",
                "Reader compatibility",
                "Short write fix",
                "Index validation",
                "Archive layout",
                "Initial stable channel",
            )
        ):
            tag = version if not k else f"1.{7-k}.0"
            stamp = date if not k else f"{2025-k}-06" + ("-02" if k % 2 else "")
            ledger += f"| {tag} | {stamp} | {note} |\n"
        overview = (
            "## Architecture\n"
            f"{name} is a {category} toolkit. {DESIGNS[i % 6]}\n\n{facts[root]}\n"
            f"## Install from the package mirror\n```sh\natlas unpack {slug} --verify\n"
            f"./bin/{slug} inspect --format table\n```\n"
        )
        sections = [(root, "Overview", overview)]
        if has_policy:
            banner = f"> Official archive notice: this project is {status}.\n" if archived else ""
            if archived:
                overview += "Imported README at the previous tag: this project is active.\n"
                for key in ("deprecation_status", "is_actively_maintained", "supported_platforms"):
                    overview += f"- {labels[FIELDS.index(key)]}: {fact_text(obj[key])}\n"
                    refs[key].append(root)
            sections = [
                (root, "Overview", banner + overview + "\n## Releases\n" + ledger),
                (policy, "Governance and security", banner + facts[policy]),
            ]
        else:
            sections = [(root, "Product summary", f"{name}: {DESIGNS[i % 6]}\n\n" + facts[root])]
        for url, heading, section in sections:
            title = f"{name} — {heading}"
            pages[url] = dict(
                title=title,
                content_type="text/markdown",
                content=portal(
                    title,
                    nav + "\n\n" + section,
                    category,
                    policy=has_policy,
                    concise=not has_policy,
                ),
            )
        metadata = dict(
            package=slug,
            edition=version,
            license=obj["license_spdx"],
            initial_year=obj["initial_release_year"],
            targets=obj["supported_platforms"],
            maintainers=(
                [{"organization": obj["primary_maintainer_org"], "role": "package publisher"}]
                if obj["primary_maintainer_org"]
                else []
            ),
            description_markdown=(
                f'Install [{name}]({root} "Project overview") from the upstream archive. '
                f'See the [release ledger]({root}#releases "Changelog") for format revisions.'
            ),
            download_summary={
                "period": "last 14 days",
                "mirrors": 7,
                "days": [
                    {"day": day, "archives": (day + i) * 3, "manifests": 20 + day}
                    for day in range(1, 15)
                ],
            },
            artifacts=[
                dict(
                    mirror=f"https://mirror-{n}.example.test/dist/{slug}/{version}/archive.tgz",
                    sha256=hashlib.sha256(f"{slug}/{version}".encode()).hexdigest(),
                    downloads=42 + i * n,
                    format="tar+gzip",
                    channel="snapshot",
                )
                for n in range(7)
            ],
        )
        if has_registry:
            if commercial:
                metadata = {k: metadata[k] for k in ("package", "edition", "license", "targets")}
            pages[registry] = dict(
                title=f"{name} — Package registry",
                content_type="application/json",
                content=json.dumps(metadata, indent=2),
            )
            for key in (
                "license_spdx",
                "latest_release_version",
                "initial_release_year",
                "supported_platforms",
            ):
                if obj[key] is not None and (key != "initial_release_year" or not commercial):
                    refs.setdefault(key, []).append(registry)
        if i and i <= 12:
            title = f"{name} Extras — independent extension"
            # Extension compatibility matrices overlap: an upstream query can match
            # several downstream projects even though their maintainers differ.
            related = [j for j in range(37) if (j - i) % 12 in (0, 1, 2)]
            co = " / ".join(NAMES[j] for j in related)
            pages[BASE + f"/extensions/{slug}"] = dict(
                title=title,
                content_type="text/markdown",
                content=portal(
                    title,
                    f"Compatibility matrix: {co}. This is a downstream fork, "
                    "not the upstream release channel. Install it alongside the matching reader. "
                    "The extension's own version 8.3.0 describes the adapter protocol only.",
                    category,
                ),
            )
        refs["project_name"].extend(
            ([policy] if has_policy else []) + [BASE + "/directory/" + category]
        )
        refs["category"].extend(
            ([policy] if has_policy else []) + [BASE + "/directory/" + category]
        )
        truth[rid] = dict(**obj, field_sources=refs)
    for cat in CATEGORIES:
        table = "| Project | Documentation | History | Stewardship |\n|---|---|---|---|\n"
        for rec in records:
            if rec["hint"] == cat:
                p = "/projects/" + rec["slug"]
                governance = (
                    f"[Governance & Security]({p}/governance)"
                    if BASE + p + "/governance" in pages
                    else "—"
                )
                history = (
                    f"[Release history]({p}#releases)" if BASE + p + "/governance" in pages else "—"
                )
                table += f"| {rec['name']} | [Project Overview]({p}) | {history} | {governance} |\n"
        pages[BASE + "/directory/" + cat] = dict(
            title=f"{cat} directory", content_type="text/markdown", content=portal(cat, table, cat)
        )
    for answer in truth.values():
        for key, urls in answer["field_sources"].items():
            assert all(supports_fact(answer[key], pages[u]["content"]) for u in urls)
    return records, pages, truth


def supports_fact(value: Any, content: str) -> bool:
    if isinstance(value, list) and content.startswith("{"):
        return json.loads(content).get("targets") == value
    return fact_text(value) in content


def fact_text(value: Any) -> str:
    return (
        ", ".join(value)
        if isinstance(value, list)
        else str(value).lower() if isinstance(value, bool) else str(value)
    )


def corpus_sha256() -> str:
    return hashlib.sha256(canonical(build_corpus()).encode()).hexdigest()
