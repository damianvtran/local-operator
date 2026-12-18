"""Match trusted, turn-local photo candidates to links in a settled answer."""

from __future__ import annotations

from markdown_it import MarkdownIt

from local_operator.ansi import sanitize_prompt_line
from local_operator.harness.types import AttachmentContent
from local_operator.team_bridge.link_preview import PER_MESSAGE_CAP


def cited_photos(text: str, candidates: dict[str, AttachmentContent]) -> list[AttachmentContent]:
    # Match the destination a Markdown reader sees, not a substring or host.
    # In particular, the query and fragment can both select an item variant.
    md = MarkdownIt("commonmark").enable("table")
    available = {md.normalizeLink(url): image for url, image in candidates.items()}
    seen: set[str] = set()
    photos: list[AttachmentContent] = []
    for block in md.parse(text):
        # Fenced / indented examples aren't inline; inline code and image alt
        # text aren't links. A naked autolink isn't an item label either.
        if block.type != "inline":
            continue
        image = None
        label: list[str] = []
        for token in block.children or ():
            if token.type == "link_open" and token.markup != "autolink":
                image = available.get(str(token.attrGet("href")))
                label = []
            elif image is not None and token.type in {"text", "code_inline"}:
                label.append(token.content)
            elif image is not None and token.type in {"softbreak", "hardbreak"}:
                label.append(" ")
            elif token.type == "link_close" and image is not None:
                name = sanitize_prompt_line("".join(label))
                if name and image.attachment and image.attachment not in seen:
                    seen.add(image.attachment)
                    photos.append(image.model_copy(update={"name": name}))
                    if len(photos) == PER_MESSAGE_CAP:
                        return photos
                image = None
    return photos
