"""Exercise the offline icon packing step without macOS or a notifier build."""

import struct
from io import BytesIO

from PIL import IcnsImagePlugin, Image

from scripts.build_notifier_icon import _compact_icns


def test_compact_icon_preserves_pixels_metadata_and_other_resources() -> None:
    # An uncompressed PNG spans multiple IDAT chunks, as iconutil's larger
    # representations do. Even the RGB under transparent pixels must survive.
    art = Image.new("RGBA", (256, 256), (10, 20, 30, 0))
    art.paste((28, 32, 44, 255), (16, 16, 240, 240))
    buf = BytesIO()
    art.save(buf, "PNG", compress_level=0, dpi=(144, 144))
    png = buf.getvalue()
    other = struct.pack(">4sI", b"info", 12) + b"data"
    body = struct.pack(">4sI", b"ic08", len(png) + 8) + png + other
    icon = struct.pack(">4sI", b"icns", len(body) + 8) + body

    compact = _compact_icns(icon)
    assert len(compact) < len(icon)
    assert compact.endswith(other)
    assert int.from_bytes(compact[4:8], "big") == len(compact)
    decoded = IcnsImagePlugin.IcnsFile(BytesIO(compact)).getimage()
    assert decoded.size == art.size
    assert decoded.tobytes() == art.tobytes()
    assert decoded.info == Image.open(BytesIO(png)).info
