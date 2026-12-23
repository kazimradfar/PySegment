"""The Microsoft Store package: identity from Partner Center, version, manifest and layout."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import msix_package as msix  # noqa: E402

from rsw import APP_VERSION  # noqa: E402

NS = {"m": "http://schemas.microsoft.com/appx/manifest/foundation/windows10",
      "uap": "http://schemas.microsoft.com/appx/manifest/uap/windows10"}


def test_store_version_has_four_numbers():
    assert msix.store_version("0.2.0") == "0.2.0.0"
    with pytest.raises(ValueError):
        msix.store_version("1.2.3.4")


def test_identity_without_a_value_is_refused(tmp_path):
    bad = tmp_path / "identity.json"
    bad.write_text(json.dumps({"name": "X", "publisher": "", "publisher_display_name": "K", "display_name": "P"}))
    with pytest.raises(ValueError, match="publisher"):
        msix.load_identity(bad)


def test_manifest_has_the_partner_center_identity():
    root = ET.fromstring(msix.manifest(APP_VERSION, msix.load_identity()).encode())
    ident = root.find("m:Identity", NS)
    assert ident.get("Name") == "KabulUniversityofMedicals.PySegment"
    assert ident.get("Publisher") == "CN=C692B1E8-7B6A-4F84-9CC4-55B81EF5FE74"
    assert ident.get("Version") == msix.store_version(APP_VERSION)
    assert root.find("m:Properties/m:PublisherDisplayName", NS).text == "Kazim Radfar"
    assert {c.get("Name") for c in root.find("m:Capabilities", NS)} == {"runFullTrust"}
    app = root.find("m:Applications/m:Application", NS)
    assert app.get("Executable") == "PySegment.exe"
    assert app.find("uap:VisualElements", NS).get("DisplayName") == "PySegment"


def test_layout_has_program_manifest_and_pictures(tmp_path):
    from PIL import Image
    program = tmp_path / "dist"
    program.mkdir()
    with pytest.raises(FileNotFoundError):
        msix.make_layout(program, tmp_path / "layout", APP_VERSION)
    (program / "PySegment.exe").write_bytes(b"MZ")
    layout = msix.make_layout(program, tmp_path / "layout", APP_VERSION)
    assert (layout / "PySegment.exe").is_file() and (layout / "AppxManifest.xml").is_file()
    for name, size in msix.ASSETS.items():
        assert Image.open(layout / "Assets" / name).size == size


def test_privacy_policy_is_true_the_program_has_no_network_code():
    """docs/PRIVACY.md says that PySegment makes no internet connection."""
    import re
    bad = re.compile(r"^\s*(?:import|from)\s+(?:urllib|requests|socket|http|ftplib|smtplib|PySide6\.QtNetwork)\b", re.M)
    assert not [p.name for p in (ROOT / "rsw").rglob("*.py") if bad.search(p.read_text(encoding="utf-8"))]
