"""The Microsoft Store package of PySegment: an MSIX made from the PyInstaller folder build.

    python tools/msix_package.py layout dist/PySegment build/msix_layout   # manifest + pictures + the program
    (then, on Windows: makeappx pack /d build/msix_layout /p PySegment_v<version>_Store.msix)

The Store signs the package itself. The identity comes from installer/msix/identity.json (copied from Partner Center).
The only capability is full trust (`runFullTrust`), which every packaged desktop program needs. Images, masks and
results are saved in the folders the user chooses, and calibration profiles in %USERPROFILE%\\.pysegment; none of them
is removed with the app.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
IDENTITY_FILE = ROOT / "installer" / "msix" / "identity.json"
ICON = ROOT / "rsw" / "resources" / "rsw.ico"
EXECUTABLE = "PySegment.exe"
ALIAS = "pysegment.exe"  # runs the packaged program from a command line (the build's self-test uses it)
MIN_WINDOWS = "10.0.19041.0"  # Windows 10 version 2004
TESTED_WINDOWS = "10.0.26100.0"
DESCRIPTION = "PET/CT and SPECT/CT segmentation, radiomics, registration and radionuclide dosimetry. For research use only."
# Store pictures: file name -> (width, height). Square44x44 is the taskbar / Start icon, Square150x150 the tile.
ASSETS = {"StoreLogo.png": (50, 50), "Square44x44Logo.png": (44, 44), "Square150x150Logo.png": (150, 150),
          "Wide310x150Logo.png": (310, 150)}


def store_version(version: str) -> str:
    """The Store wants four numbers, the last one 0: 0.2.0 -> 0.2.0.0."""
    parts = [int(p) for p in version.split(".")]
    if len(parts) > 3 or not parts:
        raise ValueError(f"version {version!r}: expected up to three numbers")
    return ".".join(map(str, (parts + [0, 0, 0])[:3] + [0]))


def load_identity(path: Path = IDENTITY_FILE) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "publisher", "publisher_display_name", "display_name"):
        if not str(data.get(key, "")).strip():
            raise ValueError(f"{path.name}: '{key}' is empty (copy it from Partner Center > Product identity)")
    if not data["publisher"].startswith("CN="):
        raise ValueError(f"{path.name}: 'publisher' must start with CN= (as Partner Center shows it)")
    return data


def manifest(version: str, identity: dict) -> str:
    e = lambda text: escape(str(text), {'"': "&quot;"})  # noqa: E731
    return f"""<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
         xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"
         xmlns:uap3="http://schemas.microsoft.com/appx/manifest/uap/windows10/3"
         xmlns:desktop="http://schemas.microsoft.com/appx/manifest/desktop/windows10"
         xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"
         IgnorableNamespaces="uap uap3 desktop rescap">
  <Identity Name="{e(identity['name'])}" Publisher="{e(identity['publisher'])}" Version="{store_version(version)}"
            ProcessorArchitecture="x64"/>
  <Properties>
    <DisplayName>{e(identity['display_name'])}</DisplayName>
    <PublisherDisplayName>{e(identity['publisher_display_name'])}</PublisherDisplayName>
    <Logo>Assets\\StoreLogo.png</Logo>
  </Properties>
  <Dependencies>
    <TargetDeviceFamily Name="Windows.Desktop" MinVersion="{MIN_WINDOWS}" MaxVersionTested="{TESTED_WINDOWS}"/>
  </Dependencies>
  <Resources>
    <Resource Language="en-us"/>
  </Resources>
  <Applications>
    <Application Id="PySegment" Executable="{EXECUTABLE}" EntryPoint="Windows.FullTrustApplication">
      <uap:VisualElements DisplayName="{e(identity['display_name'])}" Description="{e(DESCRIPTION)}"
                          BackgroundColor="transparent" Square150x150Logo="Assets\\Square150x150Logo.png"
                          Square44x44Logo="Assets\\Square44x44Logo.png">
        <uap:DefaultTile Wide310x150Logo="Assets\\Wide310x150Logo.png"/>
      </uap:VisualElements>
      <Extensions>
        <uap3:Extension Category="windows.appExecutionAlias" Executable="{EXECUTABLE}"
                        EntryPoint="Windows.FullTrustApplication">
          <uap3:AppExecutionAlias>
            <desktop:ExecutionAlias Alias="{ALIAS}"/>
          </uap3:AppExecutionAlias>
        </uap3:Extension>
      </Extensions>
    </Application>
  </Applications>
  <Capabilities>
    <rescap:Capability Name="runFullTrust"/>
  </Capabilities>
</Package>
"""


def make_assets(folder: Path, icon: Path = ICON) -> list[Path]:
    """The Store pictures from the program icon (largest size, centred on a transparent background)."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    source = Image.open(icon)
    source.size = max(source.info.get("sizes") or {source.size})
    source = source.convert("RGBA")
    written = []
    for name, (width, height) in ASSETS.items():
        side = min(width, height)
        picture = source.resize((side, side), Image.LANCZOS)
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        canvas.paste(picture, ((width - side) // 2, (height - side) // 2))
        canvas.save(folder / name)
        written.append(folder / name)
    return written


def make_layout(program: Path, layout: Path, version: str, identity: dict | None = None) -> Path:
    """The folder makeappx packs: the program, AppxManifest.xml and Assets\\."""
    if not (program / EXECUTABLE).is_file():
        raise FileNotFoundError(f"{program / EXECUTABLE} not found: build the program first")
    if layout.exists():
        shutil.rmtree(layout)
    shutil.copytree(program, layout)
    (layout / "AppxManifest.xml").write_text(manifest(version, identity or load_identity()), encoding="utf-8")
    make_assets(layout / "Assets")
    return layout


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "layout":
        sys.path.insert(0, str(ROOT))
        from rsw import APP_VERSION

        layout = make_layout(Path(argv[1]), Path(argv[2]), APP_VERSION)
        print(f"MSIX layout for {store_version(APP_VERSION)}: {layout}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
