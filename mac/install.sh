#!/bin/bash
# Installs obCINE as a double-click Mac app. Safe to run again to update.
#   bash mac/install.sh            (from a checkout of the repo)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
SUPPORT="$HOME/Library/Application Support/Brand Studio"
if [ -w /Applications ]; then APP="/Applications/obCINE.app"; else APP="$HOME/Applications/obCINE.app"; mkdir -p "$HOME/Applications"; fi
# The app used to be called "Brand Studio": remove the old bundle (settings and projects are kept)
OLD_APP="$(dirname "$APP")/Brand Studio.app"
rm -rf "$OLD_APP" "$HOME/Applications/Brand Studio.app"
mkdir -p "$SUPPORT" "$HOME/Library/Logs"

echo "→ Copying app files"
rm -rf "$SUPPORT/app.new"; mkdir -p "$SUPPORT/app.new"
cp -R "$SRC/studio" "$SRC/requirements.txt" "$SUPPORT/app.new/"
rm -rf "$SUPPORT/app"; mv "$SUPPORT/app.new" "$SUPPORT/app"

echo "→ Python environment"
PY=""
for c in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
         /usr/local/bin/python3.12 /usr/local/bin/python3.11 python3.13 python3.12 python3.11 python3.10; do
  if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
done
if [ -z "$PY" ]; then
  if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
  "$UV" python install 3.12
  PY="$("$UV" python find 3.12)"
fi
echo "   using $PY"
[ -x "$SUPPORT/venv/bin/python" ] || "$PY" -m venv "$SUPPORT/venv"
"$SUPPORT/venv/bin/python" -m pip install -q --upgrade pip
"$SUPPORT/venv/bin/python" -m pip install -q -r "$SUPPORT/app/requirements.txt"
"$SUPPORT/venv/bin/python" -c "import sys; sys.path.insert(0, '$SUPPORT/app'); from studio.tools import ensure_ffmpeg; print('   ffmpeg:', ensure_ffmpeg())"

echo "→ Building $APP"
echo "→ Building the helper (Apple sound recognition, subject tracking, voice isolation)"
mkdir -p "$SUPPORT/bin"
if command -v swiftc >/dev/null 2>&1 && swiftc -O -o "$SUPPORT/bin/obcine-helper.new" "$SRC/mac/helper/main.swift" 2>"$SUPPORT/helper-build.log"; then
  mv -f "$SUPPORT/bin/obcine-helper.new" "$SUPPORT/bin/obcine-helper"
else
  echo "  (helper not built; see $SUPPORT/helper-build.log. The app still works without it.)"
fi
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>obCINE</string>
  <key>CFBundleDisplayName</key><string>obCINE</string>
  <key>CFBundleIdentifier</key><string>local.obcine.app</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>obCINE</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>LSUIElement</key><false/>
  <key>LSApplicationCategoryType</key><string>public.app-category.video</string>
</dict></plist>
PLIST
cat > "$APP/Contents/MacOS/obCINE" <<'LAUNCH'
#!/bin/bash
SUPPORT="$HOME/Library/Application Support/Brand Studio"
LOG="$HOME/Library/Logs/obCINE.log"
URL="http://127.0.0.1:8765/"
if curl -s -o /dev/null "$URL"; then open "$URL"; exit 0; fi
cd "$SUPPORT/app"
nohup "$SUPPORT/venv/bin/python" -m studio app --no-browser >>"$LOG" 2>&1 &
for i in $(seq 1 60); do sleep 0.5; curl -s -o /dev/null "$URL" && break; done
open "$URL"
LAUNCH
chmod +x "$APP/Contents/MacOS/obCINE"
if [ -f "$SRC/mac/icon.png" ] && command -v iconutil >/dev/null; then
  T="$(mktemp -d)/icon.iconset"; mkdir -p "$T"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$SRC/mac/icon.png" --out "$T/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$SRC/mac/icon.png" --out "$T/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$T" -o "$APP/Contents/Resources/icon.icns"
fi
touch "$APP"
mdimport "$APP" 2>/dev/null || true
if [ -x "$SUPPORT/venv/bin/python" ]; then
  # drop the old "Brand Studio" Dock tile
  "$SUPPORT/venv/bin/python" - <<'PY' || true
import plistlib, subprocess
d = plistlib.loads(subprocess.run(["defaults", "export", "com.apple.dock", "-"], capture_output=True, check=True).stdout)
apps = d.get("persistent-apps", [])
keep = [a for a in apps if "Brand%20Studio.app" not in str(a)]
if keep and len(keep) != len(apps):
    d["persistent-apps"] = keep
    subprocess.run(["defaults", "import", "com.apple.dock", "-"], input=plistlib.dumps(d), check=True)
PY
fi
if ! defaults read com.apple.dock persistent-apps 2>/dev/null | grep -q "obCINE.app"; then
  defaults write com.apple.dock persistent-apps -array-add "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>$APP</string><key>_CFURLStringType</key><integer>0</integer></dict></dict></dict>"
  killall Dock 2>/dev/null || true
fi
echo "✓ Installed at $APP (and in the Dock)."
