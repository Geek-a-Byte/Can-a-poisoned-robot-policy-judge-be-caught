#!/bin/bash
# topdf.sh <in.pptx> <out.pdf> : export with Keynote (LibreOffice is not installed)
IN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; OUT="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
osascript <<OSA
tell application "Keynote"
  set d to open POSIX file "$IN"
  export d to POSIX file "$OUT" as PDF
  close d saving no
end tell
OSA
