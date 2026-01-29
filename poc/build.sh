#!/bin/bash
# Build script for ScatterLM POC

set -e

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HIVE_ROOT="$SCRIPT_DIR/../.."

echo "Building ScatterLM POC..."

# Use bin/scatter if available, otherwise src/transpiler/main
TRANSPILER="$HIVE_ROOT/bin/scatter"
if [ ! -f "$TRANSPILER" ]; then
  TRANSPILER="$HIVE_ROOT/src/transpiler/main"
  if [ ! -f "$TRANSPILER" ]; then
    echo "Error: Transpiler not found. Run 'make build' first."
    exit 1
  fi
fi

# Transpile
"$TRANSPILER" transpile "$SCRIPT_DIR/src/main.sct" -o "$SCRIPT_DIR/scatterlm.nim"

# Compile with both lan and distributed scopes
cd "$SCRIPT_DIR"
nim c \
  -d:scatterDev \
  -d:scopes="ScopeLan,ScopeDistributed" \
  --path:"$HIVE_ROOT/src" \
  --hints:off \
  -o:scatterlm \
  scatterlm.nim

echo "✓ Built: ./scatterlm"
echo ""
echo "Run with: ./scatterlm"
echo "Or set OPENROUTER_API_KEY for cloud inference"
