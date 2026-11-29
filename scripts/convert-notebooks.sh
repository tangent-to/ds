#!/bin/bash
# Convert the user-guide notebooks to Jekyll tutorials; see convert-notebooks.py
set -e
exec python3 "$(dirname "$0")/convert-notebooks.py" "$@"
