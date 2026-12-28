#!/usr/bin/env bash
# Legacy entrypoint retained for backward compatibility; delegates to BookSum v4.0 script.
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/b200_v40_deploy_and_test.sh" "$@"
