#!/usr/bin/env bash
# Chạy MCP server summ-vi trong venv RIÊNG (không đụng môi trường vLLM / train đang chạy).
#   bash mcp_server/run_mcp.sh setup         # một lần: tạo venv + pip install mcp (qua mirror nội bộ)
#   bash mcp_server/run_mcp.sh start         # chạy nền, log ở mcp_server/mcp.log
#   bash mcp_server/run_mcp.sh stop | status | test
# Biến: VENV_MCP=$HOME/venvs/summ_mcp  HOST=0.0.0.0  PORT=8310  CONFIG=<summ_infer>/models.json  DOC_ROOT=  CONC=16
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
VENV_MCP=${VENV_MCP:-$HOME/venvs/summ_mcp}; PY=$VENV_MCP/bin/python
HOST=${HOST:-0.0.0.0}; PORT=${PORT:-8310}; CONFIG=${CONFIG:-$ROOT/models.json}; CONC=${CONC:-16}
PIDF=$HERE/mcp.pid; LOG=$HERE/mcp.log
case "${1:-start}" in
  setup)
    python3 -m venv "$VENV_MCP"                   # venv sạch: summ_agent chỉ dùng thư viện chuẩn, không cần torch / vLLM
    "$VENV_MCP/bin/pip" install -U pip && "$VENV_MCP/bin/pip" install "mcp>=1.10"
    "$PY" -c "import mcp; print('mcp ok')" ;;
  start)
    [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && { echo "đang chạy (pid $(cat "$PIDF"))"; exit 0; }
    nohup "$PY" "$HERE/summ_mcp.py" --config "$CONFIG" --transport http --host "$HOST" --port "$PORT" \
      --max_concurrency "$CONC" ${DOC_ROOT:+--doc_root "$DOC_ROOT"} > "$LOG" 2>&1 &
    echo $! > "$PIDF"; sleep 3
    kill -0 "$(cat "$PIDF")" 2>/dev/null && echo "MCP summ-vi: http://$HOST:$PORT/mcp (pid $(cat "$PIDF"), log $LOG)" \
      || { echo "không khởi động được:"; tail -20 "$LOG"; exit 1; } ;;
  stop)
    [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null && echo "đã dừng"; rm -f "$PIDF" ;;
  status)
    [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && echo "đang chạy (pid $(cat "$PIDF"))" || echo "không chạy" ;;
  test)
    "$PY" "$HERE/test_summ_mcp.py" 2>/dev/null | grep -vE "^\s|HTTP" ;;
  *) echo "dùng: setup | start | stop | status | test"; exit 1 ;;
esac
