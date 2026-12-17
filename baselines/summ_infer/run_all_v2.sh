#!/usr/bin/env bash
# Sinh đầu ra đánh giá cho MỘT model, 3 chế độ (mỗi chỉ số chấm trên đúng chế độ của nó):
#   short : theo văn phong bộ dữ liệu, không ép độ dài      -> chấm ROUGE-2 (F)      -> <NAME>_short/<bộ>
#   len   : độ dài theo bản tham chiếu (--ref_dir)           -> chấm length control   -> <NAME>_len/<bộ>
#   full  : tóm tắt chi tiết ~200 từ                         -> (tham khảo)           -> <NAME>_full/<bộ>
#   prompt: MỘT prompt chung cho mọi bộ, không văn phong / độ dài (cùng điều kiện các sản phẩm tương đương)
#                                                             -> chấm BARTScore        -> <NAME>_prompt/<bộ>
#
#   bash run_all.sh <NAME> <cổng> <served-name>
#   vd: nohup bash run_all.sh qwen8b_thang11 8180 summ-8b > run_all_8b.log 2>&1 &
#
# Biến môi trường:
#   MODES="short len full"     chế độ cần chạy (mặc định cả 3)
#   DATASETS="vietnews ..."    bộ cần chạy (mặc định cả 7)
#   FULL_REQ="..."             yêu cầu cho chế độ full (mặc định "tóm tắt chi tiết khoảng 200 từ")
#   STYLE_<bộ>=...             đổi văn phong của chế độ short/len cho một bộ, vd STYLE_xlsum=sapo
#   WORKERS=32                 số văn bản gửi server cùng lúc trong MỖI lượt run_folder (vLLM tự gom batch)
#   VERIFY=0                   0 (mặc định): sinh MỘT lần, không kiểm chứng / sinh lại (--no_verify) -> đo đúng model
#                              1: bật kiểm chứng + sinh lại tối đa 3 lần (như dịch vụ thật)
#   PARALLEL=1                 chạy các BỘ DỮ LIỆU song song (mỗi bộ một tiến trình, log riêng run_all_logs/<NAME>_<bộ>.log);
#                              tổng số yêu cầu đồng thời ~ WORKERS x số bộ -> giảm WORKERS (vd 8-16) khi bật
#
# Quy tắc cố định:
#   - vietnews, wikilingua: văn bản gốc đã tách dấu câu -> --no_detok ở MỌI chế độ (đầu ra cùng định dạng)
#   - ViM: script chấm length control chỉ lấy DÒNG ĐẦU bản tham chiếu -> --ref_lines first
#   - book: --kind sach ở chế độ short/len
#   - short/len: --no_chunk (đưa nguyên văn bản), TRỪ các bộ trong CHUNK_DS (mặc định "legal book"): văn bản rất dài
#     (legal > 8000 âm tiết: 4B hỏng 92% khi đưa nguyên) -> để run_folder tự chia đoạn (legal > 4000, sách > 6000 âm tiết)
#   - Thư mục đã có file thì bỏ qua file đó (chạy lại an toàn khi bị ngắt).
# QUAN TRỌNG: NAME, cổng và served-name phải cùng một model (kiểm tra: curl -s localhost:<cổng>/v1/models).
set -u
NAME=${1:?tên model (vd qwen8b_thang11)}; PORT=${2:?cổng server}; SERVED=${3:?served-model-name}
E=${E:-/workspace/storage-shared/nlp/users/dungdx4/textsum_platform_eval}
MODES=${MODES:-"short len full"}
DATASETS=${DATASETS:-"vietnews wikilingua xlsum vlsp22 ViM book legal"}
FULL_REQ=${FULL_REQ:-"tóm tắt chi tiết khoảng 200 từ"}
PROMPT_REQ=${PROMPT_REQ:-"Hãy tóm tắt văn bản sau bằng tiếng Việt"}
WORKERS=${WORKERS:-32}
VERIFY=${VERIFY:-0}
vf=(); [ "$VERIFY" = 1 ] || vf=(--no_verify)
PARALLEL=${PARALLEL:-0}
CHUNK_DS=${CHUNK_DS:-"legal book"}
cd "$(dirname "$0")"

# kiểm tra server đúng model trước khi chạy
got=$(curl -s "localhost:$PORT/v1/models" | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
if [ "$got" != "$SERVED" ]; then echo "LỖI: cổng $PORT đang serve '$got', không phải '$SERVED'"; exit 1; fi
echo "=== $NAME | cổng $PORT ($SERVED) | chế độ: $MODES | bộ: $DATASETS | kiểm chứng: $([ "$VERIFY" = 1 ] && echo bật || echo tắt)"

# văn phong mặc định của chế độ short/len theo bộ (đổi bằng STYLE_<bộ>=...; "-" = không truyền --style)
# xlsum (BBC, bản tham chiếu = câu dẫn đầu bài) dùng sapo như vietnews: ROUGE-2 ~25 so với ~13 khi không văn phong
default_style() { case $1 in vietnews|xlsum) echo sapo;; wikilingua) echo huong_dan;; legal) echo administrative;; *) echo -;; esac; }

run_ds() {
  local ds=$1
  [ -d "$E/data_raw/$ds" ] || { echo "bỏ qua $ds: không có $E/data_raw/$ds"; return; }
  local nd=(); case $ds in vietnews|wikilingua) nd=(--no_detok);; esac
  local sv="STYLE_$ds"; st=${!sv:-$(default_style "$ds")}
  sty=(); [ "$st" != "-" ] && sty=(--style "$st")
  kind=(--kind summ); [ "$ds" = book ] && { kind=(--kind sach); sty=(); }
  local nc=(--no_chunk); case " $CHUNK_DS " in *" $ds "*) nc=();; esac
  for mode in $MODES; do
    out="$E/data_sum/${NAME}_${mode}/$ds"
    extra=()
    case $mode in
      short) extra=("${kind[@]}" "${sty[@]}" "${nc[@]}") ;;
      len)   extra=("${kind[@]}" "${sty[@]}" "${nc[@]}" --ref_dir "$E/data_ref/$ds")
             [ "$ds" = ViM ] && extra+=(--ref_lines first) ;;
      full)  extra=(--kind summ --request "$FULL_REQ") ;;
      prompt) extra=(--kind summ --request "$PROMPT_REQ") ;;   # không --style / --ref_dir; văn bản dài tự chia đoạn
      *) echo "chế độ lạ: $mode"; continue ;;
    esac
    echo; echo "===== $NAME | $mode | $ds | ${extra[*]} ${nd[*]}"
    python3 run_folder.py --in_dir "$E/data_raw/$ds" --out_dir "$out" \
        --server "http://localhost:$PORT" --model "$SERVED" --workers "$WORKERS" "${extra[@]}" "${nd[@]}" "${vf[@]}"
    n_in=$(ls "$E/data_raw/$ds" | grep -c '\.txt$'); n_out=$(ls "$out" 2>/dev/null | grep -c '\.txt$')
    echo "   -> $n_out/$n_in file trong $out"
  done
}

if [ "$PARALLEL" = 1 ]; then
  mkdir -p run_all_logs
  for ds in $DATASETS; do
    run_ds "$ds" > "run_all_logs/${NAME}_${ds}.log" 2>&1 &
    echo "   $ds -> run_all_logs/${NAME}_${ds}.log (PID $!)"
  done
  wait
  for ds in $DATASETS; do grep -h -- "->" "run_all_logs/${NAME}_${ds}.log" 2>/dev/null | sed "s/^/[$ds]/"; done
else
  for ds in $DATASETS; do run_ds "$ds"; done
fi
echo; echo "=== xong $NAME"
