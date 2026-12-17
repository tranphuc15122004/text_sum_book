from summ_agent.client import SummClient

text = open("vanban.txt", encoding="utf-8").read()

think = SummClient("http://localhost:8001", "Qwen3-8B-VT")                 # model chế độ think
r = think.summarize([text], request="tóm tắt từ 3 đến 5 câu", style="administrative")
print(r["summary"], "| văn phong:", r["style"], "| đúng độ dài:", r.get("length_ok"), "| bị cắt:", r["truncated"])

r = think.extract([text], n_sentences=5)                                    # trích chọn (model có học nhiệm vụ này)
print("\n".join(r["sentences"]))

agent = SummClient("http://localhost:8002", "Qwen3-8B-VT2")                 # model chế độ B
r = agent.summarize_agent([text], style="journalism", request="khoảng 100 từ")
print(r["summary"], "| nộp bài:", r["submitted"], "| chuỗi gọi:", r["calls"])

# gpt-oss: SummClient(url, model, reasoning_effort="low")
# FastAPI: gọi các hàm trên trong def (không async) -> FastAPI tự chạy ở threadpool
