from summ_agent.service import SummService

svc = SummService("models.json")
text = open("vanban.txt", encoding="utf-8").read()

for req, structured in [("tóm tắt từ 3 đến 5 câu", False),            # -> model đã huấn luyện
                        ("nêu rõ trách nhiệm của các bộ ngành", False),  # -> model tổng quát (yêu cầu tự do)
                        ("", True)]:                                      # -> model tổng quát (bố cục hành chính)
    r = svc.summarize_auto([text], request=req, style="administrative", structured=structured)
    print(f"[{r['route']} / {r['model_size']}] {r['route_reason']} | đạt kiểm chứng: {r['verification']['passed']}")
    print(r["summary"], "\n" + "=" * 60)
