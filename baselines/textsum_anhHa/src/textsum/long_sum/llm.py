import os

os.environ.pop("http_proxy","")
os.environ.pop("https_proxy","")

from openai import AsyncOpenAI
import httpx
import re
from ..summ_agent.length_control import compliance  # noqa: E402
from ..summ_agent.think_mode import extract_answer, prompt_from_request  # noqa: E402

#MODEL = "qwen3_8b_cpt_ft_high_quality_bart_lafrt"
MODEL = "Qwen3-8B-VT"
HOST = "http://127.0.0.1:8001"

#MODEL = "gpt-oss-120b"
#HOST = "https://text-sum-gpt-oss-120b-runai-text-sum.runai-inference.cyberspace.vn"

TEMPERATURE = 0.0
TOP_P = 0.9
MAX_TOKENS = 8192

async def get_completion_vllm(
        input_prompt,
        system_prompt=None,
        model=MODEL,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
        server_host=HOST,
):
    client = AsyncOpenAI(
        api_key="EMPTY",
        base_url=f"{server_host}/v1",
        http_client=httpx.AsyncClient(verify=False),
        timeout=180
    )
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": input_prompt})
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            seed=0,
            top_p=top_p,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}}
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"model-:{model}", e)
        return None

async def _summarize(text, requirement=None):
    system_prompt =  "Bạn là trợ lý chuyên tóm tắt văn bản tiếng Việt. Hãy tạo bản tóm tắt chính xác, mạch lạc, chỉ giữ các thông tin quan trọng và không thêm thông tin không có trong văn bản nguồn. Chỉ trả về nội dung tóm tắt."
    if requirement:
        prompt = f"""Hãy tóm tắt văn bản sau bằng tiếng Việt:\n\n{text}\n\nYêu cầu như sau: {requirement}:"""
    else:
        prompt = f"""Hãy tóm tắt văn bản sau bằng tiếng Việt:\n\n{text}"""
    response = await get_completion_vllm(prompt, system_prompt)
    return response
    

async def summarize(text, requirement, style=None, persona=None):
    messages, spec = prompt_from_request([text], requirement, style=style, persona=None)
    client = AsyncOpenAI(
        api_key="EMPTY",
        base_url=f"{HOST}/v1",
        http_client=httpx.AsyncClient(verify=False),
        timeout=180
    )
    response = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            seed=0,
            top_p=TOP_P,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}}
        )
    raw = response.choices[0].message.content or ""
    result = extract_answer(raw)['summary']
    return result