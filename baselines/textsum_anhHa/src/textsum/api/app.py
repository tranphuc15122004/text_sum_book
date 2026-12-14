from .api_models import SummarizationRequest, SummarizationResult
from fastapi import FastAPI, UploadFile, File, Form
import os
from docx import Document
import pymupdf
import underthesea
from ..long_sum.community_detection import summarize_sentences
from ..summ_agent.length_control import compliance  # noqa: E402
from ..summ_agent.think_mode import extract_answer, prompt_from_request  # noqa: E402

os.environ.pop("http_proxy","")
os.environ.pop("https_proxy","")
app = FastAPI()

from openai import AsyncOpenAI
import httpx
import re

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

async def _summarize(text, requirement):
    system_prompt =  "Bạn là trợ lý chuyên tóm tắt văn bản tiếng Việt. Hãy tạo bản tóm tắt chính xác, mạch lạc, chỉ giữ các thông tin quan trọng và không thêm thông tin không có trong văn bản nguồn. Chỉ trả về nội dung tóm tắt."
    if requirement:
        prompt = f"""Hãy tóm tắt văn bản sau bằng tiếng Việt:\n\n{text}\n\nYêu cầu như sau: {requirement}:"""
    else:
        prompt = f"""Hãy tóm tắt văn bản sau bằng tiếng Việt:\n\n{text}"""
    response = await get_completion_vllm(prompt, system_prompt)
    return response

async def summarize(text, requirement, style=None, persona=None):
    messages, spec = prompt_from_request([text], requirement, style=style, persona=persona)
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
    
async def summarize_acc(text,requirement, style, persona, chunk_words=1000):
    if chunk_words <= 0:
        raise ValueError("chunk_words phải lớn hơn 0.")

    words = text.split()
    if not words:
        return ""

    summary = ""
    total = (len(words) + chunk_words - 1) // chunk_words

    for index, start in enumerate(range(0, len(words), chunk_words), 1):
        chunk = " ".join(words[start:start + chunk_words])

        combined_text = (
            summary + "\n\n" + chunk
            if summary
            else chunk
        )

        summary = await summarize(combined_text, requirement, style, persona)

    return summary

@app.post("/summarize/text")
async def summarize_text(summarization_req:SummarizationRequest) -> SummarizationResult:
    summary = await summarize_acc(summarization_req.text, summarization_req.requirement, summarization_req.style, summarization_req.persona)
    return SummarizationResult(summary=summary)


@app.post("/summarize/file")
async def summarize_file(file: UploadFile = File(...), requirement: str = Form(...), style:str=Form(...), persona:str=Form(...)):
    if file.filename.endswith(".pdf"):
        with pymupdf.open(file.filename) as pdf:
            text = "\n\n".join(page.get_text() for page in pdf)
    elif file.filename.endswith(".docx"):
        doc = Document(file.filename)
        text = "\n\n".join([p.text for p in doc.paragraphs])
    else:
        text = await file.read() # Đọc file text
    #summary = await summarize_acc(text, requirement)
    sentences = underthesea.sent_tokenize(text)
    summary = await summarize_sentences(sentences ,requirement, style, persona)
    return SummarizationResult(summary=summary)