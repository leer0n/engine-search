"""Reverse Search Hub - All-engine scan (free).
Runs one image through many reverse image search engines with the open-source
PicImageSearch library (https://github.com/kitUIN/PicImageSearch) and returns
one combined JSON result. The image is kept in memory only and never saved.

Space settings > Variables and secrets:
  ACCESS_CODE     (optional) if set, the site must send this code
  ALLOWED_ORIGIN  (optional) if set, only this site address may use the server
  SAUCENAO_KEY    (secret, optional) free key from saucenao.com for more art searches
  GEMINI_API_KEY  (secret, optional) enables AI search  (GEMINI_MODEL optional, default gemini-3.8-flash)
  SERPAPI_KEY     (secret, optional) enables Deep scan
Keys only ever live here, never in the website file.
"""
import asyncio, base64, hmac, json, os, re, secrets, time

import httpx
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PicImageSearch import (Ascii2D, BaiDu, Bing, Copyseeker, GoogleLens, Iqdb,
                            Network, SauceNAO, Tineye, TraceMoe, Yandex)

ACCESS_CODE = os.environ.get("ACCESS_CODE", "")
ORIGIN = os.environ.get("ALLOWED_ORIGIN", "")
SAUCENAO_KEY = os.environ.get("SAUCENAO_KEY") or None
LIMIT = 15                 # scans per IP per hour
MAX_BYTES = 5 * 1024 * 1024
ENGINE_TIMEOUT = 30

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=[ORIGIN] if ORIGIN else ["*"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Access-Code"])
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
SERP_KEY = os.environ.get("SERPAPI_KEY", "")
hits: dict[str, deque] = defaultdict(lambda: defaultdict(deque))
TEMP: dict[str, tuple] = {}   # deep-scan images, held in memory for a few seconds only


def limited(ip: str, kind: str = "scan", limit: int = LIMIT) -> bool:
    now, q = time.time(), hits[kind][ip]
    while q and now - q[0] > 3600:
        q.popleft()
    q.append(now)
    return len(q) > limit


def https(u) -> str:
    u = str(u or "")
    if u.startswith("//"):
        u = "https:" + u
    return u[:1000] if u.startswith("https://") else ""


def item(title="", url="", thumb="", source="", similarity=None):
    out = {"title": str(title or "")[:160], "link": https(url), "thumb": https(thumb), "source": str(source or "")[:80]}
    if similarity:
        out["similarity"] = round(float(similarity), 1)
    return out


def clean(items, n=24):
    return [i for i in items if i["link"]][:n]


async def run(name, coro):
    try:
        return name, {"results": await asyncio.wait_for(coro, ENGINE_TIMEOUT)}
    except asyncio.TimeoutError:
        return name, {"error": "timed out"}
    except Exception as e:  # engine changed its site, blocked us, etc.
        return name, {"error": (type(e).__name__ + ": " + str(e))[:160]}


async def google(c, img):
    r = await GoogleLens(client=c).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, getattr(i, "source", "")) for i in r.raw])

async def yandex(c, img):
    r = await Yandex(client=c).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, getattr(i, "source", "")) for i in r.raw])

async def bing(c, img):
    r = await Bing(client=c).search(file=img)
    rows = list(getattr(r, "pages_including", []) or []) + list(getattr(r, "visual_search", []) or [])
    return clean([item(getattr(i, "name", "") or getattr(i, "title", ""), i.url, i.thumbnail) for i in rows])

async def tineye(c, img):
    r = await Tineye(client=c).search(file=img)
    return clean([item(i.domain, i.url, i.thumbnail, i.domain) for i in r.raw])

async def saucenao(c, img):
    r = await SauceNAO(client=c, api_key=SAUCENAO_KEY).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, getattr(i, "source", ""), i.similarity) for i in r.raw if i.similarity >= 50])

async def iqdb(c, img):
    r = await Iqdb(client=c).search(file=img)
    return clean([item(getattr(i, "source", "") or "IQDB match", i.url, i.thumbnail, getattr(i, "source", ""), i.similarity) for i in r.raw])

async def ascii2d(c, img):
    r = await Ascii2D(client=c).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, "ascii2d") for i in r.raw[1:]])

async def tracemoe(c, img):
    r = await TraceMoe(client=c).search(file=img, chinese_title=False)
    out = []
    for i in r.raw[:5]:
        name = i.title_english or i.title_romaji or i.title_native or i.filename
        ep = f" - episode {i.episode}" if i.episode else ""
        out.append(item(f"{name}{ep}", f"https://anilist.co/anime/{i.anilist}", i.thumbnail, "trace.moe", i.similarity))
    return clean(out)

async def copyseeker(c, img):
    r = await Copyseeker(client=c).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, "") for i in r.raw])

async def baidu(c, img):
    r = await BaiDu(client=c).search(file=img)
    return clean([item(i.title, i.url, i.thumbnail, "Baidu") for i in r.raw])

ENGINES = {"Google Lens": google, "Yandex": yandex, "Bing": bing, "TinEye": tineye, "SauceNAO": saucenao,
           "IQDB": iqdb, "ascii2d": ascii2d, "trace.moe": tracemoe, "Copyseeker": copyseeker, "Baidu": baidu}


@app.api_route("/", methods=["GET", "HEAD"])
def health():
    return {"ok": True}


@app.post("/scan")
async def scan(req: Request):
    if ORIGIN and req.headers.get("origin") != ORIGIN:
        return JSONResponse({"error": "Forbidden"}, 403)
    if ACCESS_CODE and not hmac.compare_digest(req.headers.get("x-access-code", ""), ACCESS_CODE):
        return JSONResponse({"error": "Wrong access code"}, 401)
    ip = (req.headers.get("x-forwarded-for") or (req.client.host if req.client else "x")).split(",")[0].strip()
    if limited(ip):
        return JSONResponse({"error": "Too many scans. Try again in an hour."}, 429)
    try:
        body = await req.json()
        m = re.match(r"^data:image/(jpeg|png|webp);base64,([A-Za-z0-9+/=]+)$", str(body.get("image", "")))
        img = base64.b64decode(m.group(2)) if m else b""
    except Exception:
        img = b""
    if not img or len(img) > MAX_BYTES:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP image under 5 MB"}, 400)
    async with Network(timeout=ENGINE_TIMEOUT) as client:
        done = await asyncio.gather(*(run(n, f(client, img)) for n, f in ENGINES.items()))
    return {"engines": dict(done)}


def gate(req: Request):
    if ORIGIN and req.headers.get("origin") != ORIGIN:
        return JSONResponse({"error": "Forbidden"}, 403)
    if ACCESS_CODE and not hmac.compare_digest(req.headers.get("x-access-code", ""), ACCESS_CODE):
        return JSONResponse({"error": "Wrong access code"}, 401)
    return None


def client_ip(req: Request) -> str:
    return (req.headers.get("x-forwarded-for") or (req.client.host if req.client else "x")).split(",")[0].strip()


def parse_image(s: str):
    m = re.match(r"^data:image/(jpeg|png|webp);base64,([A-Za-z0-9+/=]+)$", str(s or ""))
    if not m:
        return None, None
    b = base64.b64decode(m.group(2))
    return (b, "image/" + m.group(1)) if len(b) <= MAX_BYTES else (None, None)


SYSTEM = """You turn someone's description of a thing they want to find online into strong search queries.
It can be anything: a video, meme, clip, game, show, product, artwork, article, or adult content. Do not refuse topics that are legal for adults.
If an image is attached, study its subject, objects, setting, colours, art or photo style, any visible text, logos or watermarks, and write queries that find the same image or visually similar ones. Name famous landmarks, products, games, shows or artworks if you recognise them, but never name or guess who a real person in the image is; describe people only generically.
Rules: never try to identify a real private person; never help find sexual content involving anyone under 18 or anyone without consent (reply with empty queries if asked).
Reply with ONLY JSON: {"summary":"one line: what they are probably looking for","queries":["4-8 short search queries, best first"],"x_queries":["0-4 X/Twitter style searches"],"tip":"one short tip"}"""


async def ai_queries(http: httpx.AsyncClient, q: str, data_url: str = ""):
    if not GEMINI_KEY:
        raise RuntimeError("AI search is not set up (GEMINI_API_KEY missing)")
    content = [{"type": "text", "text": q or "Find this image and images similar to it."},
               {"type": "image_url", "image_url": {"url": data_url}}] if data_url else q
    r = await http.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                        headers={"Authorization": "Bearer " + GEMINI_KEY},
                        json={"model": GEMINI_MODEL, "max_tokens": 600,
                              "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]})
    if r.status_code != 200:
        raise RuntimeError(f"AI service error ({r.status_code})")
    text = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
    m = re.search(r"\{[\s\S]*\}", text or "")
    out = json.loads(m.group(0)) if m else {}
    lst = lambda v: [str(s)[:200] for s in (v if isinstance(v, list) else [])][:8]
    return {"summary": str(out.get("summary", ""))[:300], "queries": lst(out.get("queries")),
            "x_queries": lst(out.get("x_queries")), "tip": str(out.get("tip", ""))[:300]}


@app.post("/ask")
async def ask(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "ask", 30):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    q = str(body.get("q", "")).strip()[:600]
    img = str(body.get("image") or "")
    if img and parse_image(img)[0] is None:
        return JSONResponse({"error": "Image too big or wrong type"}, 400)
    if not q and not img:
        return JSONResponse({"error": "Empty request"}, 400)
    try:
        async with httpx.AsyncClient(timeout=60) as http:
            return await ai_queries(http, q, img)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, 502)


@app.api_route("/img/{key}", methods=["GET", "HEAD"])
def temp_image(key: str):
    item = TEMP.get(key)
    if not item or item[2] < time.time():
        return Response(status_code=404)
    return Response(item[0], media_type=item[1], headers={"Cache-Control": "no-store"})


def serp_items(arr, n=24):
    out = []
    for x in (arr if isinstance(arr, list) else [])[:n]:
        out.append({"title": str(x.get("title") or x.get("source") or "")[:160], "link": https(x.get("link")),
                    "source": str(x.get("source") or x.get("domain") or "")[:80], "thumb": https(x.get("thumbnail")),
                    "exact": bool(x.get("exact_matches"))})
    return [o for o in out if o["link"]]


@app.post("/deep")
async def deep(req: Request):
    if (bad := gate(req)):
        return bad
    if not SERP_KEY:
        return JSONResponse({"error": "Deep scan is not set up (SERPAPI_KEY missing)"}, 501)
    if limited(client_ip(req), "deep", 10):
        return JSONResponse({"error": "Too many deep scans. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    data_url = str(body.get("image") or "")
    img, ctype = parse_image(data_url)
    if img is None:
        return JSONResponse({"error": "Deep scan needs a JPEG, PNG or WebP image under 5 MB"}, 400)
    q = str(body.get("q", "")).strip()[:600]
    key = secrets.token_urlsafe(24)
    TEMP[key] = (img, ctype, time.time() + 120)
    url = str(req.base_url).rstrip("/").replace("http://", "https://") + "/img/" + key
    try:
        async with httpx.AsyncClient(timeout=60) as http:
            async def serp(params):
                r = await http.get("https://serpapi.com/search.json", params={**params, "api_key": SERP_KEY})
                d = r.json()
                if r.status_code != 200 or d.get("error"):
                    raise RuntimeError(d.get("error") or f"error {r.status_code}")
                return d
            lens, yandex, bing, ai = await asyncio.gather(
                serp({"engine": "google_lens", "url": url, "type": "all", "safe": "off"}),
                serp({"engine": "yandex_images", "url": url}),
                serp({"engine": "bing_reverse_image", "image_url": url}),
                ai_queries(http, q, data_url), return_exceptions=True)
    finally:
        TEMP.pop(key, None)
    val = lambda r, f: {"error": str(r)[:200]} if isinstance(r, Exception) else f(r)
    return {"ai": None if isinstance(ai, Exception) else ai,
            "google": val(lens, lambda d: {"results": serp_items(d.get("visual_matches"))}),
            "yandex": val(yandex, lambda d: {"results": serp_items(d.get("images_results"))}),
            "bing": val(bing, lambda d: {"results": serp_items((d.get("pages_with_this_image") or []) + (d.get("related_content") or []))})}
