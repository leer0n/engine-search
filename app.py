"""Reverse Search Hub - All-engine scan (free).
Runs one image through many reverse image search engines with the open-source
PicImageSearch library (https://github.com/kitUIN/PicImageSearch) and returns
one combined JSON result. The image is kept in memory only and never saved.

Space settings > Variables and secrets:
  ACCESS_CODE     (secret)   password your friends type on the site
  ALLOWED_ORIGIN  (variable) your site address, e.g. https://yoursite.netlify.app
  SAUCENAO_KEY    (secret, optional) free key from saucenao.com for more art searches
"""
import asyncio, base64, hmac, os, re, time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PicImageSearch import (Ascii2D, BaiDu, Bing, Copyseeker, GoogleLens, Iqdb,
                            Network, SauceNAO, Tineye, TraceMoe, Yandex)

ACCESS_CODE = os.environ.get("ACCESS_CODE", "")
ORIGIN = os.environ.get("ALLOWED_ORIGIN", "")
SAUCENAO_KEY = os.environ.get("SAUCENAO_KEY") or None
LIMIT = 15                 # scans per IP per hour
MAX_BYTES = 5 * 1024 * 1024
ENGINE_TIMEOUT = 30

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=[ORIGIN] if ORIGIN else [],
                   allow_methods=["POST"], allow_headers=["Content-Type", "X-Access-Code"])
hits: dict[str, deque] = defaultdict(deque)


def limited(ip: str) -> bool:
    now, q = time.time(), hits[ip]
    while q and now - q[0] > 3600:
        q.popleft()
    q.append(now)
    return len(q) > LIMIT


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
    if not ACCESS_CODE or not hmac.compare_digest(req.headers.get("x-access-code", ""), ACCESS_CODE):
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
