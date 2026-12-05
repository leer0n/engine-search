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
from ddgs import DDGS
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
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")   # free models router, reads images too
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")              # text only
FIRECRAWL_KEY = os.environ.get("FIRECRAWL_API_KEY", "")
hits: dict[str, deque] = defaultdict(lambda: defaultdict(deque))
ENGINE_SLOTS = asyncio.Semaphore(4)   # at most 4 engines at once, so the free server doesn't run out of memory


@app.middleware("http")
async def never_crash(request: Request, call_next):
    """Turn any unexpected server error into a readable JSON error the website can show (with CORS headers)."""
    try:
        return await call_next(request)
    except Exception as e:
        return JSONResponse({"error": f"Server error: {type(e).__name__}: {str(e)[:150]}"}, 500,
                            headers={"Access-Control-Allow-Origin": ORIGIN or "*", "Vary": "Origin"})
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


def thumb_ok(t) -> str:
    """Accept normal https thumbnails and small inline (base64) ones, which Google Lens often uses."""
    t = str(t or "")
    if t.startswith("//"):
        t = "https:" + t
    if t.startswith("http://"):          # e.g. Baidu: most image hosts also serve https
        t = "https://" + t[7:]
    if re.match(r"^data:image/(jpeg|jpg|png|webp|gif);base64,[A-Za-z0-9+/=]+$", t) and len(t) < 200_000:
        return t
    return https(t)


def item(title="", url="", thumb="", source="", similarity=None):
    out = {"title": str(title or "")[:160], "link": https(url), "thumb": thumb_ok(thumb), "source": str(source or "")[:80]}
    if similarity:
        out["similarity"] = round(float(similarity), 1)
    return out


def clean(items, n=24):
    return [i for i in items if i["link"]][:n]


def page_of(r):
    u = https(getattr(r, "url", ""))
    return "" if ("/api/" in u or "api." in u.split("/")[2:3][0] if u else True) else u


def rows(items, src=""):
    return clean([item(getattr(i, "title", "") or getattr(i, "name", ""), getattr(i, "url", ""), getattr(i, "thumbnail", ""),
                       getattr(i, "source", "") or getattr(i, "domain", "") or src, getattr(i, "similarity", None) or None) for i in (items or [])])


async def serp_get(http, params):
    r = await http.get("https://serpapi.com/search.json", params={**params, "api_key": SERP_KEY})
    d = r.json()
    if r.status_code != 200 or d.get("error"):
        raise RuntimeError(d.get("error") or f"error {r.status_code}")
    return d


async def google(c, img, opts):
    cc, words = opts.get("country") or "US", (opts.get("q") or None)
    allr, vis, ex = await asyncio.gather(GoogleLens(client=c, country=cc).search(file=img, q=words),
                                         GoogleLens(client=c, search_type="visual_matches", country=cc).search(file=img, q=words),
                                         GoogleLens(client=c, search_type="exact_matches", country=cc).search(file=img), return_exceptions=True)
    if all(isinstance(x, Exception) for x in (allr, vis, ex)):
        raise allr
    ok = lambda r: not isinstance(r, Exception)
    related = []
    if ok(allr):
        for i in getattr(allr, "related_searches", [])[:10]:
            if getattr(i, "title", ""):
                related.append({"title": str(i.title)[:80], "link": https(getattr(i, "url", ""))})
    return {"page": https(getattr(allr, "url", "")) if ok(allr) else "", "all": rows(allr.raw) if ok(allr) else [], "related": related,
            "exact": rows(ex.raw) if ok(ex) else [], "similar": rows(vis.raw) if ok(vis) else []}

async def yandex(c, img, opts):
    r = await Yandex(client=c).search(file=img)
    page = https(getattr(r, "url", ""))
    out = {"exact": rows(r.raw), "similar": [], "page": page,
           "similar_page": (page + ("&" if "?" in page else "?") + "cbir_page=similar") if page else ""}
    if opts.get("similar") and SERP_KEY and opts.get("url"):
        try:
            async with httpx.AsyncClient(timeout=40) as http:
                d = await serp_get(http, {"engine": "yandex_images", "url": opts["url"], "tab": "similar"})
            out["similar"] = serp_items(d.get("images_results"))
        except Exception as e:
            out["similar_error"] = str(e)[:120]
    elif not SERP_KEY:
        out["similar_error"] = "More similar images: use the View more button"
    return out

async def yandex_ru(c, img, opts):
    r = await Yandex(client=c, base_url="https://yandex.ru").search(file=img)
    page = https(getattr(r, "url", ""))
    out = {"exact": rows(r.raw), "similar": [], "page": page}
    if opts.get("similar") and SERP_KEY and opts.get("url"):
        try:
            async with httpx.AsyncClient(timeout=40) as http:
                d = await serp_get(http, {"engine": "yandex_images", "url": opts["url"], "tab": "similar", "yandex_domain": "yandex.ru"})
            out["similar"] = serp_items(d.get("images_results"))
        except Exception as e:
            out["similar_error"] = str(e)[:120]
    elif not SERP_KEY:
        out["similar_error"] = "More similar images: use the View more button"
    return out


async def bing(c, img, opts):
    r = await Bing(client=c).search(file=img)
    return {"exact": rows(getattr(r, "pages_including", [])), "similar": rows(getattr(r, "visual_search", [])), "page": page_of(r)}

async def tineye(c, img, opts):
    r = await Tineye(client=c).search(file=img)
    return {"exact": clean([item(i.domain, i.url, i.thumbnail, i.domain) for i in r.raw]), "similar": [], "note": "TinEye only finds copies of the same image", "page": page_of(r)}

async def saucenao(c, img, opts):
    r = await SauceNAO(client=c, api_key=SAUCENAO_KEY).search(file=img)
    return {"exact": rows([i for i in r.raw if i.similarity >= 80]), "similar": rows([i for i in r.raw if 50 <= i.similarity < 80]), "page": page_of(r)}

async def iqdb(c, img, opts):
    r = await Iqdb(client=c).search(file=img)
    return {"exact": rows([i for i in r.raw if i.similarity >= 85], "IQDB"), "similar": rows([i for i in r.raw if i.similarity < 85], "IQDB"), "page": page_of(r)}

async def ascii2d(c, img, opts):
    r = await Ascii2D(client=c).search(file=img)
    return {"exact": rows(r.raw[1:], "ascii2d"), "similar": [], "page": page_of(r)}

async def tracemoe(c, img, opts):
    r = await TraceMoe(client=c).search(file=img, chinese_title=False)
    out = []
    for i in r.raw[:5]:
        name = i.title_english or i.title_romaji or i.title_native or i.filename
        ep = f" - episode {i.episode}" if i.episode else ""
        out.append(item(f"{name}{ep}", f"https://anilist.co/anime/{i.anilist}", i.thumbnail, "trace.moe", i.similarity))
    return {"exact": clean(out[:1]), "similar": clean(out[1:])}

async def copyseeker(c, img, opts):
    r = await Copyseeker(client=c).search(file=img)
    return {"exact": rows(r.raw), "similar": []}

async def baidu(c, img, opts):
    r = await BaiDu(client=c).search(file=img)
    return {"exact": rows(getattr(r, "exact_matches", []), "Baidu"), "similar": rows(r.raw, "Baidu"), "page": page_of(r)}

async def reddit_engine(c, img, opts):
    """Reddit has no image search, so ask Yandex, Bing and Google where this image appears and keep the Reddit hits."""
    found = await asyncio.gather(yandex(c, img, {}), bing(c, img, {}), google(c, img, opts), return_exceptions=True)
    exact, seen, related = [], set(), []
    for res in found:
        if isinstance(res, Exception):
            continue
        related += [r["title"] for r in res.get("related", [])]
        for r in (res.get("exact") or []) + (res.get("all") or []) + (res.get("similar") or []):
            if ("reddit.com" in r["link"] or "redd.it" in r["link"] or "redd.it" in r.get("thumb", "")) and r["link"] not in seen:
                seen.add(r["link"]); exact.append({**r, "source": "Reddit"})
    similar = []
    if related:
        media, _ = await asyncio.to_thread(reddit_media, related[0], 40)
        if media:
            similar = [{"title": m["title"], "link": m["link"], "thumb": m["thumb"], "source": m["sub"] + (" · video" if m["video"] else "")} for m in media]
        else:
            pics = await asyncio.to_thread(ddgs_images, f"site:reddit.com {related[0]}", 20)
            similar = [{"title": p["title"], "link": p["link"], "thumb": p["thumb"] or p["image"], "source": "Reddit via " + p.get("engine", "search")}
                       for p in pics if "redd" in p["link"] + p["image"]]
    if all(isinstance(r, Exception) for r in found):
        raise found[0]
    return {"exact": exact, "similar": similar[:20],
            "note": "No Reddit posts with this image were found" if not exact else ""}


def xcancel_search(q, n=20):
    """X posts from xcancel's own search page. If xcancel asks for a browser check, we skip it (no bypassing)."""
    try:
        r = httpx.get("https://xcancel.com/search", params={"f": "tweets", "q": q}, headers=UA, timeout=12, follow_redirects=True)
        if r.status_code != 200 or "timeline-item" not in r.text:
            DIAG["xcancel"] = f"status {r.status_code}, no timeline (may require a browser check)"
            return [], []
        doc = lxml_html.fromstring(r.text)
    except Exception as e:
        DIAG["xcancel"] = (type(e).__name__ + ": " + str(e))[:150]
        return [], []
    posts, pics = [], []
    for item in doc.find_class("timeline-item")[:n]:
        a_el = next(iter(item.find_class("tweet-link")), None)
        path = a_el.get("href", "") if a_el is not None else ""
        link = "https://x.com" + path.split("#")[0] if path.startswith("/") else ""
        user = path.split("/")[1] if path.count("/") >= 2 else ""
        body = " ".join(c.text_content().strip() for c in item.find_class("tweet-content"))[:240]
        if not link:
            continue
        posts.append({"title": ("@" + user + ": " if user else "") + body[:120], "link": link, "text": body, "sotwe": sotwe_of(link)})
        for img in item.iter("img"):
            src = img.get("src") or ""
            if "/pic/" in src:
                pics.append({"title": body[:120], "link": link, "thumb": "https://xcancel.com" + src if src.startswith("/") else src,
                             "image": "", "source": "X @" + user, "sotwe": sotwe_of(link)})
    return posts, pics


XHOSTS = ("x.com", "twitter.com", "twimg.com", "sotwe.com", "xcancel.com", "nitter")


def sotwe_of(link):
    m = re.search(r"(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})(?:/status/(\d+))?", link)
    return ("https://www.sotwe.com/" + m.group(1)) if m and m.group(1).lower() not in ("i", "search", "home", "hashtag") else ""


async def x_engine(c, img, opts):
    """X has no image search either: find where Yandex, Bing and Google saw this image on X, plus similar X pictures."""
    found = await asyncio.gather(yandex(c, img, {}), bing(c, img, {}), google(c, img, opts), return_exceptions=True)
    if all(isinstance(r, Exception) for r in found):
        raise found[0]
    exact, seen, related = [], set(), []
    for res in found:
        if isinstance(res, Exception):
            continue
        related += [r["title"] for r in res.get("related", [])]
        for r in (res.get("exact") or []) + (res.get("all") or []) + (res.get("similar") or []):
            blob = r["link"] + r.get("thumb", "")
            if any(h in blob for h in XHOSTS) and r["link"] not in seen:
                seen.add(r["link"])
                sw = sotwe_of(r["link"])
                exact.append({**r, "source": "X" + (" · Sotwe: " + sw.rsplit("/", 1)[-1] if sw else ""), "sotwe": sw})
    similar = []
    if related:
        _, xp = await asyncio.to_thread(xcancel_search, related[0], 20)
        similar = [{**p, "source": p["source"] + " (xcancel)"} for p in xp]
    if related and not similar:
        pics = await asyncio.to_thread(ddgs_images, f"site:x.com {related[0]}", 20)
        similar = [{"title": p["title"], "link": p["link"], "thumb": p["thumb"] or p["image"], "source": "X via " + p.get("engine", "search"), "sotwe": sotwe_of(p["link"])}
                   for p in pics if any(h in p["link"] + p["image"] for h in XHOSTS)]
    return {"exact": exact, "similar": similar[:20], "note": "" if exact else "This image wasn't found on X by the engines"}


ENGINES = {"google": google, "yandex": yandex, "bing": bing, "tineye": tineye, "sauce": saucenao,
           "iqdb": iqdb, "ascii2d": ascii2d, "trace": tracemoe, "copyseeker": copyseeker, "baidu": baidu, "reddit": reddit_engine, "yandexru": yandex_ru, "x": x_engine}
NAMES = {"x": "X / Sotwe", "reddit": "Reddit", "yandexru": "Yandex RU", "google": "Google Lens", "yandex": "Yandex", "bing": "Bing", "tineye": "TinEye", "sauce": "SauceNAO",
         "iqdb": "IQDB", "ascii2d": "ascii2d", "trace": "trace.moe", "copyseeker": "Copyseeker", "baidu": "Baidu"}


async def run(key, img, opts):
    async with ENGINE_SLOTS:
        try:
            async with Network(timeout=ENGINE_TIMEOUT) as client:
                return key, await asyncio.wait_for(ENGINES[key](client, img, opts), ENGINE_TIMEOUT + 15)
        except asyncio.TimeoutError:
            return key, {"error": "timed out"}
        except BaseException as e:  # includes cancellations; one engine must never break the whole search
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            return key, {"error": (type(e).__name__ + ": " + str(e))[:160]}


HOLD_SECONDS = 900   # images stay in memory 15 min so "Open on Google/Yandex" links keep working


def hold_image(req, img, ctype, seconds=180):
    now = time.time()
    for k in [k for k, v in TEMP.items() if v[2] < now]:
        TEMP.pop(k, None)
    while len(TEMP) > 150:
        TEMP.pop(next(iter(TEMP)))
    key = secrets.token_urlsafe(24)
    TEMP[key] = (img, ctype, now + seconds)
    return key, str(req.base_url).rstrip("/").replace("http://", "https://") + "/img/" + key


@app.api_route("/", methods=["GET", "HEAD"])
def health():
    return {"ok": True}


async def read_image(req):
    try:
        body = await req.json()
    except Exception:
        body = {}
    img, ctype = parse_image(str(body.get("image") or ""))
    return body, img, ctype


@app.post("/scan")
async def scan(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req)):
        return JSONResponse({"error": "Too many scans. Try again in an hour."}, 429)
    body, img, ctype = await read_image(req)
    if img is None:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP image under 5 MB"}, 400)
    key, url = hold_image(req, img, ctype, HOLD_SECONDS)
    opts = {"similar": bool(body.get("similar")), "url": url, "country": country_of(body), "q": words_of(body)}
    chosen = [k for k in (body.get("engines") or ENGINES) if k in ENGINES] or list(ENGINES)
    done = await asyncio.gather(*(run(k, img, opts) for k in chosen))
    return {"image_url": url, "engines": {NAMES[k]: v for k, v in done}}


@app.post("/host")
async def host(req: Request):
    """Hold an image for 5 minutes at a private link so sites that search by image link can use it."""
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "host", 60):
        return JSONResponse({"error": "Too many uploads. Try again in an hour."}, 429)
    body, img, ctype = await read_image(req)
    if img is None:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP image under 5 MB"}, 400)
    _, url = hold_image(req, img, ctype, 300)
    return {"image_url": url}


@app.post("/engine/{name}")
async def one_engine(name: str, req: Request):
    if (bad := gate(req)):
        return bad
    if name not in ENGINES:
        return JSONResponse({"error": "Unknown engine"}, 404)
    if limited(client_ip(req), "engine", 60):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    body, img, ctype = await read_image(req)
    if img is None:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP image under 5 MB"}, 400)
    key, url = hold_image(req, img, ctype, 300 if name in ("google", "yandex", "yandexru") else HOLD_SECONDS)
    _, res = await run(name, img, {"similar": True, "url": url, "country": country_of(body), "q": words_of(body)})
    return {"engine": NAMES[name], "image_url": url, **res}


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
    content = [{"type": "text", "text": q or "Find this image and images similar to it."},
               {"type": "image_url", "image_url": {"url": data_url}}] if data_url else q
    text = await gemini_raw(http, SYSTEM, content, 600)
    m = re.search(r"\{[\s\S]*\}", text)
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
                serp({"engine": "google_lens", "url": url, "type": "all", "safe": "off", **({"country": str(body.get("country")).lower()} if body.get("country") else {}), **({"q": words_of(body)} if words_of(body) else {})}),
                serp({"engine": "yandex_images", "url": url}),
                serp({"engine": "bing_reverse_image", "image_url": url}),
                ai_queries(http, q, data_url), return_exceptions=True)
    finally:
        TEMP.pop(key, None)
    val = lambda r, f: {"error": str(r)[:200]} if isinstance(r, Exception) else f(r)
    return {"ai": None if isinstance(ai, Exception) else ai,
            "google": val(lens, lambda d: {"overview": " ".join(str(b.get("snippet", "")) for b in ((d.get("ai_overview") or {}).get("text_blocks") or []) if isinstance(b, dict))[:1500],
                                            "all": serp_items(d.get("organic_results")),
                                            "exact": [x for x in serp_items(d.get("visual_matches")) if x["exact"]],
                                            "similar": [x for x in serp_items(d.get("visual_matches")) if not x["exact"]],
                                            "related": [{"title": str(r.get("query", ""))[:80], "link": https(r.get("link"))} for r in (d.get("related_content") or [])[:10]]}),
            "yandex": val(yandex, lambda d: {"results": serp_items(d.get("images_results"))}),
            "bing": val(bing, lambda d: {"results": serp_items((d.get("pages_with_this_image") or []) + (d.get("related_content") or []))})}


FALLBACK_MODELS = [m for m in dict.fromkeys([GEMINI_MODEL, "gemini-flash-latest", "gemini-flash-lite-latest"]) if m]


async def chat_openai_style(http, url, key, model, system, content, max_tokens, extra_headers=None):
    r = await http.post(url, headers={"Authorization": "Bearer " + key, **(extra_headers or {})},
                        json={"model": model, "max_tokens": max_tokens,
                              "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]})
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code}")
    return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


async def gemini_raw(http, system, content, max_tokens=700):
    """Gemini first; if it is busy or missing, OpenRouter (free models, can read images), then Groq (text only)."""
    errors = []
    if GEMINI_KEY:
        try:
            return await gemini_only(http, system, content, max_tokens)
        except Exception as e:
            errors.append("Gemini " + str(e)[:60])
    has_images = isinstance(content, list) and any(c.get("type") == "image_url" for c in content)
    if OPENROUTER_KEY:
        try:
            return await chat_openai_style(http, "https://openrouter.ai/api/v1/chat/completions", OPENROUTER_KEY, OPENROUTER_MODEL,
                                           system, content, max_tokens, {"X-Title": "Reverse Search Hub"})
        except Exception as e:
            errors.append("OpenRouter " + str(e)[:40])
    if GROQ_KEY and not has_images:
        try:
            return await chat_openai_style(http, "https://api.groq.com/openai/v1/chat/completions", GROQ_KEY, GROQ_MODEL, system, content, max_tokens)
        except Exception as e:
            errors.append("Groq " + str(e)[:40])
    raise RuntimeError("All AI services failed (" + "; ".join(errors or ["no AI keys set"]) + "). Try again in a minute.")


async def gemini_only(http, system, content, max_tokens=700):
    last = "AI service error"
    for model in FALLBACK_MODELS:
        for attempt in range(2):
            r = await http.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                                headers={"Authorization": "Bearer " + GEMINI_KEY},
                                json={"model": model, "max_tokens": max_tokens,
                                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]})
            if r.status_code == 200:
                return (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
            last = f"AI service error ({r.status_code})"
            if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            break   # other errors (e.g. 404 unknown model): try the next model
    raise RuntimeError(last)


async def gemini_json(http, system, q, data_urls=None):
    if isinstance(data_urls, str):
        data_urls = [data_urls] if data_urls else []
    data_urls = [d for d in (data_urls or []) if d][:4]
    content = ([{"type": "text", "text": q or "Analyse these images."}] +
               [{"type": "image_url", "image_url": {"url": d}} for d in data_urls]) if data_urls else q
    text = await gemini_raw(http, system, content)
    m = re.search(r"\{[\s\S]*\}", text)
    return json.loads(m.group(0)) if m else {}


def words_of(body):
    return str(body.get("gq") or "").strip()[:120]


def country_of(body):
    c = str(body.get("country") or "").upper()
    return c if re.fullmatch(r"[A-Z]{2}", c) else "US"


def body_images(body):
    """Accept 'image' (one) and/or 'images' (up to 4); return list of valid data URLs."""
    raw = ([body.get("image")] if body.get("image") else []) + list(body.get("images") or [])
    out = []
    for d in raw[:4]:
        if parse_image(str(d))[0] is not None:
            out.append(str(d))
    return out, len(raw) != len(out)


THEME_SYSTEM = """You help find images with the same scene, subject and mood as the given image(s) or description. If several images are given, work out the theme they share and search for that.
Describe what matters visually (subject, action, setting, time of day, colours, lighting, style, mood) and write image search queries that would surface matching pictures.
Never name or guess who a real person is; describe people generically. Nothing sexual involving minors or non-consensual content (return empty queries).
Reply ONLY JSON: {"description":"one vivid sentence","queries":["5 short image-search queries, most precise first, e.g. 'skater smoking night blue sky'"]}"""

X_SYSTEM = """You help find posts on X (Twitter). From the image and/or text, pull out exact visible text, @handles, hashtags and the topic.
Never identify private people from their face. Reply ONLY JSON: {"handles":["@..."],"quotes":["exact short phrases from the image"],"queries":["3-6 search queries for X posts"]}"""


DIAG = {}   # last error per search type, shown at /diag


def serp_sync(params):
    if not SERP_KEY:
        return {}
    try:
        r = httpx.get("https://serpapi.com/search.json", params={**params, "api_key": SERP_KEY}, timeout=25)
        d = r.json()
        return {} if d.get("error") else d
    except Exception as e:
        DIAG["serpapi"] = str(e)[:150]
        return {}


def firecrawl_search(q, kind, n=20):
    if not FIRECRAWL_KEY:
        return []
    try:
        r = httpx.post("https://api.firecrawl.dev/v2/search", headers={"Authorization": "Bearer " + FIRECRAWL_KEY},
                       json={"query": q, "limit": n, "sources": [kind]}, timeout=30)
        d = (r.json() or {}).get("data") or {}
        return d.get(kind) or []
    except Exception as e:
        DIAG["firecrawl_search"] = str(e)[:150]
        return []


def ddgs_images(q, n=30):
    out = []
    for backend in ("bing", "duckduckgo"):
        try:
            for r in DDGS(timeout=8).images(q, safesearch="off", max_results=n, backend=backend):
                out.append({"title": str(r.get("title", ""))[:160], "image": https(r.get("image")), "thumb": https(r.get("thumbnail")),
                            "link": https(r.get("url")), "source": str(r.get("source", ""))[:60], "query": q,
                            "engine": "Bing" if backend == "bing" else "DuckDuckGo"})
        except Exception as e:
            DIAG["images_" + backend] = (type(e).__name__ + ": " + str(e))[:150]
            continue
    if not out:   # free search blocked: Firecrawl first
        for r in firecrawl_search(q, "images", min(n, 20)):
            img = https(r.get("imageUrl") or r.get("image") or r.get("url"))
            out.append({"title": str(r.get("title", ""))[:160], "image": img, "thumb": img,
                        "link": https(r.get("url") or r.get("source")), "source": "", "query": q, "engine": "Firecrawl"})
    if not out:   # then Google Images through SerpApi (1 search)
        d = serp_sync({"engine": "google_images", "q": q, "safe": "off"})
        for r in (d.get("images_results") or [])[:n]:
            out.append({"title": str(r.get("title", ""))[:160], "image": https(r.get("original")), "thumb": https(r.get("thumbnail")),
                        "link": https(r.get("link")), "source": str(r.get("source", ""))[:60], "query": q, "engine": "Google"})
    return out


def ddgs_text(q, n=10):
    out = []
    try:
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("href")), "text": str(r.get("body", ""))[:240]}
               for r in DDGS(timeout=8).text(q, safesearch="off", max_results=n)]
    except Exception as e:
        DIAG["text"] = (type(e).__name__ + ": " + str(e))[:150]
    if not out:   # free search blocked: Firecrawl first
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("url")), "text": str(r.get("description", ""))[:240]}
               for r in firecrawl_search(q, "web", n)]
        out = [o for o in out if o["link"]]
    if not out:   # then Google through SerpApi (1 search)
        d = serp_sync({"engine": "google", "q": q, "safe": "off", "num": n})
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("link")), "text": str(r.get("snippet", ""))[:240]}
               for r in (d.get("organic_results") or [])[:n]]
    return out


@app.get("/diag")
async def diag():
    """Open this address in a browser to see whether the free searches work from the server."""
    def test():
        try:
            return len(DDGS(timeout=8).text("cats", max_results=5)), len(DDGS(timeout=8).images("cats", max_results=5, backend="bing"))
        except Exception as e:
            DIAG["diag"] = (type(e).__name__ + ": " + str(e))[:150]
            return -1, -1
    t, i = await asyncio.to_thread(test)
    v = await asyncio.to_thread(lambda: (len(ddgs_videos_raw("cats", 5)), len(youtube_direct("cats", 5)), len(bing_videos("cats", 5)), len(dailymotion_videos("cats", 5))))
    rm = await asyncio.to_thread(lambda: len(reddit_media("cats", 10)[0]))
    xc = await asyncio.to_thread(lambda: len(xcancel_search("cats", 5)[0]))
    return {"videos_duckduckgo": v[0], "videos_youtube_direct": v[1], "videos_bing": v[2], "videos_dailymotion": v[3], "reddit_api_media": rm, "reddit_api_set": bool(REDDIT_ID and REDDIT_SECRET),
            "xcancel_posts": xc, "free_text_results": t, "free_image_results": i, "openrouter_key_set": bool(OPENROUTER_KEY),
            "groq_key_set": bool(GROQ_KEY), "firecrawl_key_set": bool(FIRECRAWL_KEY), "last_errors": DIAG, "serpapi_key_set": bool(SERP_KEY), "gemini_key_set": bool(GEMINI_KEY)}


@app.post("/theme")
async def theme(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "theme", 20):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    imgs, bad_img = body_images(body)
    q = str(body.get("q", "")).strip()[:400]
    if bad_img:
        return JSONResponse({"error": "An image is too big or the wrong type"}, 400)
    if not imgs and not q:
        return JSONResponse({"error": "Add an image or describe the look"}, 400)
    note = ""
    async with httpx.AsyncClient(timeout=45) as http:
        try:
            plan = await gemini_json(http, THEME_SYSTEM, q or ("Find images with the theme these share." if len(imgs) > 1 else "Find images that look like this."), imgs)
        except Exception as e:
            note = str(e)[:160]
            plan = {"description": q, "queries": [q] if q else []}
        queries = [str(x)[:120] for x in (plan.get("queries") or [])][:5] or ([q] if q else [])
        tasks = [asyncio.to_thread(ddgs_images, x, 30) for x in queries[:4]]
        yandex_task = serp_get(http, {"engine": "yandex_images", "text": queries[0]}) if SERP_KEY and queries else None
        got = await asyncio.gather(*tasks, *([yandex_task] if yandex_task else []), return_exceptions=True)
    pool = []
    for g in got[:len(tasks)]:
        if not isinstance(g, Exception):
            pool += g
    if yandex_task and not isinstance(got[-1], Exception):
        for x in (got[-1].get("images_results") or [])[:30]:
            pool.append({"title": str(x.get("title", ""))[:160], "image": https(x.get("original")), "thumb": https(x.get("thumbnail")),
                         "link": https(x.get("link")), "source": "Yandex", "query": queries[0]})
    if not queries and imgs:   # AI unavailable: fall back to Yandex/Bing look-alikes of each image
        found = await asyncio.gather(*(run(k, parse_image(d)[0], {}) for d in imgs[:2] for k in ("yandex", "bing")))
        for _, res in found:
            for r in (res.get("similar") or []) + (res.get("exact") or []):
                pool.append({"title": r["title"], "image": "", "thumb": r["thumb"], "link": r["link"], "source": r["source"], "query": ""})
    seen, score = {}, {}
    for rank, r in enumerate(pool):
        k = r["image"] or r["link"]
        if not k or not (r["thumb"] or r["image"]):
            continue
        score[k] = score.get(k, 0) + 1 + 1 / (rank + 1)
        seen.setdefault(k, r)
    best = sorted(seen, key=lambda k: -score[k])[:80]
    ordered = [seen[k] for k in best]
    judged = await ai_rank(ordered, (str(plan.get("description", "")) + " " + q).strip(), imgs[0] if imgs else "")
    if judged:
        keep = {r["image"] or r["link"] for r in judged}
        ordered = judged + [r for r in ordered if (r["image"] or r["link"]) not in keep]
    return {"judged": bool(judged), "description": str(plan.get("description", "") or ("Look-alike images (AI was busy: " + note + ")" if note else ""))[:300],
            "queries": queries, "results": ordered}


X_DOMAINS = ("x.com", "twitter.com", "twimg.com", "sotwe.com", "xcancel.com", "nitter")


@app.post("/x")
async def x_search(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "x", 20):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    imgs, bad_img = body_images(body)
    q = str(body.get("q", "")).strip()[:400]
    if bad_img:
        return JSONResponse({"error": "An image is too big or the wrong type"}, 400)
    if not imgs and not q:
        return JSONResponse({"error": "Type a username, words from a post, or add an image"}, 400)

    # reverse-image checks start at once, in parallel with the AI step
    img_jobs = [asyncio.create_task(run(k, parse_image(d)[0], {})) for d in imgs[:3] for k in ("yandex", "bing")]
    plan = {}
    if GEMINI_KEY or OPENROUTER_KEY or GROQ_KEY:
        try:
            async with httpx.AsyncClient(timeout=20) as http:
                plan = await asyncio.wait_for(gemini_json(http, X_SYSTEM, q or "Find these on X.", imgs), 20)
        except Exception:
            plan = {}
    queries = [str(x)[:120] for x in (plan.get("queries") or [])][:3] or ([q] if q else [])
    handles = [str(h).strip()[:40] for h in (plan.get("handles") or [])][:3]
    if q.startswith("@"):
        handles.insert(0, q.split()[0])
    handles = list(dict.fromkeys(h if h.startswith("@") else "@" + h for h in handles if h.strip("@")))
    quotes = ['"' + str(t)[:80] + '"' for t in (plan.get("quotes") or [])][:2]
    searchq = (queries + quotes + handles)[:5]
    text_jobs = [asyncio.to_thread(xcancel_search, x, 20) for x in searchq[:2]]
    text_jobs += [asyncio.to_thread(ddgs_text, f"site:x.com {x}", 8) for x in searchq[:4]]
    text_jobs += [asyncio.to_thread(ddgs_text, f"site:sotwe.com {x}", 8) for x in searchq[:2]]
    text_jobs += [asyncio.to_thread(ddgs_images, f"site:x.com {searchq[0]}", 15)] if searchq else []
    done, pending = await asyncio.wait([asyncio.ensure_future(j) for j in text_jobs] + img_jobs, timeout=30)
    for p in pending:
        p.cancel()
    posts, sotwe, pics, seen = [], [], [], set()
    for t in done:
        try:
            res = t.result()
        except Exception:
            continue
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], list):   # xcancel (posts, pictures)
            for r in res[0]:
                if r["link"] not in seen:
                    seen.add(r["link"]); posts.append(r)
            for r in res[1]:
                pics.append(r)
            continue
        if isinstance(res, tuple):   # image engine result
            for r in (res[1].get("exact") or []) + (res[1].get("similar") or []):
                if any(d in r["link"] for d in X_DOMAINS) and r["link"] not in seen:
                    seen.add(r["link"]); pics.append(r)
            continue
        for r in res:
            if r["link"] in seen or not any(d in r["link"] for d in X_DOMAINS):
                continue
            seen.add(r["link"])
            if "image" in r:
                pics.append(r)
            elif "sotwe.com" in r["link"]:
                sotwe.append(r)
            else:
                posts.append(r)
    profiles = [{"handle": h, "x": "https://x.com/" + h.lstrip("@"), "sotwe": "https://www.sotwe.com/" + h.lstrip("@"),
                 "xcancel": "https://xcancel.com/" + h.lstrip("@")} for h in handles]
    return {"queries": searchq, "posts": posts[:30], "sotwe": sotwe[:20], "images": pics[:40], "profiles": profiles,
            "partial": bool(pending)}


# ---------- My sites: fetch the user's own search pages and pull out image results ----------
import ipaddress, socket
from urllib.parse import urljoin, urlparse
from lxml import html as lxml_html

BAD_IMG = re.compile(r"(logo|icon|sprite|avatar|favicon|blank|pixel|spinner|badge|emoji|\.svg)", re.I)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}


def public_host(url: str) -> bool:
    """Block localhost and private networks so the server can't be used to reach internal addresses (SSRF)."""
    try:
        p = urlparse(url)
        if p.scheme not in ("https", "http") or not p.hostname:
            return False
        for info in socket.getaddrinfo(p.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except Exception:
        return False


NEXT_WORDS = re.compile(r"^\s*(next|next page|more|load more|older|›|»|>|→|volgende|weiter|suivant|siguiente)\s*$", re.I)


def next_page(text, base):
    try:
        doc = lxml_html.fromstring(text)
    except Exception:
        return ""
    for a_el in doc.iter("a"):
        href = a_el.get("href") or ""
        if not href or href.startswith("#") or href.startswith("javascript"):
            continue
        rel = (a_el.get("rel") or "").lower(); cls = (a_el.get("class") or "").lower(); lab = (a_el.get("aria-label") or "").lower()
        if "next" in rel or "next" in cls.split() or "pagination-next" in cls or "next" in lab or NEXT_WORDS.match(a_el.text_content() or ""):
            return urljoin(base, href)
    return ""


async def fetch_site(http, name, url, pages=3):
    """Read the site's results page, and follow its 'next page' link up to `pages` pages."""
    first = await fetch_one_page(http, name, url)
    results, nxt, seen_pages = first["results"], first.get("next", ""), {url}
    while nxt and len(seen_pages) < pages and nxt not in seen_pages and len(results) < 90:
        seen_pages.add(nxt)
        more = await fetch_one_page(http, name, nxt)
        known = {r["thumb"] for r in results}
        results += [r for r in more["results"] if r["thumb"] not in known]
        nxt = more.get("next", "")
    first["results"], first["pages"] = results[:90], len(seen_pages)
    if results:
        first["error"] = ""
    return first


async def fetch_one_page(http, name, url):
    if not public_host(url):
        return {"name": name, "error": "Address not allowed", "results": []}
    try:
        r = await http.get(url, headers=UA, follow_redirects=True)
        if not public_host(str(r.url)):
            return {"name": name, "error": "Redirected to an address that is not allowed", "results": []}
        if r.status_code >= 400:
            return {"name": name, "error": f"The site answered {r.status_code} (it may block automated visits)", "results": []}
        text = r.text[:3_000_000]
    except Exception as e:
        return {"name": name, "error": type(e).__name__, "results": []}
    res = parse_results(name, text, str(r.url))
    res["next"] = next_page(text, str(r.url))
    if not res["results"] and FIRECRAWL_KEY:   # page builds its results with JavaScript: let Firecrawl render it
        rendered = await firecrawl_render(url)
        if rendered:
            res = parse_results(name, rendered, url)
            res["next"] = next_page(rendered, url)
            if res["results"]:
                res["error"] = ""
    return res


async def firecrawl_render(url):
    try:
        async with httpx.AsyncClient(timeout=60) as fc:
            r = await fc.post("https://api.firecrawl.dev/v2/scrape", headers={"Authorization": "Bearer " + FIRECRAWL_KEY},
                              json={"url": url, "formats": ["rawHtml"], "waitFor": 2500, "onlyMainContent": False})
        d = (r.json() or {}).get("data") or {}
        return d.get("rawHtml") or d.get("html") or ""
    except Exception as e:
        DIAG["firecrawl_scrape"] = str(e)[:150]
        return ""


def parse_results(name, text, base):
    try:
        doc = lxml_html.fromstring(text)
    except Exception:
        return {"name": name, "error": "Could not read the page", "results": []}
    out, seen = [], set()
    for img in doc.iter("img"):
        src = img.get("src") or img.get("data-src") or img.get("data-original") or (img.get("srcset") or "").split(" ")[0]
        if not src or src.startswith("data:") or BAD_IMG.search(src):
            continue
        try:
            w = int(img.get("width") or 0); h = int(img.get("height") or 0)
        except ValueError:
            w = h = 0
        if (w and w < 60) or (h and h < 60):
            continue
        thumb = urljoin(base, src)
        a_el = next((p for p in img.iterancestors("a")), None)
        link = urljoin(base, a_el.get("href")) if a_el is not None and a_el.get("href") else thumb
        if thumb in seen or not thumb.startswith("http"):
            continue
        seen.add(thumb)
        title = (img.get("alt") or img.get("title") or (a_el.text_content().strip() if a_el is not None else ""))[:140]
        out.append({"title": title, "thumb": https(thumb) or thumb, "link": link, "source": name})
        if len(out) >= 40:
            break
    return {"name": name, "results": out, "error": "" if out else "No images found (the site may load results with JavaScript)"}


def find_upload_form(text, base):
    """Find a normal HTML form with a file field (the site's own image search)."""
    try:
        doc = lxml_html.fromstring(text)
    except Exception:
        return None
    for form in doc.iter("form"):
        f = next((i for i in form.iter("input") if (i.get("type") or "").lower() == "file" and i.get("name")), None)
        if f is None:
            continue
        action = urljoin(base, form.get("action") or base)
        hidden = {i.get("name"): i.get("value") or "" for i in form.iter("input")
                  if i.get("name") and (i.get("type") or "text").lower() in ("hidden",)}
        return {"action": action, "field": f.get("name"), "method": (form.get("method") or "post").lower(), "hidden": hidden}
    return None


async def upload_site(http, name, up, data_url):
    img, ctype = parse_image(data_url)
    if img is None:
        return {"name": name, "results": [], "error": "Add an image to search this site"}
    action = str(up.get("action", ""))
    if not public_host(action):
        return {"name": name, "results": [], "error": "Address not allowed"}
    try:
        r = await http.post(action, headers=UA, follow_redirects=True,
                            data={str(k)[:60]: str(v)[:500] for k, v in (up.get("hidden") or {}).items()},
                            files={str(up.get("field"))[:60]: ("image." + ctype.split("/")[1], img, ctype)})
        if not public_host(str(r.url)):
            return {"name": name, "results": [], "error": "Redirected to an address that is not allowed"}
        if r.status_code >= 400:
            return {"name": name, "results": [], "error": f"The site answered {r.status_code} (it may block automated uploads)"}
    except Exception as e:
        return {"name": name, "results": [], "error": type(e).__name__}
    res = parse_results(name, r.text[:3_000_000], str(r.url))
    res["page"] = str(r.url) if str(r.url) != action else ""
    return res


@app.post("/mysites")
async def my_sites(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "mysites", 40):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    raw_sites = (body.get("sites") or [])[:8]
    if not raw_sites:
        return JSONResponse({"error": "No sites to search"}, 400)
    want_q = str(body.get("q", "")).strip()[:200]

    async def via_site(name, domain):
        """For sites whose address never changes: search that site through Bing and DuckDuckGo instead."""
        domain = re.sub(r"[^a-z0-9.-]", "", domain.lower())[:100]
        if not domain or not want_q:
            return {"name": name, "results": [], "error": "Type words to search this site"}
        pics = await asyncio.to_thread(ddgs_images, f"site:{domain} {want_q}", 30)
        res = [{"title": p["title"], "thumb": p["thumb"] or p["image"], "link": p["link"] or p["image"], "source": name + " via " + p.get("engine", "search")} for p in pics]
        return {"name": name, "results": res[:30], "error": "" if res else "Bing and DuckDuckGo have no indexed images from this site for these words"}

    ref_img = str(body.get("ref") or "")

    async def special(name, kind):
        hosts = XHOSTS if kind == "x" else ("reddit.com", "redd.it")
        site = "x.com" if kind == "x" else "reddit.com"
        res = []
        if ref_img and parse_image(ref_img)[0] is not None:
            _, r = await run("x" if kind == "x" else "reddit", parse_image(ref_img)[0], {})
            res += [{**x, "source": name} for x in (r.get("exact") or []) + (r.get("similar") or [])]
        if want_q and kind == "reddit":
            media, _ = await asyncio.to_thread(reddit_media, want_q, 50)
            res += [{"title": m["title"], "thumb": m["thumb"], "link": m["link"], "source": name + " · " + m["sub"]} for m in media]
        if want_q and not (kind == "reddit" and res):
            pics = await asyncio.to_thread(ddgs_images, f"site:{site} {want_q}", 30)
            res += [{"title": p["title"], "thumb": p["thumb"] or p["image"], "link": p["link"], "source": name + " via " + p.get("engine", "search"),
                     "sotwe": sotwe_of(p["link"]) if kind == "x" else ""} for p in pics if any(h in p["link"] + p["image"] for h in hosts)]
            if kind == "x":
                for t in await asyncio.to_thread(ddgs_text, f"site:sotwe.com {want_q}", 10):
                    res.append({"title": t["title"], "thumb": "", "link": t["link"], "source": name + " (Sotwe page)"})
        return {"name": name, "results": res[:60], "error": "" if res else "Nothing found"}

    def job(http, s):
        name = str(s.get("name", ""))[:60] or "Site"
        if s.get("special") in ("x", "reddit"):
            return special(name, s["special"])
        if s.get("upload"):
            return upload_site(http, name, s["upload"], ref_img)
        if s.get("via"):
            return via_site(name, str(s.get("via", "")))
        return fetch_site(http, name, str(s.get("url", ""))[:2000])

    async with httpx.AsyncClient(timeout=20, limits=httpx.Limits(max_connections=8)) as http:
        per = await asyncio.gather(*(job(http, s) for s in raw_sites))
    # candidates: take turns between sites so every site is represented
    best, i = [], 0
    while len(best) < 40 and any(i < len(s["results"]) for s in per):
        for s in per:
            if i < len(s["results"]):
                best.append(s["results"][i])
        i += 1
    want = str(body.get("q", "")).strip()[:300]
    ref = str(body.get("ref") or "")
    ref = ref if parse_image(ref)[0] is not None else ""
    judged = await ai_rank(best, want, ref)
    return {"best": (judged or best)[:30], "judged": bool(judged), "sites": per}


# ---------- AI judging: Gemini looks at the result pictures and ranks them by how well they fit ----------
RANK_SYSTEM = """You rank image search results by how well they match what the user wants.
You get the user's search words or theme, sometimes a reference image (the first image, labelled REFERENCE), then numbered candidate images.
Judge subject, scene, style, mood and colours. Ignore watermarks and site logos. Never identify real people; judge only visual fit.
Reply ONLY JSON: {"ranking":[{"i":<candidate number>,"score":<0-100>}]} listing only candidates with score 40 or more, best first."""


async def thumb_data(http, url):
    try:
        if not url or not public_host(url):
            return None
        r = await http.get(url, headers=UA, follow_redirects=True)
        ct = r.headers.get("content-type", "").split(";")[0]
        if r.status_code != 200 or ct not in ("image/jpeg", "image/png", "image/webp") or len(r.content) > 400_000:
            return None
        return f"data:{ct};base64," + base64.b64encode(r.content).decode()
    except Exception:
        return None


async def ai_rank(items, want: str, ref_data_url: str = "", limit: int = 24):
    """Return items re-ordered by Gemini's judgement (with 'score'), or None if the AI can't help."""
    if not (GEMINI_KEY or OPENROUTER_KEY) or not items or not (want or ref_data_url):
        return None
    cands = items[:limit]
    async with httpx.AsyncClient(timeout=10, limits=httpx.Limits(max_connections=12)) as http:
        thumbs = await asyncio.gather(*(thumb_data(http, c.get("thumb") or c.get("image")) for c in cands))
    usable = [(i, t) for i, t in enumerate(thumbs) if t]
    if len(usable) < 2:
        return None
    content = [{"type": "text", "text": "What the user wants: " + (want or "images like the reference image")}]
    if ref_data_url:
        content += [{"type": "text", "text": "REFERENCE"}, {"type": "image_url", "image_url": {"url": ref_data_url}}]
    for n, (i, t) in enumerate(usable, 1):
        content += [{"type": "text", "text": f"Candidate {n}"}, {"type": "image_url", "image_url": {"url": t}}]
    try:
        async with httpx.AsyncClient(timeout=40) as http:
            text = await gemini_raw(http, RANK_SYSTEM, content, 500)
        m = re.search(r"\{[\s\S]*\}", text)
        ranking = (json.loads(m.group(0)) if m else {}).get("ranking") or []
    except Exception:
        return None
    ranked, used = [], set()
    for r in ranking:
        try:
            n, score = int(r.get("i")), int(r.get("score", 0))
        except Exception:
            continue
        if 1 <= n <= len(usable) and n not in used:
            used.add(n)
            ranked.append({**cands[usable[n - 1][0]], "score": max(0, min(100, score))})
    return ranked or None


# ---------- Videos: video results (YouTube, Vimeo, Dailymotion and more) for any search ----------
def youtube_fallback(q, n=12):
    """If the video search is blocked, find YouTube links with a normal web search and build video cards."""
    out, seen = [], set()
    for r in ddgs_text(f"site:youtube.com {q}", n) + ddgs_text(f"{q} video", n):
        m = re.search(r"(?:youtube\.com/(?:watch\?v=|shorts/)|youtu\.be/)([A-Za-z0-9_-]{11})", r["link"])
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append({"title": re.sub(r"\s*-\s*YouTube$", "", r["title"])[:160], "link": "https://www.youtube.com/watch?v=" + m.group(1),
                        "thumb": f"https://i.ytimg.com/vi/{m.group(1)}/hqdefault.jpg", "duration": "", "publisher": "YouTube", "published": "", "query": q})
    return out[:n]


def youtube_direct(q, n=12):
    """Read YouTube's own search results page (video ids and titles are in the page itself)."""
    try:
        r = httpx.get("https://www.youtube.com/results", params={"search_query": q, "hl": "en"},
                      headers={**UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=12, follow_redirects=True)
        out, seen = [], set()
        for m in re.finditer(r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})".{0,1500}?"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"', r.text):
            vid, title = m.group(1), m.group(2)
            if vid in seen:
                continue
            seen.add(vid)
            chunk = r.text[m.start():m.start() + 4000]
            dur = re.search(r'"lengthText":\{.{0,400}?"simpleText":"([0-9:]+)"', chunk)
            ch = re.search(r'"ownerText":\{"runs":\[\{"text":"((?:[^"\\]|\\.)*)"', chunk)
            pub = re.search(r'"publishedTimeText":\{"simpleText":"([^"]+)"', chunk)
            out.append({"title": json.loads('"' + title + '"')[:160], "link": "https://www.youtube.com/watch?v=" + vid,
                        "thumb": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", "duration": dur.group(1) if dur else "",
                        "publisher": json.loads('"' + ch.group(1) + '"')[:60] if ch else "YouTube", "published": pub.group(1) if pub else "", "query": q})
            if len(out) >= n:
                break
        if not out:
            DIAG["youtube"] = f"no videos parsed (status {r.status_code})"
        return out
    except Exception as e:
        DIAG["youtube"] = (type(e).__name__ + ": " + str(e))[:150]
        return []


def bing_videos(q, n=12):
    """Bing's own video search: covers many sites (YouTube, Vimeo, Dailymotion, TikTok, news and more)."""
    try:
        r = httpx.get("https://www.bing.com/videos/search", params={"q": q, "adlt": "off"}, headers=UA, timeout=12, follow_redirects=True)
        out = []
        for m in re.finditer(r'vrhm="([^"]+)"', r.text):
            try:
                d = json.loads(m.group(1).replace("&quot;", '"').replace("&amp;", "&"))
            except Exception:
                continue
            link = https(d.get("murl") or d.get("pgurl"))
            if not link:
                continue
            thumb = "https://tse1.mm.bing.net/th?id=" + d["thid"] if d.get("thid") else ""
            host = urlparse(link).hostname or ""
            out.append({"title": str(d.get("vt", ""))[:160], "link": link, "thumb": thumb, "duration": str(d.get("du", ""))[:12],
                        "publisher": host.replace("www.", ""), "published": "", "query": q, "from": "Bing Video"})
            if len(out) >= n:
                break
        if not out:
            DIAG["bing_videos"] = f"no videos parsed (status {r.status_code})"
        return out
    except Exception as e:
        DIAG["bing_videos"] = (type(e).__name__ + ": " + str(e))[:150]
        return []


def dailymotion_videos(q, n=8):
    """Dailymotion's official public API (no key needed)."""
    try:
        r = httpx.get("https://api.dailymotion.com/videos", params={"search": q, "limit": n, "fields": "title,url,thumbnail_360_url,duration,owner.screenname,created_time"}, timeout=12)
        out = []
        for v in r.json().get("list", []):
            s = int(v.get("duration") or 0)
            out.append({"title": str(v.get("title", ""))[:160], "link": https(v.get("url")), "thumb": https(v.get("thumbnail_360_url")),
                        "duration": f"{s // 60}:{s % 60:02d}" if s else "", "publisher": "Dailymotion · " + str(v.get("owner.screenname", ""))[:40],
                        "published": time.strftime("%Y-%m-%d", time.gmtime(v["created_time"])) if v.get("created_time") else "", "query": q, "from": "Dailymotion"})
        return [o for o in out if o["link"]]
    except Exception as e:
        DIAG["dailymotion"] = (type(e).__name__ + ": " + str(e))[:150]
        return []


def ddgs_videos(q, n=12):
    """Videos from several places at once, mixed so no single site dominates."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        jobs = [ex.submit(f, q, n) for f in (ddgs_videos_raw, bing_videos, youtube_direct, dailymotion_videos)]
        lists = [j.result() for j in jobs]
    lists[0] = [{**v, "from": v.get("from", "DuckDuckGo")} for v in lists[0]]
    lists[2] = [{**v, "from": "YouTube"} for v in lists[2]]
    out, seen = [], set()
    for i in range(n):
        for L in lists:
            if i < len(L) and L[i]["link"] not in seen:
                seen.add(L[i]["link"]); out.append(L[i])
    return out or youtube_fallback(q, n)


def ddgs_videos_raw(q, n=12):
    try:
        out = []
        for r in DDGS(timeout=8).videos(q, safesearch="off", max_results=n):
            imgs = r.get("images") or {}
            out.append({"title": str(r.get("title", ""))[:160], "link": https(r.get("content")),
                        "thumb": https(imgs.get("medium") or imgs.get("large") or imgs.get("small")),
                        "duration": str(r.get("duration", ""))[:12], "publisher": str(r.get("publisher") or r.get("uploader") or "")[:60],
                        "published": str(r.get("published", ""))[:10], "query": q})
        return [o for o in out if o["link"]]
    except Exception as e:
        DIAG["videos_ddg"] = (type(e).__name__ + ": " + str(e))[:150]
        return []


async def videos_for(queries, per=12, total=30):
    got = await asyncio.gather(*(asyncio.to_thread(ddgs_videos, q, per) for q in [q for q in queries if q][:3]))
    seen, out = set(), []
    for i in range(per):                       # take turns between queries
        for g in got:
            if i < len(g) and g[i]["link"] not in seen:
                seen.add(g[i]["link"]); out.append(g[i])
    return out[:total]


@app.post("/videos")
async def videos(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "videos", 60):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    qs = [str(x).strip()[:120] for x in ([body.get("q")] + list(body.get("queries") or [])) if x and str(x).strip()][:3]
    if not qs:
        return JSONResponse({"error": "Nothing to search"}, 400)
    return {"videos": await videos_for(qs)}


# ---------- Thumbnail relay for Incognito: the result site sees your server, not you ----------
@app.get("/thumb")
async def thumb(u: str, req: Request):
    if limited(client_ip(req), "thumb", 1500):
        return Response(status_code=429)
    if not u.startswith("https://") or len(u) > 2000 or not public_host(u):
        return Response(status_code=400)
    try:
        host = urlparse(u).hostname or ""
        hdr = ({**UA, "Referer": "https://image.baidu.com/"} if ("baidu" in host or "bdimg" in host or "bdstatic" in host)
               else {**UA, "Referer": "https://www.reddit.com/"} if ("redd.it" in host or "reddit" in host) else UA)
        async with httpx.AsyncClient(timeout=10) as http:
            r = await http.get(u, headers=hdr, follow_redirects=True)
            if r.status_code != 200 and u.startswith("https://"):   # some hosts only answer on http
                r = await http.get("http://" + u[8:], headers=hdr, follow_redirects=True)
        ct = r.headers.get("content-type", "").split(";")[0]
        if r.status_code != 200 or not ct.startswith("image/") or ct == "image/svg+xml" or len(r.content) > 600_000:
            return Response(status_code=404)
        return Response(r.content, media_type=ct, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    except Exception:
        return Response(status_code=404)


# ---------- Reddit: posts and pictures from Reddit for any search ----------
REDDIT_ID = os.environ.get("REDDIT_CLIENT_ID", "")
REDDIT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET", "")
_reddit_token = {"v": "", "exp": 0}


def reddit_token():
    if not (REDDIT_ID and REDDIT_SECRET):
        return ""
    if _reddit_token["v"] and _reddit_token["exp"] > time.time() + 60:
        return _reddit_token["v"]
    try:
        r = httpx.post("https://www.reddit.com/api/v1/access_token", auth=(REDDIT_ID, REDDIT_SECRET),
                       data={"grant_type": "client_credentials"}, headers={"User-Agent": "ReverseSearchHub/1.0"}, timeout=15)
        d = r.json()
        _reddit_token.update(v=d.get("access_token", ""), exp=time.time() + int(d.get("expires_in", 3600)))
        return _reddit_token["v"]
    except Exception as e:
        DIAG["reddit_api"] = str(e)[:150]
        return ""


def reddit_media(q, n=50):
    """Reddit's own search through its official API: returns picture, gallery and video posts (like Reddit's Media tab)."""
    tok = reddit_token()
    if not tok:
        return [], []
    try:
        r = httpx.get("https://oauth.reddit.com/search", params={"q": q, "limit": n, "raw_json": 1, "include_over_18": "on", "sort": "relevance", "type": "link"},
                      headers={"Authorization": "Bearer " + tok, "User-Agent": "ReverseSearchHub/1.0"}, timeout=15)
        posts = [c.get("data", {}) for c in (r.json().get("data", {}).get("children") or [])]
    except Exception as e:
        DIAG["reddit_api"] = str(e)[:150]
        return [], []
    media, text = [], []
    for p in posts:
        link = "https://www.reddit.com" + str(p.get("permalink", ""))
        prev = ((p.get("preview") or {}).get("images") or [{}])[0]
        res = prev.get("resolutions") or []
        thumb = (res[min(2, len(res) - 1)]["url"] if res else (prev.get("source") or {}).get("url", "")) or ""
        if not thumb and p.get("is_gallery"):
            meta = list((p.get("media_metadata") or {}).values())
            thumb = ((meta[0].get("p") or [{}])[-1].get("u", "")) if meta else ""
        item = {"title": str(p.get("title", ""))[:160], "link": link, "sub": "r/" + str(p.get("subreddit", "")),
                "text": str(p.get("selftext", ""))[:200], "image": https(thumb), "thumb": https(thumb),
                "video": bool(p.get("is_video")), "source": "r/" + str(p.get("subreddit", ""))}
        (media if item["thumb"] else text).append(item)
    return media, text

def reddit_posts(q, n=8):
    out = []
    for r in ddgs_text(f"site:reddit.com {q}", n):
        m = re.search(r"reddit\.com/r/([^/]+)/", r["link"])
        if m and "/comments/" in r["link"]:
            out.append({**r, "sub": "r/" + m.group(1), "query": q})
    return out


@app.post("/reddit")
async def reddit(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "reddit", 60):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    qs = [str(x).strip()[:120] for x in ([body.get("q")] + list(body.get("queries") or [])) if x and str(x).strip()][:3]
    if not qs:
        return JSONResponse({"error": "Nothing to search"}, 400)
    media, rtext = await asyncio.to_thread(reddit_media, qs[0], 50)
    if media or rtext:   # Reddit's own search worked
        return {"posts": rtext[:20], "images": media[:40], "source": "Reddit search"}
    texts = await asyncio.gather(*(asyncio.to_thread(reddit_posts, q, 8) for q in qs))
    pics = await asyncio.to_thread(ddgs_images, f"site:reddit.com {qs[0]}", 20)
    seen, posts = set(), []
    for i in range(8):                       # take turns between searches
        for t in texts:
            if i < len(t) and t[i]["link"] not in seen:
                seen.add(t[i]["link"]); posts.append(t[i])
    pics = [p for p in pics if "redd" in (p["link"] + p["image"])][:20]
    return {"posts": posts[:20], "images": pics, "source": "search engines"}


# ---------- AI image reader: Gemini describes the image and reads its text ----------
READ_SYSTEM = """Describe the image for someone trying to find where it comes from.
Read ALL visible text exactly (captions, usernames/@handles, watermarks, signs, subtitles, UI of the app it was screenshotted from).
Name famous places, products, games, shows, logos or artworks if you recognise them. Never name or guess who a real person is; describe people generically.
Reply ONLY JSON: {"caption":"2-3 sentence description","text":"all visible text, or empty","handles":["@..."],"queries":["4-6 search queries to find this image or its source"]}"""


@app.post("/read")
async def read_image_ai(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "read", 40):
        return JSONResponse({"error": "Too many reads. Try again in an hour."}, 429)
    body, img, ctype = await read_image(req)
    if img is None:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP image under 5 MB"}, 400)
    try:
        async with httpx.AsyncClient(timeout=45) as http:
            d = await gemini_json(http, READ_SYSTEM, "Read this image.", [str(body.get("image"))])
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, 502)
    lst = lambda v: [str(s)[:150] for s in (v if isinstance(v, list) else [])][:8]
    return {"caption": str(d.get("caption", ""))[:800], "text": str(d.get("text", ""))[:1500],
            "handles": lst(d.get("handles")), "queries": lst(d.get("queries"))}


PROBES = ["/search?q={q}", "/search/{q}", "/?s={q}", "/search?query={q}", "/explore?q={q}", "/search?search={q}",
          "/search?term={q}", "/tags/{q}", "/tag/{q}", "/?q={q}", "/search/?q={q}", "/images?q={q}"]


@app.post("/probe")
async def probe(req: Request):
    """Try common search addresses on a site; return the first that gives a real results page with pictures."""
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "probe", 30):
        return JSONResponse({"error": "Too many tries. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    base = str(body.get("url", ""))[:500]
    p = urlparse(base)
    if p.scheme not in ("http", "https") or not p.hostname or not public_host(base):
        return JSONResponse({"error": "Address not allowed"}, 400)
    root = f"{p.scheme}://{p.netloc}"
    upload = None
    async with httpx.AsyncClient(timeout=10) as http:
        try:
            page = await http.get(base, headers=UA, follow_redirects=True)
            if public_host(str(page.url)):
                upload = find_upload_form(page.text[:3_000_000], str(page.url))
        except Exception:
            upload = None
    async with httpx.AsyncClient(timeout=10, limits=httpx.Limits(max_connections=6)) as http:
        async def try_one(path):
            url = root + path.format(q="cats")
            r = await fetch_site(http, "probe", url)
            return path, url, len(r["results"])
        got = await asyncio.gather(*(try_one(x) for x in PROBES), return_exceptions=True)
    good = [g for g in got if not isinstance(g, Exception) and g[2] >= 4]
    out = {"found": bool(good), "upload": upload}
    if good:
        path, url, n = max(good, key=lambda g: g[2])
        out.update(template=root + path.format(q="{q}"), images=n)
    return out
