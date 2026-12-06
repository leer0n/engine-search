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
from collections import Counter, defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from ddgs import DDGS
from PicImageSearch import (AnimeTrace, Ascii2D, Lenso, BaiDu, Bing, Copyseeker, GoogleLens, Iqdb,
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
EXA_KEY = os.environ.get("EXA_API_KEY", "")
TAVILY_KEY = os.environ.get("TAVILY_API_KEY", "")
JINA_KEY = os.environ.get("JINA_API_KEY", "")
SEARCHAPI_KEY = os.environ.get("SEARCHAPI_KEY", "")
LANGSEARCH_KEY = os.environ.get("LANGSEARCH_API_KEY", "")
CRAWL4AI_KEY = os.environ.get("CRAWL4AI_API_KEY", "")
SCRAPINGBEE_KEY = os.environ.get("SCRAPINGBEE_API_KEY", "")
ALTERLAB_KEY = os.environ.get("ALTERLAB_API_KEY", "")
BRIGHTDATA_KEY = os.environ.get("BRIGHTDATA_API_KEY", "")
BRIGHTDATA_ZONE = os.environ.get("BRIGHTDATA_ZONE", "web_unlocker1")
NINJA_KEY = os.environ.get("OPENWEBNINJA_API_KEY", "")
GELBOORU_KEY = os.environ.get("GELBOORU_API_KEY", "")
GELBOORU_USER = os.environ.get("GELBOORU_USER_ID", "")
RULE34_KEY = os.environ.get("RULE34_API_KEY", "")
RULE34_USER = os.environ.get("RULE34_USER_ID", "")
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


import contextvars as _cv
MAXN = _cv.ContextVar("maxn", default=24)   # results kept per engine section (more in Advanced mode)
ADV = _cv.ContextVar("adv", default={})

# words that mean minors: NSFW extras are refused for these, and booru posts with these tags are dropped
MINOR_WORDS = ("loli", "lolicon", "shota", "shotacon", "child", "children", "kid", "kids", "minor", "underage", "preteen", "teen", "teens",
               "young", "toddler", "baby", "cub", "schoolgirl", "schoolboy", "jailbait", "little_girl", "little_boy", "aged_down", "petite_child")
MINOR_RE = re.compile(r"\b(" + "|".join(MINOR_WORDS) + r")\b|\b(1[0-7]|[1-9])\s*(yo|y/o|years?\s*old)\b", re.I)


BOARD_NAMES = ("danbooru", "e621", "gelbooru", "rule34", "yandere", "konachan")


def adv_of(body):
    """Advanced mode options. Normal searches send nothing here and work exactly as before."""
    d = body.get("adv") if isinstance(body.get("adv"), dict) else {}
    s = lambda k, n=120: re.sub(r"[\r\n\"]", " ", str(d.get(k) or "")).strip()[:n]
    adv = {"on": bool(d.get("on")), "more": bool(d.get("more")), "best": bool(d.get("best")), "boost": bool(d.get("boost")),
           "nsfw": bool(d.get("nsfw")), "exact": s("exact"), "exclude": s("exclude"), "site": re.sub(r"[^\w.-]", "", s("site", 80))}
    adv["only_boards"] = bool(d.get("only_boards"))   # search the art boards only (no web search)
    adv["tags_mode"] = bool(d.get("tags_mode"))       # the words are exact tags: no AI rewriting
    adv["sort"] = d.get("sort") if d.get("sort") in ("best", "new", "top") else "best"
    adv["media"] = d.get("media") if d.get("media") in ("all", "images", "videos", "gifs") else "all"
    boards = d.get("boards")
    adv["boards"] = [b for b in boards if b in BOARD_NAMES] if isinstance(boards, list) else list(BOARD_NAMES)
    if not adv["on"]:
        adv = {"on": False}
    ADV.set(adv)
    MAXN.set(60 if adv.get("more") else 24)
    return adv


def with_ops(q, adv, site=True):
    """Adds Advanced search words: exact phrase, words to leave out, one site only."""
    if not adv.get("on"):
        return q
    out = q
    if adv.get("exact") and adv["exact"].lower() not in q.lower():
        out += ' "' + adv["exact"] + '"'
    out += "".join(" -" + w for w in adv.get("exclude", "").replace(",", " ").split() if w)
    if site and adv.get("site"):
        out += " site:" + adv["site"]
    return out.strip()


def clean(items, n=None):
    return [i for i in items if i["link"]][:(n or MAXN.get())]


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
    ok = lambda r: not isinstance(r, Exception)
    empty = all((not ok(x)) or not rows(x.raw) for x in (allr, vis, ex))
    if empty and NINJA_KEY and opts.get("url"):
        hits = find_items(await asyncio.to_thread(ninja_get, "reverse-image-search/reverse-image-search", {"url": opts["url"]}, 40) or {})
        res = [item(first_str(h, "title")[:160], https(first_str(h, "link", "url")), https(first_str(h, "image", "thumbnail")), first_str(h, "domain")) for h in hits[:40]]
        res = [r for r in res if r.get("url") or r.get("link")]
        if res:
            return {"page": "", "all": res, "related": [], "exact": [], "similar": res, "note": "Google Lens results via OpenWeb Ninja"}
    if all(isinstance(x, Exception) for x in (allr, vis, ex)):
        raise allr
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
    r = await SauceNAO(client=c, api_key=SAUCENAO_KEY, numres=16 if ADV.get().get("more") else 5).search(file=img)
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

async def lenso(c, img, opts):
    """Lenso: duplicates and similar images, places and related pictures. Its 'people' (face) results are never used."""
    r = await Lenso(client=c).search(file=img)
    return {"exact": rows(r.duplicates, "Lenso"), "similar": rows(list(r.similar) + list(r.related) + list(r.places), "Lenso"), "page": getattr(r, "url", "")}


async def animetrace(c, img, opts):
    """AnimeTrace: names anime and game characters in a picture (drawn characters only)."""
    r = await AnimeTrace(client=c, is_multi=1).search(file=img)
    out = []
    for hit in r.raw[:4]:
        for ch in (getattr(hit, "characters", None) or [])[:3]:
            name, work = getattr(ch, "name", ""), getattr(ch, "work", "")
            if name:
                out.append(item(f"{name} ({work})" if work else name, "https://anilist.co/search/characters?search=" + quote(name), "", work or "AnimeTrace"))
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
        if not media:
            media, _ = await asyncio.to_thread(redlib_search, related[0], 40)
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


NITTERS = [x.strip().rstrip("/") for x in os.environ.get("NITTER_INSTANCES", "https://xcancel.com,https://nitter.poast.org,https://nitter.privacyredirect.com,https://nitter.tiekoetter.com").split(",") if x.strip()]


def xcancel_search(q, n=20):
    """X posts from public Nitter instances' own search (xcancel and others). Any that asks for a browser check is skipped, never forced."""
    doc, base = None, ""
    for inst in NITTERS:
        try:
            r = httpx.get(inst + "/search", params={"f": "tweets", "q": q}, headers=UA, timeout=10, follow_redirects=True)
            if r.status_code == 200 and "timeline-item" in r.text:
                doc, base = lxml_html.fromstring(r.text), inst
                break
            DIAG["nitter_" + inst.split("//")[-1]] = f"status {r.status_code}, no timeline (may require a browser check)"
        except Exception as e:
            DIAG["nitter_" + inst.split("//")[-1]] = (type(e).__name__ + ": " + str(e))[:120]
    if doc is None:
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
                pics.append({"title": body[:120], "link": link, "thumb": base + src if src.startswith("/") else src,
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
           "iqdb": iqdb, "ascii2d": ascii2d, "trace": tracemoe, "copyseeker": copyseeker, "baidu": baidu, "reddit": reddit_engine, "yandexru": yandex_ru, "x": x_engine,
           "lenso": lenso, "animetrace": animetrace}
NAMES = {"x": "X / Sotwe", "reddit": "Reddit", "yandexru": "Yandex RU", "google": "Google Lens", "yandex": "Yandex", "bing": "Bing", "tineye": "TinEye", "sauce": "SauceNAO",
         "iqdb": "IQDB", "ascii2d": "ascii2d", "trace": "trace.moe", "copyseeker": "Copyseeker", "baidu": "Baidu",
         "lenso": "Lenso", "animetrace": "AnimeTrace"}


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


def link_key(u):
    p = urlparse(u or "")
    host = (p.hostname or "").replace("www.", "").replace("m.", "", 1) if p.hostname else ""
    keep = p.query if host.endswith(("youtube.com", "pixiv.net")) or "viewtopic" in p.path or "showthread" in p.path else ""
    return (host + p.path.rstrip("/") + ("?" + keep if keep else "")).lower()


def best_across(results):
    """Pages that several engines found on their own: usually the most reliable matches."""
    seen = {}
    for eng, res in results.items():
        if not isinstance(res, dict):
            continue
        for kind in ("exact", "similar", "results"):
            for r in res.get(kind) or []:
                k = link_key(r.get("link"))
                if not k:
                    continue
                e = seen.setdefault(k, {**r, "engines": [], "exactly": False})
                if eng not in e["engines"]:
                    e["engines"].append(eng)
                e["exactly"] = e["exactly"] or kind == "exact"
                if not e.get("thumb") and r.get("thumb"):
                    e["thumb"] = r["thumb"]
    multi = [v for v in seen.values() if len(v["engines"]) >= 2]
    multi.sort(key=lambda v: (-len(v["engines"]), not v["exactly"], -(v.get("similarity") or 0)))
    return multi[:40]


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
    adv = adv_of(body)
    if adv.get("nsfw") and MINOR_RE.search(words_of(body).replace("_", " ").replace("-", " ")):
        return JSONResponse({"error": "NSFW mode can't be used for anything involving minors."}, 400)
    opts = {"similar": bool(body.get("similar")), "url": url, "country": country_of(body), "q": words_of(body)}
    chosen = [k for k in (body.get("engines") or ENGINES) if k in ENGINES] or list(ENGINES)
    done = await asyncio.gather(*(run(k, img, opts) for k in chosen))
    out = {"image_url": url, "engines": {NAMES[k]: v for k, v in done}}
    if adv.get("best"):
        out["best"] = best_across(out["engines"])
    return out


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
    adv_of(body)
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

ADV_SYSTEM_EXTRA = """
Advanced mode: write 8 queries instead of 5. Mix: the most exact wording, synonyms, the subject in other words, and 2 translations (Russian for Yandex, Japanese for art sites) where they help. Keep each short."""

NSFW_SYSTEM_EXTRA = """
The user is an adult and asked for adult (NSFW) results. Explicit queries about adults or fictional adult characters are allowed: write them plainly.
Write the queries the way adult video sites and art boards title and tag their content (short, plain, using the words those sites use).
Also add "tags": up to 4 booru-style tags (lowercase_with_underscores, most important first) for art sites.
Never write anything involving minors or anyone who looks underage, and nothing non-consensual: if the request involves that, return empty queries and tags."""

BOORU_UA = {"User-Agent": "ReverseSearchHub/1.0 (personal search tool)"}


def board_extras(kind):
    """Sort and GIF options from NSFW mode, written the way each board understands them."""
    adv = ADV.get()
    out = []
    if adv.get("sort") in ("best", "top"):
        out.append({"danbooru": "order:score", "e621": "order:score", "dapi": "sort:score", "moe": "order:score"}[kind])
    if adv.get("media") == "gifs" and kind != "moe":
        out.append("animated")
    return out


def booru_ok(tags_text):
    words = set(re.split(r"[\s]+", (tags_text or "").lower().replace("-", "_")))
    parts = {p for w in words for p in w.split("_")}
    return not any(w in words or w in parts for w in MINOR_WORDS)


def danbooru_search(tags, n=40):
    """Danbooru (anime art): searches by tags; posts tagged with anything about minors are dropped."""
    if not tags:
        return []
    try:
        ex = board_extras("danbooru")
        r = httpx.get("https://danbooru.donmai.us/posts.json", params={"tags": " ".join(tags[:2] + ex), "limit": n}, headers=BOORU_UA, timeout=12)
        if r.status_code != 200 and ex:   # too many tags for a guest: try again with just the search tags
            r = httpx.get("https://danbooru.donmai.us/posts.json", params={"tags": " ".join(tags[:2]), "limit": n}, headers=BOORU_UA, timeout=12)
        out = []
        for p in r.json() if r.status_code == 200 else []:
            if not booru_ok(p.get("tag_string", "")) or not (p.get("preview_file_url") or p.get("large_file_url")):
                continue
            out.append({"title": (p.get("tag_string_character") or p.get("tag_string_copyright") or "Danbooru post")[:160], "image": https(p.get("large_file_url") or p.get("file_url")),
                        "thumb": https(p.get("preview_file_url")), "link": f"https://danbooru.donmai.us/posts/{p.get('id')}", "source": "Danbooru", "engine": "Danbooru",
                        "tags": p.get("tag_string_general", ""), "orig": https(p.get("source")) if str(p.get("source") or "").startswith("http") else ""})
        return out
    except Exception as e:
        DIAG["danbooru"] = str(e)[:150]
        return []


def e621_search(tags, n=40):
    """e621 (furry art): minor-related tags are always excluded in the search and checked again after."""
    if not tags:
        return []
    try:
        q = " ".join(tags[:6] + board_extras("e621")) + " -young -cub -loli -shota -child"
        r = httpx.get("https://e621.net/posts.json", params={"tags": q, "limit": n}, headers=BOORU_UA, timeout=12)
        out = []
        for p in (r.json().get("posts") or []) if r.status_code == 200 else []:
            alltags = " ".join(" ".join(v) for v in (p.get("tags") or {}).values())
            prev = (p.get("preview") or {}).get("url") or (p.get("sample") or {}).get("url")
            if not booru_ok(alltags) or not prev:
                continue
            out.append({"title": " ".join(((p.get("tags") or {}).get("character") or [])[:3]) or "e621 post", "image": https((p.get("sample") or {}).get("url") or prev),
                        "thumb": https(prev), "link": f"https://e621.net/posts/{p.get('id')}", "source": "e621", "engine": "e621",
                        "tags": " ".join((p.get("tags") or {}).get("general") or []),
                        "orig": next((https(s) for s in (p.get("sources") or []) if str(s).startswith("http") and "e621" not in s), "")})
        return out
    except Exception as e:
        DIAG["e621"] = str(e)[:150]
        return []


MINOR_EXCLUDE = " -loli -lolicon -shota -shotacon -child -young -toddler"


def _post_row(engine, site, pid, thumb, image, tags, orig=""):
    return {"orig": https(orig) if str(orig or "").startswith("http") else "","title": " ".join(str(tags or "").split()[:6])[:160] or engine + " post", "image": https(image or thumb), "thumb": https(thumb),
            "link": site.format(id=pid), "source": engine, "engine": engine, "tags": str(tags or "")}


def dapi_search(name, engine, url, site, key, user, tags, n=40):
    """Gelbooru-style boards (Gelbooru, Rule34.xxx): minor tags are excluded in the search and every post is checked again."""
    if not tags or not usable(name):
        return []
    try:
        params = {"page": "dapi", "s": "post", "q": "index", "json": 1, "limit": n, "tags": " ".join(tags[:4] + board_extras("dapi")) + MINOR_EXCLUDE}
        if key and user:
            params.update(api_key=key, user_id=user)
        r = httpx.get(url, params=params, headers=BOORU_UA, timeout=12)
        if not check_status(name, r):
            return []
        d = r.json() if r.text.strip() else []
        posts = d.get("post", []) if isinstance(d, dict) else (d if isinstance(d, list) else [])
        return [_post_row(engine, site, p.get("id"), p.get("preview_url"), p.get("sample_url") or p.get("file_url"), p.get("tags"), p.get("source"))
                for p in posts if isinstance(p, dict) and booru_ok(p.get("tags", "")) and p.get("preview_url")]
    except Exception as e:
        DIAG[name] = str(e)[:150]
        return []


def moebooru_search(name, engine, base, tags, n=40):
    """Yande.re and Konachan: at most 3 tags; minor tags excluded and every post checked again."""
    if not tags or not usable(name):
        return []
    try:
        r = httpx.get(base + "/post.json", params={"tags": " ".join(tags[:3] + board_extras("moe")) + " -loli -shota", "limit": n}, headers=BOORU_UA, timeout=12)
        if not check_status(name, r):
            return []
        return [_post_row(engine, base + "/post/show/{id}", p.get("id"), p.get("preview_url"), p.get("sample_url") or p.get("file_url"), p.get("tags"), p.get("source"))
                for p in (r.json() or []) if isinstance(p, dict) and booru_ok(p.get("tags", "")) and p.get("preview_url")]
    except Exception as e:
        DIAG[name] = str(e)[:150]
        return []


BOARDS = {
    "danbooru": ("Danbooru", lambda t: danbooru_search(t)),
    "e621": ("e621", lambda t: e621_search(t)),
    "gelbooru": ("Gelbooru", lambda t: dapi_search("gelbooru", "Gelbooru", "https://gelbooru.com/index.php", "https://gelbooru.com/index.php?page=post&s=view&id={id}", GELBOORU_KEY, GELBOORU_USER, t)),
    "rule34": ("Rule34.xxx", lambda t: dapi_search("rule34", "Rule34.xxx", "https://api.rule34.xxx/index.php", "https://rule34.xxx/index.php?page=post&s=view&id={id}", RULE34_KEY, RULE34_USER, t)),
    "yandere": ("Yande.re", lambda t: moebooru_search("yandere", "Yande.re", "https://yande.re", t)),
    "konachan": ("Konachan", lambda t: moebooru_search("konachan", "Konachan", "https://konachan.com", t)),
}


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


DOWN = {}   # service -> time it can be tried again (out of credits, rate-limited or broken)


def usable(name):
    return DOWN.get(name, 0) < time.time()


def mark_down(name, why, minutes=10):
    """Skip a service for a while after it fails, so searches don't wait on it again and again."""
    DOWN[name] = time.time() + minutes * 60
    DIAG[name] = (str(why)[:140] + f" (skipped for {minutes} min)")


def check_status(name, r):
    if r.status_code in (401, 402, 403, 429) or r.status_code >= 500:
        mark_down(name, f"status {r.status_code}", 60 if r.status_code in (401, 402) else 10)
        return False
    return r.status_code < 400


def find_items(obj, depth=0):
    """Finds the biggest list of results (dicts with a link) anywhere in a JSON answer, whatever the service calls it."""
    best = []
    if depth > 5:
        return best
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj[:5]) and any(any(k in x for k in ("url", "link", "image", "original", "source_url", "image_url")) for x in obj[:5]):
            best = obj
        for x in obj[:40]:
            sub = find_items(x, depth + 1)
            if len(sub) > len(best):
                best = sub
    elif isinstance(obj, dict):
        for v in obj.values():
            sub = find_items(v, depth + 1)
            if len(sub) > len(best):
                best = sub
    return best


def first_str(d, *keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, dict):
            v = v.get("link") or v.get("url") or ""
        if isinstance(v, str) and v:
            return v
    return ""


def norm_hits(lst, n=10):
    out = []
    for x in lst[:n * 2]:
        link = https(first_str(x, "url", "link", "source_url", "page_url", "source"))
        if link:
            out.append({"title": first_str(x, "title", "name")[:160], "link": link, "text": first_str(x, "snippet", "description", "content", "summary")[:240],
                        "thumb": https(first_str(x, "thumbnail", "thumbnail_url", "image", "image_url"))})
    return out[:n]


def norm_images(lst, q, engine, n=30):
    out = []
    for x in lst[:n * 2]:
        img = https(first_str(x, "original", "image_url", "image", "url", "link"))
        if img:
            out.append({"title": first_str(x, "title", "name")[:160] or q, "image": img, "thumb": https(first_str(x, "thumbnail", "thumbnail_url")) or img,
                        "link": https(first_str(x, "source_url", "page_url", "link", "source", "url")) or img, "source": "", "query": q, "engine": engine})
    return out[:n]


def langsearch_search(q, n=10):
    """LangSearch: free web search API."""
    if not LANGSEARCH_KEY or not usable("langsearch"):
        return []
    try:
        r = httpx.post("https://api.langsearch.com/v1/web-search", headers={"Authorization": "Bearer " + LANGSEARCH_KEY},
                       json={"query": q, "count": min(n, 10), "summary": False, "freshness": "noLimit"}, timeout=20)
        return norm_hits(find_items(r.json()), n) if check_status("langsearch", r) else []
    except Exception as e:
        mark_down("langsearch", e, 5)
        return []


def crawl4ai_search(q, n=10):
    if not CRAWL4AI_KEY or not usable("crawl4ai"):
        return []
    try:
        r = httpx.get("https://gate.crawl4ai.com/search", params={"q": q[:500]}, headers={"Authorization": "Bearer " + CRAWL4AI_KEY}, timeout=25)
        return norm_hits(find_items(r.json()), n) if check_status("crawl4ai", r) else []
    except Exception as e:
        mark_down("crawl4ai", e, 5)
        return []


def ninja_get(path, params, timeout=30):
    """OpenWeb Ninja: real-time Google/Bing search and Google Lens reverse image search."""
    if not NINJA_KEY or not usable("openwebninja"):
        return None
    try:
        r = httpx.get("https://api.openwebninja.com/" + path, params=params, headers={"x-api-key": NINJA_KEY}, timeout=timeout)
        return r.json() if check_status("openwebninja", r) else None
    except Exception as e:
        mark_down("openwebninja", e, 5)
        return None


def scrapingbee_google(q, kind="classic"):
    if not SCRAPINGBEE_KEY or not usable("scrapingbee"):
        return None
    try:
        r = httpx.get("https://app.scrapingbee.com/api/v1/google", params={"api_key": SCRAPINGBEE_KEY, "search": q, "search_type": kind, "nb_results": 20}, timeout=40)
        return r.json() if check_status("scrapingbee", r) else None
    except Exception as e:
        mark_down("scrapingbee", e, 5)
        return None


def render_any(url, wait=2500):
    """Loads a page that builds its content with JavaScript. Tries each service until one gives back the page."""
    steps = [("firecrawl", FIRECRAWL_KEY, lambda: firecrawl_render_sync(url, wait)),
             ("jina", JINA_KEY, lambda: jina_render(url)),
             ("crawl4ai", CRAWL4AI_KEY, lambda: _crawl4ai_render(url)),
             ("scrapingbee", SCRAPINGBEE_KEY, lambda: _bee_render(url, wait)),
             ("alterlab", ALTERLAB_KEY, lambda: _alterlab_render(url)),
             ("brightdata", BRIGHTDATA_KEY, lambda: _brightdata_render(url))]
    for name, key, fn in steps:
        if key and usable(name):
            html = fn() or ""
            if len(html) > 500:
                return html
    return ""


def _crawl4ai_render(url):
    try:
        r = httpx.post("https://gate.crawl4ai.com/scrape", headers={"Authorization": "Bearer " + CRAWL4AI_KEY}, json={"url": url, "format": "html"}, timeout=60)
        return (r.json() or {}).get("html", "") if check_status("crawl4ai", r) else ""
    except Exception as e:
        mark_down("crawl4ai", e, 5)
        return ""


def _bee_render(url, wait):
    try:
        r = httpx.get("https://app.scrapingbee.com/api/v1/", params={"api_key": SCRAPINGBEE_KEY, "url": url, "render_js": "true", "wait": wait}, timeout=70)
        return r.text if check_status("scrapingbee", r) else ""
    except Exception as e:
        mark_down("scrapingbee", e, 5)
        return ""


def _alterlab_render(url):
    try:
        r = httpx.post("https://api.alterlab.io/api/v1/scrape", headers={"X-API-Key": ALTERLAB_KEY}, json={"url": url, "formats": ["html"]}, timeout=70)
        if not check_status("alterlab", r):
            return ""
        d = r.json()
        d = d.get("data", d) if isinstance(d, dict) else {}
        c = d.get("content")
        return d.get("html") or (c.get("html") if isinstance(c, dict) else c) or d.get("text") or ""
    except Exception as e:
        mark_down("alterlab", e, 5)
        return ""


def _brightdata_render(url):
    try:
        r = httpx.post("https://api.brightdata.com/request", headers={"Authorization": "Bearer " + BRIGHTDATA_KEY},
                       json={"zone": BRIGHTDATA_ZONE, "url": url, "format": "raw"}, timeout=70)
        return r.text if check_status("brightdata", r) else ""
    except Exception as e:
        mark_down("brightdata", e, 5)
        return ""


def site_of(q):
    m = re.search(r"site:([\w.-]+)", q)
    return (m.group(1) if m else ""), re.sub(r"site:[\w.-]+(\s+OR\s+site:[\w.-]+)*", "", q).strip()


def exa_search(q, n=10):
    """Exa: AI web search; very good at 'pages like this' and searching inside one site."""
    if not EXA_KEY:
        return []
    dom, words = site_of(q)
    body = {"query": words or q, "numResults": min(n, 25), "type": "auto"}
    if dom:
        body["includeDomains"] = [dom]
    try:
        r = httpx.post("https://api.exa.ai/search", headers={"x-api-key": EXA_KEY}, json=body, timeout=20)
        return [{"title": str(x.get("title") or "")[:160], "link": https(x.get("url")), "text": str(x.get("text") or x.get("summary") or "")[:240],
                 "thumb": https(x.get("image") or "")} for x in (r.json().get("results") or []) if https(x.get("url"))]
    except Exception as e:
        DIAG["exa"] = str(e)[:150]
        return []


def tavily_search(q, n=10, images=False):
    """Tavily: web search for AI apps; can also return images for a query."""
    if not TAVILY_KEY:
        return [], []
    dom, words = site_of(q)
    body = {"query": words or q, "max_results": min(n, 20), "include_images": images, "search_depth": "basic"}
    if dom:
        body["include_domains"] = [dom]
    try:
        r = httpx.post("https://api.tavily.com/search", headers={"Authorization": "Bearer " + TAVILY_KEY}, json=body, timeout=25)
        d = r.json()
        res = [{"title": str(x.get("title") or "")[:160], "link": https(x.get("url")), "text": str(x.get("content") or "")[:240]} for x in (d.get("results") or [])]
        imgs = [(x if isinstance(x, str) else x.get("url", "")) for x in (d.get("images") or [])]
        return [x for x in res if x["link"]], [https(i) for i in imgs if https(i)]
    except Exception as e:
        DIAG["tavily"] = str(e)[:150]
        return [], []


def searchapi_get(params):
    """SearchAPI.io: like SerpApi (Google, Google Lens, Videos, Yandex, Bing), separate free credits."""
    if not SEARCHAPI_KEY:
        return {}
    try:
        r = httpx.get("https://www.searchapi.io/api/v1/search", params={**params, "api_key": SEARCHAPI_KEY}, timeout=30)
        d = r.json()
        if d.get("error"):
            DIAG["searchapi"] = str(d.get("error"))[:150]
            return {}
        return d
    except Exception as e:
        DIAG["searchapi"] = str(e)[:150]
        return {}


def jina_render(url):
    """Jina Reader: loads a page in a browser and returns its HTML (backup for Firecrawl)."""
    if not JINA_KEY:
        return ""
    try:
        r = httpx.get("https://r.jina.ai/" + url, headers={"Authorization": "Bearer " + JINA_KEY, "X-Return-Format": "html"}, timeout=45)
        return r.text if r.status_code == 200 else ""
    except Exception as e:
        DIAG["jina"] = str(e)[:150]
        return ""


def ddgs_images(q, n=30):
    out = []
    for backend in ("duckduckgo",):   # Bing left out of word searches on purpose
        try:
            for r in DDGS(timeout=8).images(q, safesearch="off", max_results=n, backend=backend):
                out.append({"title": str(r.get("title", ""))[:160], "image": https(r.get("image")), "thumb": https(r.get("thumbnail")),
                            "link": https(r.get("url")), "source": str(r.get("source", ""))[:60], "query": q,
                            "engine": "Bing" if backend == "bing" else "DuckDuckGo"})
        except Exception as e:
            DIAG["images_" + backend] = (type(e).__name__ + ": " + str(e))[:150]
            continue
    if not out and TAVILY_KEY:   # free search blocked: Tavily images first
        _, imgs = tavily_search(q, 10, images=True)
        out += [{"title": q, "image": i, "thumb": i, "link": i, "source": "", "query": q, "engine": "Tavily"} for i in imgs]
    if not out:   # then Firecrawl
        for r in firecrawl_search(q, "images", min(n, 20)):
            img = https(r.get("imageUrl") or r.get("image") or r.get("url"))
            out.append({"title": str(r.get("title", ""))[:160], "image": img, "thumb": img,
                        "link": https(r.get("url") or r.get("source")), "source": "", "query": q, "engine": "Firecrawl"})
    if not out and SCRAPINGBEE_KEY:   # then Google Images through ScrapingBee
        out = norm_images(find_items(scrapingbee_google(q, "images") or {}), q, "Google", n)
    if not out and SEARCHAPI_KEY:   # then Google Images through SearchAPI.io
        d = searchapi_get({"engine": "google_images", "q": q, "safe": "off"})
        for r in (d.get("images") or d.get("images_results") or [])[:n]:
            orig = r.get("original") if isinstance(r.get("original"), str) else (r.get("original") or {}).get("link", "")
            src = r.get("source") if isinstance(r.get("source"), str) else (r.get("source") or {}).get("link", "")
            out.append({"title": str(r.get("title", ""))[:160], "image": https(orig), "thumb": https(r.get("thumbnail") or orig), "link": https(src or r.get("link") or orig),
                        "source": "", "query": q, "engine": "Google"})
    if not out:   # last resort: Google Images through SerpApi (1 search)
        d = serp_sync({"engine": "google_images", "q": q, "safe": "off"})
        for r in (d.get("images_results") or [])[:n]:
            out.append({"title": str(r.get("title", ""))[:160], "image": https(r.get("original")), "thumb": https(r.get("thumbnail")),
                        "link": https(r.get("link")), "source": str(r.get("source", ""))[:60], "query": q, "engine": "Google"})
    return out


def ddgs_text(q, n=10):
    out = []
    try:
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("href")), "text": str(r.get("body", ""))[:240]}
               for r in DDGS(timeout=8).text(q, safesearch="off", max_results=n, backend="duckduckgo, brave, mojeek, startpage, yahoo, google, yandex")]
    except Exception as e:
        DIAG["text"] = (type(e).__name__ + ": " + str(e))[:150]
    if not out:   # free search blocked: Exa, then Tavily, then Firecrawl
        out = exa_search(q, n)
    if not out:
        out, _ = tavily_search(q, n)
    if not out:
        out = langsearch_search(q, n)
    if not out:
        out = crawl4ai_search(q, n)
    if not out:
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("url")), "text": str(r.get("description", ""))[:240]}
               for r in firecrawl_search(q, "web", n)]
        out = [o for o in out if o["link"]]
    if not out and NINJA_KEY:
        out = norm_hits(find_items(ninja_get("realtime-serp-data/web/search", {"q": q, "num": n}) or {}), n)
    if not out and SCRAPINGBEE_KEY:
        out = norm_hits(find_items(scrapingbee_google(q) or {}), n)
    if not out and SEARCHAPI_KEY:
        d = searchapi_get({"engine": "google", "q": q, "safe": "off", "num": n})
        out = [{"title": str(r.get("title", ""))[:160], "link": https(r.get("link")), "text": str(r.get("snippet", ""))[:240]} for r in (d.get("organic_results") or [])[:n]]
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
            return len(DDGS(timeout=8).text("cats", max_results=5)), len(DDGS(timeout=8).images("cats", max_results=5, backend="duckduckgo"))
        except Exception as e:
            DIAG["diag"] = (type(e).__name__ + ": " + str(e))[:150]
            return -1, -1
    t, i = await asyncio.to_thread(test)
    v = await asyncio.to_thread(lambda: (len(yandex_videos_direct("cats", 5)), len(bing_videos("cats", 5)), len(vk_videos("cats", 5)), 0))
    rm = await asyncio.to_thread(lambda: len(reddit_media("cats", 10)[0]))
    xc = await asyncio.to_thread(lambda: len(xcancel_search("cats", 5)[0]))
    return {"videos_yandex": v[0], "videos_bing": v[1], "videos_vk": v[2], "videos_google": "uses SerpApi (1 search each time)" if SERP_KEY else "needs SERPAPI_KEY", "reddit_api_media": rm, "reddit_api_set": bool(REDDIT_ID and REDDIT_SECRET), "redditapis_key_set": bool(REDDITAPIS_KEY),
            "xcancel_posts": xc, "free_text_results": t, "free_image_results": i, "openrouter_key_set": bool(OPENROUTER_KEY),
            "groq_key_set": bool(GROQ_KEY), "firecrawl_key_set": bool(FIRECRAWL_KEY), "exa_key_set": bool(EXA_KEY),
            "tavily_key_set": bool(TAVILY_KEY), "jina_key_set": bool(JINA_KEY), "searchapi_key_set": bool(SEARCHAPI_KEY),
            "langsearch_key_set": bool(LANGSEARCH_KEY), "crawl4ai_key_set": bool(CRAWL4AI_KEY), "scrapingbee_key_set": bool(SCRAPINGBEE_KEY),
            "alterlab_key_set": bool(ALTERLAB_KEY), "brightdata_key_set": bool(BRIGHTDATA_KEY), "openwebninja_key_set": bool(NINJA_KEY),
            "gelbooru_key_set": bool(GELBOORU_KEY and GELBOORU_USER), "rule34_key_set": bool(RULE34_KEY and RULE34_USER),
            "paused_services": {k: int(v - time.time()) for k, v in DOWN.items() if v > time.time()}, "last_errors": DIAG, "serpapi_key_set": bool(SERP_KEY), "gemini_key_set": bool(GEMINI_KEY)}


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
    adv = adv_of(body)
    if adv.get("nsfw") and MINOR_RE.search(q.replace("_", " ").replace("-", " ")):
        return JSONResponse({"error": "NSFW extras can't be used for anything involving minors."}, 400)
    if bad_img:
        return JSONResponse({"error": "An image is too big or the wrong type"}, 400)
    if not imgs and not q:
        return JSONResponse({"error": "Add an image or describe the look"}, 400)
    note = ""
    qw = re.sub(r"\s*,\s*", " ", q).strip()   # tags typed with commas, as plain search words
    t0 = time.time()
    left = lambda: max(2.0, 48 - (time.time() - t0))   # keep the whole search under ~50 s
    tags, extra_rows = [], defaultdict(list)
    async with httpx.AsyncClient(timeout=15) as http:
        try:
            if adv.get("tags_mode") or adv.get("only_boards"):
                raise RuntimeError("exact tags: AI not used")
            system = THEME_SYSTEM + (ADV_SYSTEM_EXTRA if adv.get("boost") else "") + (NSFW_SYSTEM_EXTRA if adv.get("nsfw") else "")
            plan = await asyncio.wait_for(gemini_json(http, system, q or ("Find images with the theme these share." if len(imgs) > 1 else "Find images that look like this."), imgs), 16)
        except Exception as e:
            note = "" if adv.get("tags_mode") or adv.get("only_boards") else (str(e) or type(e).__name__)[:160]
            plan = {"description": q, "queries": [qw] if qw else []}
        if not isinstance(plan, dict):
            plan = {"description": q, "queries": [qw] if qw else []}
        queries = [str(x)[:120] for x in (plan.get("queries") or [])][:(8 if adv.get("boost") else 5)] or ([qw] if qw else [])
        if adv.get("nsfw"):
            queries = [x for x in queries if not MINOR_RE.search(x.replace("_", " "))] or ([qw] if qw else [])
        if adv.get("on") and qw and qw not in queries:
            queries = [qw] + queries   # in Advanced mode your own words are always searched too
        queries = [with_ops(x, adv) for x in queries]
        per = 50 if adv.get("more") else 30
        jobs = {}
        for i, x in enumerate([] if adv.get("only_boards") else queries[:(7 if adv.get("boost") else 4)]):
            jobs[("q", i)] = asyncio.ensure_future(asyncio.to_thread(ddgs_images, x, per))
        if queries and FIRECRAWL_KEY and not adv.get("only_boards"):
            jobs[("fc",)] = asyncio.ensure_future(asyncio.to_thread(firecrawl_search, queries[0], "images", 30))
        if adv.get("nsfw"):
            user_tags = [x.strip().lower().replace(" ", "_") for x in q.split(",")] if ("," in q or adv.get("tags_mode")) else []
            ai_tags = [re.sub(r"[^\w()'.:-]", "", str(x).strip().lower().replace(" ", "_"))[:40] for x in (plan.get("tags") or [])]
            tags = [x for x in dict.fromkeys(user_tags + ai_tags) if x and booru_ok(x)][:6]
            if not tags and q:
                tags = [q.lower().strip().replace(" ", "_")[:40]]
            for b in adv.get("boards", []):
                if b in BOARDS:
                    jobs[("board", BOARDS[b][0])] = asyncio.ensure_future(asyncio.to_thread(BOARDS[b][1], tags))
        done, pending = await asyncio.wait(list(jobs.values()), timeout=min(24, left())) if jobs else (set(), set())
        for f in pending:
            f.cancel()   # slow sources are skipped this time
        res_of = {k: f.result() for k, f in jobs.items() if f in done and not f.cancelled() and f.exception() is None}
        if SERP_KEY and queries and not adv.get("only_boards") and not res_of.get(("fc",)) and left() > 12:   # SerpApi only when Firecrawl gave nothing
            for label, params in (("Yandex", {"engine": "yandex_images", "text": queries[0]}), ("Google", {"engine": "google_images", "q": queries[0], "safe": "off"})):
                try:
                    d = await asyncio.wait_for(serp_get(http, params), 10)
                    for x in (d.get("images_results") or [])[:30]:
                        extra_rows[label].append({"title": str(x.get("title", ""))[:160], "image": https(x.get("original")), "thumb": https(x.get("thumbnail")),
                                                  "link": https(x.get("link")), "source": str(x.get("source", ""))[:60] or label, "engine": label, "query": queries[0]})
                except Exception:
                    pass
    by_engine = defaultdict(list)
    for k, v in res_of.items():
        if k[0] == "board":
            by_engine[k[1]] += v or []
    for k, v in res_of.items():
        if k[0] == "q":
            for r in v or []:
                by_engine[r.get("engine", "Search")].append(r)
    for label, rows_ in extra_rows.items():
        by_engine[label] += rows_
    for r in res_of.get(("fc",)) or []:
        img = https(r.get("imageUrl") or r.get("image") or r.get("url"))
        by_engine["Firecrawl"].append({"title": str(r.get("title", ""))[:160], "image": img, "thumb": img, "link": https(r.get("url")),
                                       "source": "", "engine": "Firecrawl", "query": queries[0] if queries else ""})
    # take turns between engines, Bing last, so one engine never fills the top
    first = ("Google", "Yandex", "DuckDuckGo", "Firecrawl", "Danbooru", "e621", "Gelbooru", "Rule34.xxx", "Yande.re", "Konachan")
    order = [x for x in first if x in by_engine] + [x for x in by_engine if x not in first and x != "Bing"] + (["Bing"] if "Bing" in by_engine else [])
    pool = []
    for i in range(60):
        for x in order:
            if i < len(by_engine[x]):
                pool.append(by_engine[x][i])
    if not queries and imgs:   # AI unavailable: fall back to Yandex/Bing look-alikes of each image
        try:
            found = await asyncio.wait_for(asyncio.gather(*(run(k, parse_image(d)[0], {}) for d in imgs[:2] for k in ("yandex", "bing"))), min(25, left()))
        except Exception:
            found = []
        for _, res in found:
            for r in (res.get("similar") or []) + (res.get("exact") or []):
                pool.append({"title": r["title"], "image": "", "thumb": r["thumb"], "link": r["link"], "source": r["source"], "query": ""})
    # how many different engines (and searches) found each picture: found more often = more likely right
    found_by, found_q = defaultdict(set), defaultdict(set)
    for r in pool:
        k = r.get("image") or r.get("link")
        if k:
            found_by[k].add(r.get("engine") or "Search")
            found_q[k].add(r.get("query") or "")
    seen, score = {}, {}
    for rank, r in enumerate(pool):
        k = r["image"] or r["link"]
        if not k or not (r["thumb"] or r["image"]):
            continue
        score[k] = score.get(k, 0) + 1 + 1 / (rank + 1) - (0.3 if r.get("engine") == "Bing" else 0) + (0.5 * (len(found_by[k]) - 1) if adv.get("best") and k not in seen else 0)
        seen.setdefault(k, r)
    best = sorted(seen, key=lambda k: -score[k])[:(150 if adv.get("more") else 80)]
    ordered = [seen[k] for k in best]
    judged = None
    if left() > 8:
        try:
            judged = await asyncio.wait_for(ai_rank(ordered, (str(plan.get("description", "")) + " " + q).strip(), imgs[0] if imgs else ""), min(16, left()))
        except Exception:
            judged = None
    # original sources: where the art boards say each picture was first posted (artist pages, Pixiv, X and so on)
    origins, seen_o = [], set()
    if adv.get("nsfw"):
        for label in by_engine:
            for r in by_engine[label]:
                k = link_key(r.get("orig"))
                if k and k not in seen_o:
                    seen_o.add(k)
                    origins.append({"title": (urlparse(r["orig"]).hostname or "").replace("www.", ""), "link": r["orig"], "thumb": r.get("thumb", ""),
                                    "image": r.get("image", ""), "engine": "Original source", "board": label, "board_link": r.get("link", "")})
    # related tags: the tags that come up most in the art-board results (never anything about minors)
    related = []
    if adv.get("nsfw"):
        cnt = Counter()
        for label in by_engine:
            for r in by_engine[label]:
                cnt.update(x for x in str(r.get("tags", "")).split() if x not in tags and booru_ok(x) and len(x) > 2 and not x.startswith(("rating", "score", "order")))
        related = [x for x, _ in cnt.most_common(30) if x not in ("highres", "absurdres", "commentary", "commentary_request", "translated", "artist_name", "watermark", "signature", "web_address")][:16]
    if judged:
        keep = {r["image"] or r["link"] for r in judged}
        ordered = judged + [r for r in ordered if (r["image"] or r["link"]) not in keep]
    return {"judged": bool(judged), "description": str(plan.get("description", "") or ("Look-alike images (AI was busy: " + note + ")" if note else ""))[:300],
            "queries": queries, "results": ordered, "advanced": adv.get("on", False),
            "sources": {k: v[:60] for k, v in by_engine.items() if v} if adv.get("nsfw") else {}, "related_tags": related, "tags_used": tags, "origins": origins[:60],
            "best": [{**seen[k], "engines": sorted(found_by[k]), "times": len(found_q[k])} for k in best
                     if len(found_by[k]) >= 2 or len(found_q[k]) >= 3][:40] if adv.get("best") else []}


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
from urllib.parse import quote, quote_plus, urljoin, urlparse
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


# ---------- Your own logins: cookies the user pastes for sites that need an account to search ----------
import contextvars
LOGINS = contextvars.ContextVar("logins", default={})


def parse_logins(body):
    """Logins arrive with each search from the user's own device and are never saved on the server."""
    out = {}
    for x in (body.get("logins") or [])[:15]:
        if not isinstance(x, dict):
            continue
        host = re.sub(r"[^a-z0-9.-]", "", str(x.get("host", "")).lower().replace("https://", "").replace("http://", "").split("/")[0]).lstrip(".").removeprefix("www.")
        ck = str(x.get("cookie", ""))[:8000]
        if "\t" in ck:   # a cookies.txt export: keep name=value pairs
            pairs = [p.split("\t") for p in ck.splitlines() if p.count("\t") >= 6 and not p.startswith("#")]
            ck = "; ".join(p[5].strip() + "=" + p[6].strip() for p in pairs)
        ck = re.sub(r"[\r\n]+", " ", ck).strip().removeprefix("Cookie:").strip()[:4000]
        if host and "." in host and ck:
            out[host] = ck
    LOGINS.set(out)
    return out


def login_for(host):
    host = (host or "").lower()
    for h, ck in LOGINS.get().items():
        if host == h or host.endswith("." + h):
            return ck
    return ""


async def _add_login(request):
    ck = login_for(request.url.host)
    if ck:
        request.headers["Cookie"] = ck


def login_client(**kw):
    """Like httpx.AsyncClient, but sends your login cookie to the site it belongs to (and only that site)."""
    return httpx.AsyncClient(event_hooks={"request": [_add_login]}, **kw)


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
    if not res["results"] and any((FIRECRAWL_KEY, JINA_KEY, CRAWL4AI_KEY, SCRAPINGBEE_KEY, ALTERLAB_KEY, BRIGHTDATA_KEY)):   # page builds its results with JavaScript: load it in a browser service
        rendered = await asyncio.to_thread(render_any, url)
        if rendered:
            res = parse_results(name, rendered, url)
            res["next"] = next_page(rendered, url)
            if res["results"]:
                res["error"] = ""
    return res


async def firecrawl_render(url):
    try:
        async with login_client(timeout=60) as fc:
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
    parse_logins(body)
    raw_sites = (body.get("sites") or [])[:8]
    if not raw_sites:
        return JSONResponse({"error": "No sites to search"}, 400)
    want_q = str(body.get("q", "")).strip()[:200]

    async def via_site(name, domain):
        """For sites whose address never changes: search that site through DuckDuckGo and the backup search services instead."""
        domain = re.sub(r"[^a-z0-9.-]", "", domain.lower())[:100]
        if not domain or not want_q:
            return {"name": name, "results": [], "error": "Type words to search this site"}
        pics = await asyncio.to_thread(ddgs_images, f"site:{domain} {want_q}", 30)
        res = [{"title": p["title"], "thumb": p["thumb"] or p["image"], "link": p["link"] or p["image"], "source": name + " via " + p.get("engine", "search")} for p in pics]
        return {"name": name, "results": res[:30], "error": "" if res else "No search engine has indexed images from this site for these words"}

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
            if not media:
                media, _ = await asyncio.to_thread(redlib_search, want_q, 50)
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

    async with login_client(timeout=20, limits=httpx.Limits(max_connections=8)) as http:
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
    async with login_client(timeout=10, limits=httpx.Limits(max_connections=12)) as http:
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
        async with login_client(timeout=40) as http:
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


def serp_videos(engine, q, n=12):
    """The first results of Google's / Yandex's own Video tab (through SerpApi, 1 search each)."""
    params = {"engine": engine, "safe": "off"}
    params["text" if engine == "yandex_videos" else "q"] = q
    d = serp_sync(params)
    rows = d.get("video_results") or d.get("videos_results") or []
    out = []
    for v in rows[:n]:
        th = v.get("thumbnail")
        th = th.get("static") if isinstance(th, dict) else th
        link = https(v.get("link") or v.get("url"))
        if link:
            out.append({"title": str(v.get("title", ""))[:160], "link": link, "thumb": https(th or ""), "duration": str(v.get("duration", ""))[:12],
                        "publisher": (urlparse(link).hostname or "").replace("www.", ""), "published": str(v.get("date", ""))[:20], "query": q,
                        "from": "Google Videos" if engine == "google_videos" else "Yandex Video"})
    return out


def yandex_videos_direct(q, n=12):
    """Yandex's own Video tab, read directly (free). Yandex sometimes answers with a captcha; then it is skipped."""
    try:
        r = httpx.get("https://yandex.com/video/search", params={"text": q, "family": "no"}, headers=UA, timeout=12, follow_redirects=True)
        if "captcha" in str(r.url) or r.status_code != 200:
            DIAG["yandex_videos"] = f"status {r.status_code}{' captcha' if 'captcha' in str(r.url) else ''}"
            return []
        out, seen = [], set()
        for m in re.finditer(r'"(?:url|videoUrl|clipUrl)":"(https?:[^"]+)"[^{}]{0,800}?"title":"((?:[^"\\]|\\.)*)"', r.text):
            link = json.loads('"' + m.group(1) + '"')
            if link in seen or "yandex." in link:
                continue
            seen.add(link)
            chunk = r.text[max(0, m.start() - 1500):m.end() + 1500]
            th = re.search(r'"(?:thumb|thumbnail|previewUrl|image)":"((?:https?:)?//[^"]+)"', chunk)
            du = re.search(r'"duration(?:Text)?":"?([0-9:]+)', chunk)
            out.append({"title": json.loads('"' + m.group(2) + '"')[:160], "link": link, "thumb": https(("https:" + th.group(1)) if th and th.group(1).startswith("//") else (th.group(1) if th else "")),
                        "duration": du.group(1) if du else "", "publisher": (urlparse(link).hostname or "").replace("www.", ""), "published": "", "query": q, "from": "Yandex Video"})
            if len(out) >= n:
                break
        if not out:
            DIAG["yandex_videos"] = "no videos parsed"
        return out
    except Exception as e:
        DIAG["yandex_videos"] = (type(e).__name__ + ": " + str(e))[:150]
        return []


def firecrawl_render_sync(url, wait=2500):
    if not FIRECRAWL_KEY:
        return ""
    try:
        r = httpx.post("https://api.firecrawl.dev/v2/scrape", headers={"Authorization": "Bearer " + FIRECRAWL_KEY},
                       json={"url": url, "formats": ["rawHtml"], "waitFor": wait, "onlyMainContent": False}, timeout=60)
        d = (r.json() or {}).get("data") or {}
        return d.get("rawHtml") or d.get("html") or ""
    except Exception as e:
        DIAG["firecrawl_render"] = str(e)[:150]
        return ""


def youtube_thumb(link):
    """YouTube videos always have a picture at a fixed address, so use it when a page gives none."""
    m = re.search(r"(?:youtube\.com/(?:watch\?v=|shorts/|embed/)|youtu\.be/)([\w-]{11})", link or "")
    return f"https://i.ytimg.com/vi/{m.group(1)}/hqdefault.jpg" if m else ""


def google_videos_firecrawl(q, n=12):
    """Google's Videos tab, loaded through Firecrawl (1 Firecrawl credit)."""
    page = render_any("https://www.google.com/search?" + httpx.QueryParams({"q": q, "tbm": "vid", "safe": "off", "hl": "en", "num": 20}).__str__())
    if not page:
        return []
    try:
        doc = lxml_html.fromstring(page)
    except Exception:
        return []
    # Google loads video thumbnails with scripts after the page opens: collect them from those scripts
    lazy = {}
    for m in re.finditer(r"var s='(data:image/[^']+)';\s*var ii=\[([^\]]+)\]", page):
        src = m.group(1).replace("\\x3d", "=").replace("\\/", "/")
        for i in re.findall(r"'([^']+)'", m.group(2)):
            lazy[i] = src
    out, seen = [], set()
    for h3 in doc.iter("h3"):
        a_el = next((x for x in h3.iterancestors("a")), None)
        if a_el is None:
            continue
        # Google now wraps links (google.com/goto?url=...); the real address and video id sit on the result's container
        holder = next((x for x in h3.iterancestors() if x.get("data-curl") or x.get("data-surl")), None)
        link = (holder.get("data-curl") or holder.get("data-surl")) if holder is not None else (a_el.get("href") or "")
        if link.startswith("/url?"):
            link = dict(httpx.QueryParams(link.split("?", 1)[1])).get("q", "")
        link = https(link)
        if not link or "google." in link or link in seen:
            continue
        seen.add(link)
        box = holder if holder is not None else next((x for x in a_el.iterancestors() if len(x.text_content()) > len(h3.text_content()) + 4), a_el)
        vid = holder.get("data-vid", "") if holder is not None else ""
        img = ""
        for i in box.iter("img"):
            for cand in (lazy.get(i.get("id") or ""), i.get("data-src"), i.get("data-iurl"), i.get("src")):
                cand = cand or ""
                if cand.startswith("https://") or (cand.startswith("data:image/") and not cand.startswith("data:image/gif") and len(cand) > 400):
                    img = cand
                    break
            if img:
                break
        img = img or youtube_thumb(link) or (f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg" if re.fullmatch(r"[\w-]{11}", vid or "") else "")
        dur = re.search(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", box.text_content())
        out.append({"title": h3.text_content().strip()[:160], "link": link, "thumb": thumb_ok(img), "duration": dur.group(1) if dur else "",
                    "publisher": (holder.get("data-pubr") if holder is not None and holder.get("data-pubr") else (urlparse(link).hostname or "").replace("www.", "")), "published": "", "query": q, "from": "Google Videos"})
        if len(out) >= n:
            break
    if not out:
        DIAG["google_videos_firecrawl"] = "no videos parsed"
    return out


def yandex_videos_firecrawl(q, n=12):
    """Yandex's Video tab loaded through Firecrawl when the direct read gets a captcha (1 Firecrawl credit)."""
    page = render_any("https://yandex.com/video/search?" + str(httpx.QueryParams({"text": q, "family": "no"})))
    return parse_yandex_videos(page, q, n) if page else []


def parse_yandex_videos(text, q, n):
    out, seen = [], set()
    for m in re.finditer(r'"(?:url|videoUrl|clipUrl)":"(https?:[^"]+)"[^{}]{0,800}?"title":"((?:[^"\\]|\\.)*)"', text):
        try:
            link = json.loads('"' + m.group(1) + '"')
            title = json.loads('"' + m.group(2) + '"')
        except Exception:
            continue
        if link in seen or "yandex." in link:
            continue
        seen.add(link)
        chunk = text[max(0, m.start() - 1500):m.end() + 1500]
        th = re.search(r'"(?:thumb|thumbnail|previewUrl|image)":"((?:https?:)?//[^"]+)"', chunk)
        du = re.search(r'"duration(?:Text)?":"?([0-9:]+)', chunk)
        out.append({"title": title[:160], "link": link, "thumb": https(("https:" + th.group(1)) if th and th.group(1).startswith("//") else (th.group(1) if th else "")),
                    "duration": du.group(1) if du else "", "publisher": (urlparse(link).hostname or "").replace("www.", ""), "published": "", "query": q, "from": "Yandex Video"})
        if len(out) >= n:
            break
    return out


def vk_videos(q, n=8):
    """VK videos, found through Bing's video tab limited to VK."""
    return [{**v, "from": "VK (via Bing Video)"} for v in bing_videos(f"site:vkvideo.ru OR site:vk.com {q}", n) if "vk" in v["link"]]


def ddgs_videos(q, n=12, use_serp=True):
    """The first videos each engine's own Video tab shows (Google, Yandex) plus VK, mixed in that order."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        g = ex.submit(google_videos_firecrawl, q, n) if (FIRECRAWL_KEY and use_serp) else None
        y = ex.submit(yandex_videos_direct, q, n)
        v = ex.submit(vk_videos, q, 8)
        google, yandex, vk = (g.result() if g else []), y.result(), v.result()
    if not yandex and FIRECRAWL_KEY and use_serp:
        yandex = yandex_videos_firecrawl(q, n)
    if not google and SEARCHAPI_KEY and use_serp:
        d = searchapi_get({"engine": "google_videos", "q": q, "safe": "off"})
        google = [{"title": str(v.get("title", ""))[:160], "link": https(v.get("link")), "thumb": https(v.get("thumbnail") if isinstance(v.get("thumbnail"), str) else ""),
                   "duration": str(v.get("length") or v.get("duration") or "")[:12], "publisher": (urlparse(str(v.get("link", ""))).hostname or "").replace("www.", ""),
                   "published": str(v.get("date", ""))[:20], "query": q, "from": "Google Videos"} for v in (d.get("videos") or d.get("video_results") or [])[:n] if https(v.get("link"))]
    if not google and SERP_KEY and use_serp:      # last resort only
        google = serp_videos("google_videos", q, n)
    if not yandex and SERP_KEY and use_serp:
        yandex = serp_videos("yandex_videos", q, n)
    lists = [google, yandex, vk]   # Bing's video results left out on purpose
    for L in lists:
        for v in L:
            if not v.get("thumb"):
                v["thumb"] = youtube_thumb(v.get("link"))
    out, seen = [], set()
    for i in range(n):
        for L in lists:
            if i < len(L) and L[i]["link"] not in seen:
                seen.add(L[i]["link"]); out.append(L[i])
    return out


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
    qs = [q for q in queries if q][:3]
    got = await asyncio.gather(*(asyncio.to_thread(ddgs_videos, q, per, i == 0) for i, q in enumerate(qs)))   # paid Google/Yandex video tab only for the first search words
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
    adv = adv_of(body)
    if adv.get("on"):
        qs = [with_ops(x, adv, site=False) for x in qs]
    if adv.get("nsfw") and any(MINOR_RE.search(x.replace("_", " ").replace("-", " ")) for x in qs):
        return JSONResponse({"error": "NSFW mode can't be used for anything involving minors."}, 400)
    return {"videos": await videos_for(qs)}


# ---------- NSFW mode: videos and clips straight from adult sites' own search APIs ----------
_redgifs = {"token": "", "exp": 0}


NONCON_RE = re.compile(r"\b(rape[ds]?|raping|forced|non[ -]?con|nonconsensual|drugged|passed[ -]?out|unconscious|sleeping|asleep|hidden[ -]?cams?|spy[ -]?cams?|"
                       r"upskirt|creepshot|voyeur|revenge|leaked|k9|dog|dogs|horse|animal|animals|bestiality|zoo|zoophilia|incest)\b", re.I)


def adult_ok(*texts):
    """For real videos: drops anything that mentions minors (also 'teen', to be safe), non-consent, hidden cameras or animals."""
    t = " ".join(str(x or "") for x in texts).replace("_", " ").replace("-", " ")
    return not MINOR_RE.search(t) and not NONCON_RE.search(t)


def eporner_videos(q, sort="best", n=30):
    if not usable("eporner"):
        return []
    order = {"best": "top-weekly", "new": "latest", "top": "most-popular"}[sort]
    try:
        r = httpx.get("https://www.eporner.com/api/v2/video/search/", params={"query": q, "per_page": n, "page": 1, "thumbsize": "big", "order": order,
                                                                            "gay": 0, "lq": 1, "format": "json"}, headers=UA, timeout=12)
        if not check_status("eporner", r):
            return []
        return [{"title": str(v.get("title", ""))[:160], "link": https(v.get("url")), "thumb": https((v.get("default_thumb") or {}).get("src")),
                 "duration": str(v.get("length_min", "")), "views": v.get("views"), "source": "Eporner"}
                for v in (r.json().get("videos") or []) if adult_ok(v.get("title"), v.get("keywords")) and https(v.get("url"))]
    except Exception as e:
        mark_down("eporner", e, 5)
        return []


def pornhub_videos(q, sort="best", n=30):
    if not usable("pornhub"):
        return []
    order = {"best": "", "new": "newest", "top": "mostviewed"}[sort]
    try:
        params = {"search": q, "thumbsize": "medium"}
        if order:
            params["ordering"] = order
        r = httpx.get("https://www.pornhub.com/webmasters/search", params=params, headers=UA, timeout=12)
        if not check_status("pornhub", r):
            return []
        out = []
        for v in (r.json().get("videos") or [])[:n]:
            tags = " ".join(t.get("tag_name", "") for t in (v.get("tags") or []) if isinstance(t, dict))
            if adult_ok(v.get("title"), tags) and https(v.get("url")):
                out.append({"title": str(v.get("title", ""))[:160], "link": https(v.get("url")), "thumb": https(v.get("default_thumb") or v.get("thumb")),
                            "duration": str(v.get("duration", "")), "views": v.get("views"), "source": "Pornhub"})
        return out
    except Exception as e:
        mark_down("pornhub", e, 5)
        return []


def redgifs_clips(q, sort="best", n=40):
    """RedGifs: its tokens are tied to the IP that asked for them, so on a 401 it gets a fresh token and tries once more."""
    if not usable("redgifs"):
        return []
    order = {"best": "trending", "new": "latest", "top": "top"}[sort]
    try:
        r = None
        for attempt in range(2):
            if _redgifs["exp"] < time.time() or attempt:
                t = httpx.get("https://api.redgifs.com/v2/auth/temporary", headers=UA, timeout=10).json()
                _redgifs.update(token=t.get("token", ""), exp=time.time() + 3600 * 12)
            r = httpx.get("https://api.redgifs.com/v2/gifs/search", params={"search_text": q, "order": order, "count": n},
                          headers={**UA, "Authorization": "Bearer " + _redgifs["token"]}, timeout=12)
            if r.status_code != 401:
                break
        if r.status_code == 401:
            _redgifs["exp"] = 0
            DIAG["redgifs"] = "token refused twice (401)"
            return []
        if not check_status("redgifs", r):
            return []
        out = []
        for g in r.json().get("gifs") or []:
            urls = g.get("urls") or {}
            if adult_ok(" ".join(g.get("tags") or []), g.get("description")):
                out.append({"title": " ".join((g.get("tags") or [])[:5])[:160] or "RedGifs clip", "link": f"https://www.redgifs.com/watch/{g.get('id')}",
                            "thumb": https(urls.get("thumbnail") or urls.get("poster")), "duration": (str(int(g.get("duration") or 0)) + "s") if g.get("duration") else "",
                            "views": g.get("views"), "source": "RedGifs"})
        if not out:
            DIAG["redgifs"] = f"no clips (status {r.status_code})"
        return out
    except Exception as e:
        mark_down("redgifs", e, 5)
        return []


BLOCK_MARKS = ("cf-chl", "Just a moment...", "challenge-platform", "Attention Required", "captcha")


def tube_page(name, url, link_rx, base):
    """Reads a video site's own search results page (only when it opens normally: browser checks are never bypassed)."""
    if not usable(name):
        return []
    try:
        r = httpx.get(url, headers={**UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=12, follow_redirects=True)
        if not check_status(name, r):
            return []
        text = r.text
        doc = lxml_html.fromstring(text)
        rx, found = re.compile(link_rx), {}
        for a_el in doc.iter("a"):   # a video's picture and its title are often in two different links: join them
            href = a_el.get("href") or ""
            if not rx.search(href):
                continue
            link = urljoin(base, href.split("#")[0].split("?")[0])
            v = found.setdefault(link, {"thumb": "", "title": "", "duration": ""})
            img = next(iter(a_el.iter("img")), None)
            if img is not None and not v["thumb"]:
                v["thumb"] = next((x for x in (img.get("data-src"), img.get("data-thumb_url"), img.get("data-original"), img.get("data-sfwthumb"), img.get("src"))
                                   if x and not x.startswith("data:") and not x.endswith((".gif", ".svg"))), "")
                v["title"] = v["title"] or (img.get("alt") or "").strip()
            v["title"] = v["title"] or (a_el.get("title") or a_el.text_content() or "").strip()
            box = a_el.getparent()
            if box is not None and not v["duration"]:
                m = re.search(r"\b(\d{1,2}:\d{2}(?::\d{2})?|\d{1,3}\s?min)\b", box.text_content()[:400])
                v["duration"] = m.group(1) if m else ""
        out = []
        for link, v in found.items():
            if v["thumb"] and v["title"] and adult_ok(v["title"]):
                out.append({"title": re.sub(r"\s+", " ", v["title"])[:160], "link": link, "thumb": https(urljoin(base, v["thumb"])),
                            "duration": v["duration"], "source": name})
            if len(out) >= 30:
                break
        if not out and any(m in text[:30000] for m in BLOCK_MARKS):   # only a real browser-check page counts, not a page that merely mentions captcha
            mark_down(name, "the site asked for a browser check, so it is skipped", 30)
            return []
        if not out:
            DIAG[name] = "page opened but no videos were recognised"
        return out
    except Exception as e:
        mark_down(name, e, 5)
        return []


def xvideos_videos(q, sort="best"):
    o = {"best": "relevance", "new": "uploaddate", "top": "views"}[sort]
    rows = tube_page("xvideos", "https://www.xvideos.com/?k=" + quote_plus(q) + "&sort=" + o, r"^/video[.\d-]", "https://www.xvideos.com")
    for r in rows:
        r["source"] = "XVideos"
    return rows


def xhamster_videos(q, sort="best"):
    o = {"best": "", "new": "?sort=newest", "top": "?sort=views"}[sort]
    rows = tube_page("xhamster", "https://xhamster.com/search/" + quote(q) + o, r"(xhamster\.\w+)?/videos/[\w-]+", "https://xhamster.com")
    for r in rows:
        r["source"] = "xHamster"
    return rows


def homemoviestube_videos(q, sort="best"):
    o = {"best": "relevancy", "new": "newest", "top": "views"}[sort]
    rows = tube_page("homemoviestube", "https://www.homemoviestube.com/search/videos/" + quote(q) + "?sortby=" + o, r"/videos/\d+/", "https://www.homemoviestube.com")
    for r in rows:
        r["source"] = "HomeMoviesTube"
    return rows


def motherless_videos(q, sort="best"):
    rows = tube_page("motherless", "https://motherless.com/term/videos/" + quote(q), r"^(https://motherless\.com)?/[A-F0-9]{6,8}/?$", "https://motherless.com")
    for r in rows:
        r["source"] = "Motherless"
    return rows


def _tube(name, label, url, rx, base):
    rows = tube_page(name, url, rx, base)
    for r in rows:
        r["source"] = label
    return rows


def xnxx_videos(q, sort="best"):
    return _tube("xnxx", "XNXX", "https://www.xnxx.com/search/" + {"best": "", "new": "hits/", "top": "rating/"}[sort] + quote_plus(q), r"^/video-[a-z0-9]+/", "https://www.xnxx.com")


def youporn_videos(q, sort="best"):
    o = {"best": "", "new": "&sort=time", "top": "&sort=views"}[sort]
    return _tube("youporn", "YouPorn", "https://www.youporn.com/search/?query=" + quote_plus(q) + o, r"^/watch/\d+/", "https://www.youporn.com")


def tube8_videos(q, sort="best"):
    return _tube("tube8", "Tube8", "https://www.tube8.com/searches.html?q=" + quote_plus(q), r"/porn-video/\d+/", "https://www.tube8.com")


def redtube_videos(q, sort="best", n=30):
    """RedTube: public search API."""
    if not usable("redtube"):
        return []
    params = {"data": "redtube.Videos.searchVideos", "output": "json", "search": q, "thumbsize": "big"}
    if sort != "best":
        params["ordering"] = {"new": "newest", "top": "mostviewed"}[sort]
    try:
        r = httpx.get("https://api.redtube.com/", params=params, headers=UA, timeout=12)
        if not check_status("redtube", r):
            return []
        out = []
        for row in (r.json().get("videos") or [])[:n]:
            v = row.get("video", row) if isinstance(row, dict) else {}
            tags = " ".join((t.get("tag_name", "") if isinstance(t, dict) else str(t)) for t in (v.get("tags") or []))
            if adult_ok(v.get("title"), tags) and https(v.get("url")):
                out.append({"title": str(v.get("title", ""))[:160], "link": https(v.get("url")), "thumb": https(v.get("default_thumb") or v.get("thumb")),
                            "duration": str(v.get("duration", "")), "source": "RedTube"})
        return out
    except Exception as e:
        mark_down("redtube", e, 5)
        return []


def thotsauce_videos(q, sort="best"):
    """Thotsauce has no word search of its own, so its video pages are found through the search engines (site:thotsauce.ai)."""
    out = []
    for r in ddgs_text("site:thotsauce.ai " + q, 20):
        link = r.get("link", "")
        if "thotsauce." in link and "/v/" in link and adult_ok(r.get("title"), r.get("text")):
            out.append({"title": re.sub(r"\s*[|–-]\s*Thotsauce.*$", "", str(r.get("title", "")), flags=re.I)[:160] or "Thotsauce video", "link": link,
                        "thumb": r.get("thumb", ""), "duration": "", "source": "Thotsauce"})
    return out[:20]


def spankbang_videos(q, sort="best"):
    o = {"best": "", "new": "?o=new", "top": "?o=popular"}[sort]
    rows = tube_page("spankbang", "https://spankbang.com/s/" + quote_plus(q) + "/" + o, r"(spankbang\.com)?/\w+/video/", "https://spankbang.com")
    for r in rows:
        r["source"] = "SpankBang"
    return rows


@app.post("/nsfwvideos")
async def nsfw_videos(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "nsfwvideos", 60):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    q = str(body.get("q", "")).strip().replace(",", " ")[:120]
    sort = body.get("sort") if body.get("sort") in ("best", "new", "top") else "best"
    if not q:
        return JSONResponse({"error": "Type something to search"}, 400)
    if not adult_ok(q):
        return JSONResponse({"error": "NSFW mode can't be used for anything involving minors, non-consent, hidden cameras or animals."}, 400)
    jobs = {"Eporner": eporner_videos, "Pornhub": pornhub_videos, "XVideos": xvideos_videos, "xHamster": xhamster_videos,
            "SpankBang": spankbang_videos, "HomeMoviesTube": homemoviestube_videos, "Motherless": motherless_videos,
            "XNXX": xnxx_videos, "YouPorn": youporn_videos, "RedTube": redtube_videos, "Tube8": tube8_videos, "Thotsauce": thotsauce_videos, "RedGifs": redgifs_clips}
    if body.get("amateur"):   # amateur focus: homemade and amateur sites first, and the word "amateur" added for the others
        q2 = q if "amateur" in q.lower() or "homemade" in q.lower() else q + " amateur"
        def with_amateur(f):
            return lambda _q, so="best": f(q2, so)
        jobs = {k: (fn if k in ("HomeMoviesTube", "Motherless") else with_amateur(fn)) for k, fn in jobs.items()}
    if body.get("gifs"):
        jobs = {"RedGifs": redgifs_clips}
    only = [s for s in (body.get("sites") or []) if s in jobs]
    if only:   # search one site (or a few) alone
        jobs = {k: jobs[k] for k in only}
    futs = {k: asyncio.ensure_future(asyncio.to_thread(fn, q, sort)) for k, fn in jobs.items()}
    done, pending = await asyncio.wait(list(futs.values()), timeout=25)
    for f in pending:
        f.cancel()
    out = {k: (f.result() if f in done and not f.cancelled() and f.exception() is None else []) for k, f in futs.items()}
    return {"sources": out, "paused": [k for k in ("eporner", "pornhub", "xvideos", "xhamster", "spankbang", "homemoviestube", "motherless", "xnxx", "youporn", "redtube", "tube8", "redgifs") if not usable(k)]}


@app.post("/nsfwtags")
async def nsfw_tags(req: Request):
    """Popular tags from the art boards, optionally starting with what you typed. Tags about minors are never listed."""
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "nsfwtags", 200):
        return JSONResponse({"error": "Too many tag lookups. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    pre = re.sub(r"[^\w()'.:-]", "", str(body.get("q", "")).strip().lower().replace(" ", "_"))[:40]
    if pre and not booru_ok(pre):
        return {"tags": []}
    match = (pre + "*") if pre else "*"

    def get(url):
        try:
            r = httpx.get(url, params={"search[name_matches]": match, "search[order]": "count", "search[category]": 0, "limit": 40}, headers=BOORU_UA, timeout=10)
            return r.json() if r.status_code == 200 and isinstance(r.json(), list) else []
        except Exception:
            return []
    lists = await asyncio.gather(asyncio.to_thread(get, "https://e621.net/tags.json"), asyncio.to_thread(get, "https://danbooru.donmai.us/tags.json"))
    count = Counter()
    for lst in lists:
        for t in lst:
            name = str(t.get("name", ""))
            if name and booru_ok(name) and not NONCON_RE.search(name.replace("_", " ")):
                count[name] += int(t.get("post_count") or 0)
    return {"tags": [{"name": n, "count": c} for n, c in count.most_common(40)]}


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
        if not thumb and str(p.get("thumbnail", "")).startswith("http"):
            thumb = p["thumbnail"]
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


REDLIBS = [x.strip().rstrip("/") for x in os.environ.get("REDLIB_INSTANCES", "https://redlib.catsarch.com,https://safereddit.com,https://redlib.perennialte.ch,https://l.opnxng.com").split(",") if x.strip()]


REDDITAPIS_KEY = os.environ.get("REDDITAPIS_KEY", "")


def redditapis_search(q, n=50):
    """Extensive search through redditapis.com (paid per call, about $0.0015 each): Reddit's media tab + posts tab."""
    if not REDDITAPIS_KEY:
        return [], [], "REDDITAPIS_KEY is not set in Render"
    h = {"Authorization": "Bearer " + REDDITAPIS_KEY}
    media, text, err = [], [], ""
    try:
        r = httpx.get("https://api.redditapis.com/api/reddit/search/media", params={"q": q, "kind": "all", "nsfw": "true", "limit": min(n, 100), "sort": "relevance"}, headers=h, timeout=30)
        d = r.json() if r.status_code == 200 else {}
        if r.status_code != 200:
            err = f"media search answered {r.status_code}"
        for p in d.get("posts", []):
            thumb = p.get("thumbnail") or (p.get("media_url") if p.get("kind") == "image" else "")
            media.append({"title": str(p.get("title", ""))[:160], "link": https(p.get("url")), "sub": "r/" + str(p.get("subreddit", "")),
                          "text": f"{p.get('upvotes', 0)} upvotes · {p.get('comments', 0)} comments", "image": https(p.get("media_url") or ""),
                          "thumb": https(thumb or ""), "video": bool(p.get("is_video")), "source": "r/" + str(p.get("subreddit", "")), "kind": p.get("kind", "")})
        r = httpx.get("https://api.redditapis.com/api/reddit/search", params={"q": q, "nsfw": "true", "limit": 25, "sort": "relevance"}, headers=h, timeout=30)
        d = r.json() if r.status_code == 200 else {}
        if r.status_code != 200:
            err = err or f"post search answered {r.status_code}"
        for p in d.get("posts", []):
            img = p.get("link_url") or ""
            thumb = img if re.search(r"\.(jpe?g|png|gif|webp)(\?|$)", img) else ""
            text.append({"title": str(p.get("title", ""))[:160], "link": https(p.get("url")), "sub": "r/" + str(p.get("subreddit", "")),
                         "text": (str(p.get("text") or "")[:180] or f"{p.get('upvotes', 0)} upvotes · {p.get('comments', 0)} comments"),
                         "thumb": https(thumb), "image": https(thumb), "video": bool(p.get("is_video")), "source": "r/" + str(p.get("subreddit", ""))})
    except Exception as e:
        err = (type(e).__name__ + ": " + str(e))[:150]
    DIAG["redditapis"] = err or "ok"
    return media, text, err


def redlib_search(q, n=30):
    """Reddit posts with thumbnails from public Redlib viewers. Skips any that block automated visits."""
    for inst in REDLIBS:
        try:
            r = httpx.get(inst + "/search", params={"q": q, "type": "link", "sort": "relevance"}, headers=UA, timeout=10, follow_redirects=True)
            if r.status_code != 200 or 'class="post' not in r.text:
                DIAG["redlib_" + inst.split("//")[-1]] = f"status {r.status_code}"
                continue
            doc = lxml_html.fromstring(r.text)
        except Exception as e:
            DIAG["redlib_" + inst.split("//")[-1]] = (type(e).__name__ + ": " + str(e))[:120]
            continue
        media, text = [], []
        for post in doc.find_class("post")[:n]:
            t = next(iter(post.find_class("post_title")), None)
            a_el = None if t is None else next((x for x in t.iter("a") if "/comments/" in (x.get("href") or "")), None)
            if a_el is None:
                continue
            path = a_el.get("href").split("?")[0]
            sub = next(iter(post.find_class("post_subreddit")), None)
            img = next((i.get("src") for i in post.iter("img") if "/preview/" in (i.get("src") or "") or "/thumb/" in (i.get("src") or "") or "/img/" in (i.get("src") or "")), "")
            thumb = (inst + img) if img.startswith("/") else img
            item = {"title": a_el.text_content().strip()[:160], "link": "https://www.reddit.com" + path, "sub": (sub.text_content().strip() if sub is not None else ""),
                    "text": "", "image": https(thumb), "thumb": https(thumb), "video": bool(post.find_class("post_media_video")), "source": "Reddit"}
            (media if item["thumb"] else text).append(item)
        if media or text:
            return media, text
    return [], []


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
    adv = adv_of(body)
    if adv.get("on"):
        qs = [with_ops(x, adv, site=False) for x in qs]
    if adv.get("nsfw") and any(MINOR_RE.search(x.replace("_", " ").replace("-", " ")) for x in qs):
        return JSONResponse({"error": "NSFW mode can't be used for anything involving minors."}, 400)
    if body.get("extensive"):
        if limited(client_ip(req), "redditapis", 30):
            return JSONResponse({"error": "Too many extensive searches. Try again in an hour."}, 429)
        media, rtext, err = await asyncio.to_thread(redditapis_search, qs[0], 60)
        if not media and not rtext:
            return JSONResponse({"error": "Extensive search found nothing" + (" (" + err + ")" if err else "")}, 502 if err else 200)
        return {"posts": rtext[:25], "images": media[:60], "source": "extensive search (redditapis, 2 credits)"}
    media, rtext = await asyncio.to_thread(reddit_media, qs[0], 50)
    if media or rtext:   # Reddit's own search worked
        return {"posts": rtext[:20], "images": media[:40], "source": "Reddit search"}
    media, rtext = await asyncio.to_thread(redlib_search, qs[0], 40)
    if media or rtext:   # a Redlib viewer answered (Reddit's own results, with thumbnails)
        return {"posts": rtext[:20], "images": media[:40], "source": "Reddit search (via Redlib)"}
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
    parse_logins(body)
    base = str(body.get("url", ""))[:500]
    p = urlparse(base)
    if p.scheme not in ("http", "https") or not p.hostname or not public_host(base):
        return JSONResponse({"error": "Address not allowed"}, 400)
    root = f"{p.scheme}://{p.netloc}"
    upload = None
    async with login_client(timeout=10) as http:
        try:
            page = await http.get(base, headers=UA, follow_redirects=True)
            if public_host(str(page.url)):
                upload = find_upload_form(page.text[:3_000_000], str(page.url))
        except Exception:
            upload = None
    async with login_client(timeout=10, limits=httpx.Limits(max_connections=6)) as http:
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


# ---------- Forums: search any forum with its own search (Discourse, Flarum, phpBB, XenForo, Invision, vBulletin, MyBB...) ----------
VIDEO_HINT = re.compile(r"(vk\.com/video|vkvideo\.ru|youtube\.com|youtu\.be|vimeo\.com|\.mp4|\.webm|rutube|tiktok\.com|streamable|video)", re.I)


def first_img(html_text, base):
    try:
        doc = lxml_html.fromstring(html_text or "<p></p>")
    except Exception:
        return ""
    for img in doc.iter("img"):
        src = img.get("src") or img.get("data-src") or ""
        if src and not src.startswith("data:") and not BAD_IMG.search(src):
            return https(urljoin(base, src))
    return ""


async def detect_forum(http, url):
    """Work out which forum software a site runs, by looking at its pages and its public APIs."""
    p = urlparse(url)
    root = f"{p.scheme}://{p.netloc}"
    path = p.path.rstrip("/")
    sub = re.split(r"/(latest|top|new|c|t|d|tags?|u|search|categories|threads|forums?|topic|viewtopic|showthread|index\.php|.*\.php)(/|$)", path)[0] if path else ""
    base = root + sub
    for b in dict.fromkeys([base, root]):
        try:
            r = await http.get(b + "/site.json", headers=UA, follow_redirects=True)
            if r.status_code == 200 and "categories" in r.text[:200000]:
                return {"kind": "discourse", "base": b}
        except Exception:
            pass
    try:
        r = await http.get(base + "/api", headers=UA, follow_redirects=True)
        if r.status_code == 200 and '"forums"' in r.text[:2000]:
            return {"kind": "flarum", "base": base}
    except Exception:
        pass
    try:
        r = await http.get(url, headers=UA, follow_redirects=True)
        t = r.text[:400000].lower()
    except Exception:
        t = ""
    if "phpbb" in t or "viewforum.php" in t:
        return {"kind": "phpbb", "base": base}
    if "xenforo" in t or "data-xf-init" in t:
        return {"kind": "xenforo", "base": base}
    if "invisioncommunity" in t or "ipsapp" in t or "ips_" in t:
        return {"kind": "invision", "base": base}
    if "vbulletin" in t:
        return {"kind": "vbulletin", "base": base}
    if "mybb" in t:
        return {"kind": "mybb", "base": base}
    return {"kind": "generic", "base": base, "host": p.hostname.replace("www.", "")}


def html_rows(text, base, title_cls, n=30):
    """Pick thread/topic links out of a forum search results page."""
    try:
        doc = lxml_html.fromstring(text)
    except Exception:
        return []
    out, seen = [], set()
    els = doc.find_class(title_cls) if title_cls else []
    for el in els:
        a_el = el if el.tag == "a" else next(el.iter("a"), None)
        if a_el is None or not a_el.get("href"):
            continue
        link = urljoin(base, a_el.get("href"))
        if link in seen:
            continue
        seen.add(link)
        anc = list(el.iterancestors())[:6]
        row = next((x for x in anc if x.tag in ("li", "tr", "article")), None)
        if row is None:
            row = next((x for x in anc if len(x.text_content()) > len(a_el.text_content()) + 20), el)
        snippet = re.sub(r"\s+", " ", row.text_content()).strip()[:240]
        img = next((urljoin(base, i.get("src")) for i in row.iter("img") if i.get("src") and not BAD_IMG.search(i.get("src")) and not i.get("src").startswith("data:")), "")
        out.append({"title": a_el.text_content().strip()[:160], "link": https(link) or link, "text": snippet, "thumb": https(img)})
        if len(out) >= n:
            break
    return out


async def forum_search(http, forum, q, tags):
    kind, base = forum.get("kind", "generic"), forum.get("base", "")
    if not public_host(base or "https://" + forum.get("host", "")):
        return []
    query = (q + " " + " ".join("tags:" + t for t in tags)).strip() if kind == "discourse" else (q + " " + " ".join(tags)).strip()
    try:
        if kind == "discourse":
            r = await http.get(base + "/search.json", params={"q": query}, headers=UA)
            d = r.json()
            topics = {t["id"]: t for t in d.get("topics", [])}
            out = []
            for p in d.get("posts", [])[:40]:
                t = topics.get(p.get("topic_id"), {})
                out.append({"title": t.get("title") or p.get("blurb", "")[:80], "link": f"{base}/t/{t.get('slug', 'topic')}/{p.get('topic_id')}/{p.get('post_number', 1)}",
                            "text": p.get("blurb", "")[:240], "thumb": https(t.get("image_url") or ""), "tags": [str(x.get("name", x)) if isinstance(x, dict) else str(x) for x in (t.get("tags") or [])]})
            return out
        if kind == "flarum":
            r = await http.get(base + "/api/discussions", params={"filter[q]": query, "include": "firstPost,tags", "page[limit]": 30}, headers=UA)
            d = r.json()
            inc = {(x["type"], x["id"]): x for x in d.get("included", [])}
            out = []
            for disc in d.get("data", []):
                at = disc.get("attributes", {})
                fp = ((disc.get("relationships", {}).get("firstPost") or {}).get("data") or {})
                html_c = (inc.get(("posts", fp.get("id")), {}).get("attributes", {}) or {}).get("contentHtml", "")
                tg = [inc.get(("tags", t["id"]), {}).get("attributes", {}).get("name", "") for t in ((disc.get("relationships", {}).get("tags") or {}).get("data") or [])]
                out.append({"title": at.get("title", ""), "link": f"{base}/d/{disc.get('id')}-{at.get('slug', '')}",
                            "text": re.sub(r"<[^>]+>", " ", html_c)[:240], "thumb": first_img(html_c, base), "tags": [t for t in tg if t]})
            return out
        if kind == "phpbb":
            r = await http.get(base + "/search.php", params={"keywords": query, "sr": "topics", "sf": "all"}, headers=UA, follow_redirects=True)
            return html_rows(r.text, str(r.url), "topictitle")
        if kind == "invision":
            r = await http.get(base + "/search/", params={"q": query, "quick": 1}, headers=UA, follow_redirects=True)
            rows = html_rows(r.text, str(r.url), "ipsStreamItem_title") or html_rows(r.text, str(r.url), "ipsContentWrapper")
            return rows
        if kind == "xenforo":   # normal search form: read its token, then submit, like a browser would
            page = await http.get(base + "/search/", headers=UA, follow_redirects=True)
            tok = re.search(r'name="_xfToken"\s+value="([^"]+)"', page.text)
            r = await http.post(base + "/search/search", data={"keywords": query, "_xfToken": tok.group(1) if tok else "", "order": "relevance"},
                                headers={**UA, "Referer": base + "/search/"}, follow_redirects=True)
            return html_rows(r.text, str(r.url), "contentRow-title")
        if kind == "vbulletin":
            r = await http.get(base + "/search", params={"q": query, "searchJSON": json.dumps({"keywords": query})}, headers=UA, follow_redirects=True)
            return html_rows(r.text, str(r.url), "topic-title") or html_rows(r.text, str(r.url), "title")
        if kind == "mybb":
            r = await http.post(base + "/search.php", data={"action": "do_search", "keywords": query, "postthread": 1, "showresults": "threads"}, headers=UA, follow_redirects=True)
            return html_rows(r.text, str(r.url), "subject_old") or html_rows(r.text, str(r.url), "subject_new")
    except Exception as e:
        DIAG["forum_" + kind] = (type(e).__name__ + ": " + str(e))[:150]
        return []
    # unknown forum software: search engines, restricted to that forum
    host = forum.get("host") or urlparse(base).hostname or ""
    rows = await asyncio.to_thread(ddgs_text, f"site:{host} {query}", 20)
    return [{"title": r["title"], "link": r["link"], "text": r["text"], "thumb": ""} for r in rows]


@app.post("/forumprobe")
async def forum_probe(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "forumprobe", 30):
        return JSONResponse({"error": "Too many tries. Try again in an hour."}, 429)
    try:
        fb = await req.json()
        url = str(fb.get("url", ""))[:500]
        parse_logins(fb)
    except Exception:
        url = ""
    if not url.startswith(("http://", "https://")) or not public_host(url):
        return JSONResponse({"error": "Address not allowed"}, 400)
    async with login_client(timeout=12) as http:
        return await detect_forum(http, url)


@app.post("/forums")
async def forums(req: Request):
    if (bad := gate(req)):
        return bad
    if limited(client_ip(req), "forums", 40):
        return JSONResponse({"error": "Too many searches. Try again in an hour."}, 429)
    try:
        body = await req.json()
    except Exception:
        body = {}
    parse_logins(body)
    q = str(body.get("q", "")).strip()[:150]
    tags = [re.sub(r"[^\w\- ]", "", str(t)).strip()[:40] for t in (body.get("tags") or [])][:5]
    tags = [t for t in tags if t]
    media = str(body.get("media", "all"))
    forums_in = (body.get("forums") or [])[:8]
    if not (q or tags) or not forums_in:
        return JSONResponse({"error": "Add a forum and type keywords or tags"}, 400)
    async with login_client(timeout=15, limits=httpx.Limits(max_connections=8)) as http:
        got = await asyncio.gather(*(forum_search(http, f, q, tags) for f in forums_in), return_exceptions=True)
    out = []
    for f, rows in zip(forums_in, got):
        rows = [] if isinstance(rows, Exception) else rows
        if media == "images":
            rows = [r for r in rows if r.get("thumb")]
        elif media == "videos":
            rows = [r for r in rows if VIDEO_HINT.search(r.get("title", "") + " " + r.get("text", "") + " " + r.get("link", ""))]
        if tags and f.get("kind") != "discourse":   # check tags in the text where the forum can't filter by tag
            tagged = [r for r in rows if all(t.lower() in (r.get("title", "") + " " + r.get("text", "") + " " + " ".join(r.get("tags", []))).lower() for t in tags)]
            rows = tagged or rows
        out.append({"name": str(f.get("name", ""))[:60] or "Forum", "kind": f.get("kind", "generic"), "results": rows[:30],
                    "error": "" if rows else ("No matching posts, even with your login (it may have expired: copy it again)" if login_for(urlparse(f.get("base") or "https://" + str(f.get("host", ""))).hostname) else "No matching posts. If this forum needs an account to search, add your login under Your logins")})
    # best overall: take turns between forums; the AI orders them when it can
    best, i = [], 0
    while len(best) < 30 and any(i < len(f["results"]) for f in out):
        for f in out:
            if i < len(f["results"]):
                best.append({**f["results"][i], "forum": f["name"]})
        i += 1
    if (GEMINI_KEY or OPENROUTER_KEY or GROQ_KEY) and len(best) > 3:
        try:
            listing = "\n".join(f"{n}. {b['title']} | {b.get('text', '')[:140]}" for n, b in enumerate(best, 1))
            async with login_client(timeout=30) as http:
                txt = await gemini_raw(http, 'Rank forum search results by how well they match the user\'s keywords and tags. Reply ONLY JSON {"order":[numbers best first, only relevant ones]}',
                                       f"Keywords: {q}\nTags: {', '.join(tags)}\nMedia: {media}\nResults:\n{listing}", 300)
            m = re.search(r"\{[\s\S]*\}", txt)
            order = [int(x) for x in (json.loads(m.group(0)).get("order") if m else []) if str(x).isdigit()]
            ranked = [best[n - 1] for n in order if 1 <= n <= len(best)]
            if ranked:
                best = ranked + [b for b in best if b not in ranked]
        except Exception:
            pass
    return {"best": best[:30], "forums": out}
