"""Opens a property page in a background headless browser and keeps what holds its data: every JSON response the
page loads from its backend (what the Network tab shows), JSON embedded in the page, its text and its images.
The result goes to listing_extract, which maps it into ACOT's create-project form."""

import ipaddress
import json
import re
import socket
from urllib.parse import urlparse

from playwright.async_api import async_playwright

KEYWORDS = re.compile(r"price|bedroom|bathroom|sqft|size|area|amenit|developer|latitude|lng|lon\b|floor.?plan|photo|image|community|location", re.I)
IMAGE_URL = re.compile(r"https?:(?:\\?/){2}[^\"'\s<>\\]+?\.(?:jpe?g|png|webp)(?:\?[^\"'\s<>\\]*)?", re.I)
NOT_PHOTO = re.compile(r"\.svg(?:$|\?)|(?:^|[/_.-])(logo|icon|favicon|avatar|sprite|placeholder|flag|badge|spinner|loader)(?:[/_.-]|$)", re.I)


class PageCaptureError(RuntimeError):
    """The page couldn't be opened; the message is safe to show."""


def _private_host(host: str) -> bool:
    """Localhost, private networks and cloud metadata are never opened, whatever the link says."""
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, 443)}
    except socket.gaierror:
        return True
    return any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses)


def _score(body: str) -> int:
    return len(KEYWORDS.findall(body[:200_000]))


async def capture(url: str, timeout_ms: int = 45_000) -> dict:
    parsed = urlparse(url)
    if parsed.scheme != "https" or _private_host(parsed.hostname or ""):
        raise PageCaptureError("Only public https links can be imported.")

    network: list[tuple[int, str]] = []
    images: list[str] = []
    checked: dict[str, bool] = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        try:
            page = await (await browser.new_context(locale="en-US", viewport={"width": 1366, "height": 900})).new_page()

            async def route(r):
                host = urlparse(r.request.url).hostname or ""
                if host not in checked:
                    checked[host] = _private_host(host)
                if checked[host]:
                    return await r.abort()
                # Image bytes aren't needed, only their addresses; skipping them makes the page load faster.
                if r.request.resource_type in ("image", "media", "font"):
                    if r.request.resource_type == "image" and r.request.url.startswith("https:"):
                        images.append(r.request.url)
                    return await r.abort()
                await r.continue_()

            async def on_response(r):
                if r.request.resource_type not in ("xhr", "fetch") or r.status != 200 or "json" not in r.headers.get("content-type", ""):
                    return
                try:
                    body = await r.text()
                except Exception:
                    return
                if 100 < len(body) < 3_000_000 and _score(body):
                    network.append((_score(body), body))

            await page.route("**/*", route)
            page.on("response", on_response)
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            except Exception as exc:
                raise PageCaptureError("The page didn't open. Check the link.") from exc
            # Some sites first answer with a short check page that reloads into the listing by itself; give it time.
            for _ in range(3):
                try:
                    await page.wait_for_load_state("networkidle", timeout=10_000)
                except Exception:
                    pass
                if len(await page.inner_text("body")) > 500:
                    break
                await page.wait_for_timeout(3_000)
            if len(await page.inner_text("body")) <= 500 or re.search(r"security check|request blocked|access denied|incapsula|captcha|you have been blocked|attention required|just a moment", await page.title() + (await page.inner_text("body"))[:500], re.I):
                raise PageCaptureError("This site blocks automatic reading, so ACOT can't import from it. Fill the form by hand.")
            # Galleries, lazy-loaded images and price widgets often load on scroll.
            for y in (1200, 2600, 4200):
                await page.mouse.wheel(0, y)
                await page.wait_for_timeout(400)
            try:
                await page.wait_for_load_state("networkidle", timeout=8_000)
            except Exception:
                pass

            # Unit-type / bedroom / floor-plan tabs often hide the other options until clicked.
            tab_texts: list[str] = []
            try:
                tabs = page.locator("button, [role='tab'], summary")
                tab_count = min(await tabs.count(), 80)
                clicked = 0
                seen_labels: set[str] = set()
                for idx in range(tab_count):
                    if clicked >= 12:
                        break
                    el = tabs.nth(idx)
                    try:
                        if not await el.is_visible():
                            continue
                        label = re.sub(r"\s+", " ", (await el.inner_text() or "").strip())
                        if not label or len(label) > 40 or label.lower() in seen_labels:
                            continue
                        if not re.search(r"^(?:studio|[1-6]\s*(?:\+\s*)?(?:bed|br|bhk|bedroom)s?|penthouse|townhouse|villa|floor\s*plan|unit\s*type)s?\b", label, re.I):
                            continue
                        seen_labels.add(label.lower())
                        await el.click(timeout=1500)
                        clicked += 1
                        await page.wait_for_timeout(250)
                        snap = await page.inner_text("body")
                        if snap:
                            tab_texts.append(f"[{label}]\n" + re.sub(r"\n\s*\n+", "\n", snap)[:4000])
                    except Exception:
                        continue
            except Exception:
                pass

            embedded = await page.evaluate(
                """() => {
                  const out = [...document.querySelectorAll('script[type*="json"], script#__NEXT_DATA__')].map(s => s.textContent || '');
                  for (const k of Object.keys(window)) if (/^__\\w+__$/.test(k)) { try { out.push(JSON.stringify(window[k])) } catch (e) {} }
                  return out;
                }"""
            )
            meta = await page.evaluate(
                """() => Object.fromEntries([...document.querySelectorAll('meta[property^="og:"], meta[name="description"], meta[name="twitter:image"]')]
                    .map(m => [m.getAttribute('property') || m.getAttribute('name'), (m.content || '').slice(0, 500)]))"""
            )
            img_tags = await page.evaluate(
                """() => {
                  const out = [];
                  const abs = (raw) => {
                    if (!raw || raw.startsWith('data:')) return '';
                    try { return new URL(raw.trim(), location.href).href; } catch { return ''; }
                  };
                  const bestSrcset = (ss) => {
                    if (!ss) return '';
                    const parts = ss.split(',').map(s => s.trim()).filter(Boolean);
                    let best = '';
                    let bestW = -1;
                    for (const part of parts) {
                      const [u, desc] = part.split(/\\s+/);
                      const w = desc && desc.endsWith('w') ? parseInt(desc, 10) : 0;
                      if (w >= bestW) { bestW = w; best = u; }
                    }
                    return abs(best || parts[parts.length - 1]?.split(/\\s+/)[0] || '');
                  };
                  for (const img of document.images) {
                    for (const attr of ['currentSrc', 'src']) {
                      const u = abs(img[attr]);
                      if (u) out.push(u);
                    }
                    for (const attr of ['data-src', 'data-lazy-src', 'data-original', 'data-url']) {
                      const u = abs(img.getAttribute(attr));
                      if (u) out.push(u);
                    }
                    const ss = bestSrcset(img.getAttribute('srcset') || img.getAttribute('data-srcset'));
                    if (ss) out.push(ss);
                  }
                  for (const s of document.querySelectorAll('picture source')) {
                    const ss = bestSrcset(s.getAttribute('srcset') || s.getAttribute('data-srcset'));
                    if (ss) out.push(ss);
                  }
                  for (const el of document.querySelectorAll('[style*="background-image"]')) {
                    const m = (el.getAttribute('style') || '').match(/url\\(["']?([^"')]+)["']?\\)/i);
                    if (m) { const u = abs(m[1]); if (u) out.push(u); }
                  }
                  return out;
                }"""
            )
            title = await page.title()
            text = await page.inner_text("body")
        finally:
            await browser.close()

    embedded = [e for e in embedded if e]  # JSON.stringify gives undefined (None) for functions on window
    ld = [e for e in embedded if '"@context"' in e or '"@type"' in e]
    state = sorted((e for e in embedded if e not in ld and _score(e)), key=_score, reverse=True)
    api = [body for _, body in sorted(network, key=lambda x: x[0], reverse=True)]
    # Most useful first: schema.org data, then the site's own API answers, then app state embedded in the page.
    data = "\n".join(ld + api + state)

    raw_found = [
        meta.get("og:image:secure_url", ""),
        meta.get("og:image", ""),
        meta.get("twitter:image", ""),
        *img_tags,
        *images,
        *(m.replace("\\/", "/") for m in IMAGE_URL.findall(data)),
    ]
    seen: dict[str, None] = {}
    for u in raw_found:
        if not u:
            continue
        cleaned = u.replace("&amp;", "&").strip()
        if cleaned.startswith("http://"):
            cleaned = "https://" + cleaned[len("http://"):]
        if cleaned.startswith("https://") and not NOT_PHOTO.search(cleaned):
            seen.setdefault(cleaned, None)

    body_text = re.sub(r"\n\s*\n+", "\n", text)
    if tab_texts:
        extra_lines: list[str] = []
        seen_lines = set(body_text.splitlines())
        for chunk in tab_texts:
            for line in chunk.splitlines():
                if line not in seen_lines:
                    seen_lines.add(line)
                    extra_lines.append(line)
        if extra_lines:
            body_text = body_text + "\n" + "\n".join(extra_lines)

    return {
        "url": url,
        "title": title[:300],
        "meta": meta,
        "data": data[:60_000],
        "text": body_text[:20_000],
        "images": list(seen)[:150],
        "jsonResponses": len(network),
    }


if __name__ == "__main__":  # python -m app.intelligence.page_capture <url>: what the AI would get, without calling it
    import asyncio
    import sys

    out = asyncio.run(capture(sys.argv[1]))
    print(json.dumps({**out, "data": out["data"][:600], "text": out["text"][:400], "images": out["images"][:5], "imageCount": len(out["images"])}, indent=1, ensure_ascii=False))
