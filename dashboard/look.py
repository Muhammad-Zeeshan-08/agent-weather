"""
dashboard/look.py
-----------------
The look of the page: the weather bulletin of an old TV evening. Dark blue screen, yellow titles, orange stripe.

Only HTML and CSS, no data. The rest of the page stays light and calm, because it must be easy to read for everybody:
large letters, dark text, and a word next to every colour.
"""
from __future__ import annotations

from base64 import b64encode
from html import escape

NAVY, YELLOW, ORANGE, INK = "#17216b", "#ffe14a", "#ee7a2b", "#14183a"

# air quality word -> background of its label (the text on it is always dark)
AIR = {"good": "#b4e3a0", "moderate": "#ffe27a", "sensitive": "#ffbe78", "unhealthy": "#ff9f97", "very": "#d9b0ea",
       "hazardous": "#cf9fae"}
LEVEL = {1: "#ffe27a", 2: "#ffbe78", 3: "#ff9f97", 4: "#d9b0ea"}

GO_OUT = {None: "#d5d9ea", 0: "#b4e3a0", **LEVEL}      # answer to "Is it safe to go outside?"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@400;600;700&family=Noto+Nastaliq+Urdu:wght@400;700&family=Righteous&display=swap');
html {font-size: SIZEpx}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button {font-family: 'Lexend', 'Segoe UI', sans-serif}
[data-testid="stMainBlockContainer"] {max-width: 1120px; padding-top: 3.2rem}
[data-testid="stHeader"] {background: transparent}
[data-testid="stRadio"] [role="radiogroup"] {gap: .45rem}
[data-testid="stRadio"] [role="radiogroup"] label {background: #fff; border: 2px solid #17216b; border-radius: 4px;
  padding: .35rem .85rem; margin: 0; min-height: 2.6rem; align-items: center; cursor: pointer}
[data-testid="stRadio"] [role="radiogroup"] label div:has(+ [data-testid="stMarkdownContainer"]) {display: none}
[data-testid="stRadio"] [role="radiogroup"] label p {color: #17216b; font-weight: 600}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {background: #17216b}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {color: #ffe14a}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:focus-visible) {outline: 3px solid #ee7a2b; outline-offset: 2px}

[data-testid="stCaptionContainer"] {color: #3d456f !important; opacity: 1 !important}
[data-testid="stCheckbox"] label p {white-space: normal !important; overflow: visible !important; text-overflow: clip !important}

.aw, .aw div, .aw span, .aw b, .aw strong {font-family: 'Lexend', 'Segoe UI', sans-serif}
.aw {color: #14183a; line-height: 1.5}
.aw[dir=rtl] {text-align: right}
.aw * {box-sizing: border-box}
.aw img {display: block}
.aw[dir=rtl], .aw[dir=rtl] * {font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', 'Urdu Typesetting', serif !important; line-height: 2.1}
.aw bdi, .aw[dir=rtl] bdi {font-family: 'Lexend', 'Segoe UI', sans-serif !important; line-height: 1.3}

.tv {background: #0c1240; border-radius: 26px; padding: 14px}
.screen {background: linear-gradient(180deg, #1b2a8f 0%, #27308f 55%, #4a2f86 100%); border-radius: 16px; overflow: hidden; color: #fff; position: relative}
.screen:after {content: ''; position: absolute; inset: 0; pointer-events: none;
  background: repeating-linear-gradient(0deg, rgba(0,0,0,.09) 0 1px, transparent 1px 4px)}
.top {display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; padding: .8rem 1.4rem;
  background: #101859; border-bottom: 5px solid #ee7a2b}
.aw .top .brand.brand, .aw[dir=rtl] .top .brand.brand {font-family: 'Righteous', 'Lexend', sans-serif !important; font-size: 1.6rem; color: #ffe14a; line-height: 1.2 !important}
.clock {font-size: 1.05rem}
.body {display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 1.6rem; padding: 1.5rem 1.4rem}
.place {font-size: 1.9rem; font-weight: 700; color: #ffe14a; line-height: 1.2}
.big {display: flex; align-items: center; gap: 1.1rem; margin: .5rem 0}
.big b {font-size: 5rem; line-height: 1; font-weight: 700}
.sky {font-size: 1.3rem; font-weight: 600}
.soft {color: #d5dbff}
.row {display: grid; grid-template-columns: 9.2rem 1fr; gap: .2rem 1rem; align-items: baseline; padding: .5rem 0; border-bottom: 1px solid rgba(255,255,255,.22)}
.row:last-child {border: 0}
.row span:first-child {color: #ffe14a; font-weight: 600}
.row strong {font-size: 1.2rem; margin-inline-end: .4rem}
.tag {display: inline-block; color: #14183a; border-radius: 4px; padding: .05rem .55rem; font-weight: 600}
.bar {background: #ee7a2b; color: #14183a; font-weight: 600; padding: .6rem 1.4rem}

.title {display: flex; margin: 2rem 0 .8rem}
.title h2 {background: #17216b; color: #ffe14a; font-size: 1.3rem; font-weight: 700; padding: .35rem 1.1rem; margin: 0; border-inline-end: 10px solid #ee7a2b}
.go {background: #fff; border: 1px solid #c3cae6; border-inline-start: 14px solid; border-radius: 6px; padding: .9rem 1.2rem; margin-bottom: 1rem}
.aw .go h2 {font-size: 1.1rem; font-weight: 600; color: #3d456f; margin: 0; padding: 0}
.go .a {display: inline-block; font-size: 1.8rem; font-weight: 700; line-height: 1.3; border-radius: 4px; padding: .1rem .7rem; margin: .3rem 0 .5rem}
.aw[dir=rtl] .go .a {line-height: 2}
.go p {margin: 0 0 .25rem; max-width: 80ch}
.cards {display: grid; gap: .8rem; grid-template-columns: repeat(auto-fit, minmax(10.4rem, 1fr))}
.card {background: #fff; border: 1px solid #c3cae6; border-radius: 6px; padding: .9rem 1rem}
.card .q {color: #3d456f}
.card .a {font-size: 1.3rem; font-weight: 700; line-height: 1.35}
.card .why {color: #3d456f; font-size: .92rem}
.alert {background: #fff; border: 1px solid #c3cae6; border-radius: 6px; margin-bottom: .8rem; overflow: hidden}
.alert .head {padding: .6rem 1rem; display: flex; flex-wrap: wrap; gap: .2rem 1.2rem; align-items: baseline}
.alert .head b {font-size: 1.2rem}
.alert .who {display: grid; gap: .8rem 1.4rem; padding: .9rem 1rem; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr))}
.alert .who b {display: block; color: #17216b}
.fine {background: #e1f3d9; border: 1px solid #9ccf87; border-radius: 6px; padding: .8rem 1rem; font-weight: 600}
.strip {display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); background: #1f2c8c; color: #fff; border-radius: 6px; overflow: hidden}
.hour {padding: .8rem .3rem; text-align: center; border-inline-end: 1px solid rgba(255,255,255,.2)}
.hour img {margin: .3rem auto}
.hour .h {color: #ffe14a; font-weight: 600}
.hour .t {font-size: 1.45rem; font-weight: 700}
.hour .tag {font-size: .8rem; margin-top: .3rem}
.news {background: #fff; border: 1px solid #c3cae6; border-top: 6px solid #17216b; border-radius: 0 0 6px 6px; padding: 1.1rem 1.4rem; margin-bottom: 1rem}
.news h3 {font-size: 1.3rem; margin: 0 0 .5rem; padding: 0}
.news p {max-width: 70ch; margin: 0 0 .8rem; font-size: 1.05rem}
.small {color: #3d456f; font-size: .92rem}
@media (max-width: 760px) {
  .tv {padding: 7px; border-radius: 16px} .screen {border-radius: 11px}
  .body {grid-template-columns: minmax(0, 1fr); gap: .8rem; padding: 1.1rem 1rem} .top, .bar {padding-inline: 1rem}
  .big b {font-size: 4rem} .strip {grid-template-columns: repeat(4, minmax(0, 1fr))} .row {grid-template-columns: 7.4rem 1fr}
  .hour {border-bottom: 1px solid rgba(255,255,255,.2)}
  .cards {grid-template-columns: repeat(2, minmax(0, 1fr))}
}
</style>
"""

# ---------------------------------------------------------------- pictures, drawn as simple as on an old TV weather map
_LINE = "stroke='#14183a' stroke-width='3' stroke-linejoin='round' stroke-linecap='round'"
_CLOUD = f"<path d='M18 50a11 11 0 0 1 1-22 15 15 0 0 1 28-3 12 12 0 0 1 2 25z' fill='#fff' {_LINE}/>"
_SUN = (f"<g {_LINE}><path d='M32 6v7M32 51v7M6 32h7M51 32h7M14 14l5 5M45 45l5 5M50 14l-5 5M19 45l-5 5' stroke='#ee7a2b' stroke-width='5'/>"
        "<circle cx='32' cy='32' r='13' fill='#ffe14a'/></g>")
PICTURES = {
    "sun": _SUN,
    "moon": f"<path d='M40 10a23 23 0 1 0 14 32 19 19 0 0 1-14-32z' fill='#ffe14a' {_LINE}/>",
    "rain": f"<g transform='translate(0 -8)'>{_CLOUD}</g><path d='M22 48l-4 9M34 48l-4 9M46 48l-4 9' stroke='#58b6ff' stroke-width='5' stroke-linecap='round'/>",
    "smog": f"<g transform='translate(0 -10)'>{_CLOUD.replace('#fff', '#c9c3b8')}</g><path d='M10 48h34M20 56h34' stroke='#c9a26b' stroke-width='5' stroke-linecap='round'/>",
    "umbrella": f"<path d='M32 12v38a6 6 0 0 0 12 0' fill='none' {_LINE}/><path d='M7 34a25 25 0 0 1 50 0q-6-6-12.500 0-6-6-12.500 0-6-6-12.500 0-6-6-12.500 0z' fill='#ee7a2b' {_LINE}/>",
    "mask": f"<path d='M14 28q-9 0-7 9 2 8 11 8M50 28q9 0 7 9-2 8-11 8' fill='none' {_LINE}/><path d='M13 24q19-9 38 0v14q-4 13-19 14-15-1-19-14z' fill='#bfe0f7' {_LINE}/><path d='M21 33h22M22 40h20' {_LINE}/>",
    "coat": f"<path d='M22 10l-14 9 4 34h9V33v21h22V33v20h9l4-34-14-9-10 7z' fill='#6f8cf0' {_LINE}/><path d='M32 17v37' {_LINE}/>",
    "air": f"<path d='M8 24h32a7 7 0 1 0-7-7M8 34h42a7 7 0 1 1-7 7M8 44h22' fill='none' stroke='#2b6fd4' stroke-width='5' stroke-linecap='round'/>",
}


def picture(name: str, size: float) -> str:
    """An <img> with an empty alt text: the word next to it says the same."""
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>{PICTURES[name]}</svg>"
    return f"<img alt='' style='width:{size}rem;height:{size}rem' src='data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}'>"


def css(large: bool) -> str:
    return CSS.replace("SIZE", "20" if large else "16")


def block(html: str, lang: str = "en") -> str:
    return f"<div class='aw' lang='{lang}' dir='{'rtl' if lang == 'ur' else 'ltr'}'>{html}</div>"


def title(text: str) -> str:
    return f"<div class='title'><h2>{escape(text)}</h2></div>"


def number(text) -> str:
    """Numbers and units keep their left-to-right order inside Urdu text."""
    return f"<bdi>{escape(str(text))}</bdi>"


def tag(text: str, colour: str) -> str:
    return f"<span class='tag' style='background:{colour}'>{escape(text)}</span>"


def tv(place: str, sky: str, icon: str, big: str, note: str, rows: list[tuple[str, str, str]], bar: str, clock: str) -> str:
    """The TV screen. rows = (label, value, html behind it)"""
    lines = "".join(f"<div class='row'><span>{escape(a)}</span><span><strong>{number(b)}</strong> {c}</span></div>" for a, b, c in rows)
    return (f"<div class='tv'><div class='screen'><div class='top'><div class='brand'>AgentWeather</div><div class='clock'>{escape(clock)}</div></div>"
            f"<div class='body'><div><div class='place'>{escape(place)}</div><div class='big'>{picture(icon, 6)}<b><bdi>{escape(big)}</bdi></b></div>"
            f"<div class='sky'>{escape(sky)}</div><div class='soft'>{escape(note)}</div></div><div>{lines}</div></div>"
            f"<div class='bar'>{bar}</div></div></div>")


def go_out(question: str, level: int | None, answer: str, lines: list[str]) -> str:
    """The first thing on the page. The last line is the small print."""
    colour = GO_OUT[level]
    text = "".join(f"<p>{escape(line)}</p>" for line in lines[:-1])
    return (f"<div class='go' style='border-inline-start-color:{colour}'><h2>{escape(question)}</h2>"
            f"<div class='a' style='background:{colour}'>{escape(answer)}</div>{text}<p class='small'>{escape(lines[-1])}</p></div>")


def card(icon: str, question: str, answer: str, why: str) -> str:
    return (f"<div class='card'>{picture(icon, 2.6)}<div class='q'>{escape(question)}</div><div class='a'>{escape(answer)}</div>"
            f"<div class='why'>{escape(why)}</div></div>")


def alert(words: dict, level: int, until: str, worst: str, groups: list[tuple[str, str]]) -> str:
    who = "".join(f"<div><b>{escape(name)}</b>{escape(words[key])}</div>" for key, name in groups)
    return (f"<div class='alert'><div class='head' style='background:{LEVEL[level]}'><b>{escape(words['title'])}</b>"
            f"<span>{escape(worst)}</span><span>{escape(until)}</span></div><div class='who'>{who}</div></div>")


def hour(name: str, icon: str, temperature: str, rain: str, air: str, colour: str) -> str:
    return (f"<div class='hour'><div class='h'>{escape(name)}</div>{picture(icon, 2.6)}<div class='t'>{number(temperature)}</div>"
            f"<div>{number(rain)}</div>{tag(air, colour) if air else ''}</div>")


def news(headline: str, paragraphs: list[str], note: str) -> str:
    text = "".join(f"<p>{escape(p)}</p>" for p in paragraphs)
    return f"<div class='news'><h3>{escape(headline)}</h3>{text}<div class='small'>{escape(note)}</div></div>"
