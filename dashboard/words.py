"""
dashboard/words.py
------------------
Every word of the public weather page, in English and in Urdu, and the small rules that turn numbers into words.

People should not need to know what an AQI of 160 means. So each number gets a plain word, and the page answers
the questions of a normal morning: do I need an umbrella, a mask, warm clothes?
"""
from __future__ import annotations

import pandas as pd

from src.agents.hazards import ADVICE, RULES
from src.agents.state import local_time

LANGUAGES = {"en": "English", "ur": "اردو"}

TEXT = {
    "en": {
        "now": "Measured at {time}", "forecast_at": "Forecast for {time}", "coming": "The next 24 hours",
        "warmest": "warmest", "coldest": "coldest",
        "temperature": "Temperature", "air": "Air quality", "rain": "Chance of rain", "humidity": "Humidity",
        "sun": "Sun (UV)", "wind": "Wind", "to": "to", "up_to": "up to", "mostly": "mostly", "kmh": "km/h",
        "go_out": "Is it safe to go outside?",
        "calm": "Until {time} the forecast stays below our warning limits for air, heat, cold, sun, wind, rain and humidity.",
        "unsure": "New data is late or some hours are missing, so please do not rely on this page alone.",
        "basis": "This answer comes from the fixed warning limits of this page. It is a forecast and not medical advice.",
        "needs": "What do I need today?", "umbrella": "Umbrella", "mask": "Face mask", "clothes": "Warm clothes",
        "cream": "Sun cream", "outside": "Cleanest air outside", "until": "{a} to {b}",
        "yes": "Yes", "no": "No", "maybe": "Maybe",
        "alerts": "Warnings", "no_alert": "No danger is expected in the next 24 hours.",
        "alert_until": "Until {time}", "worst": "Worst around {time}: {value}",
        "public": "Everyone", "sensitive": "Children, older or ill people", "outdoor": "People who work outside",
        "steps": "Hour by hour", "steps_note": "One box = the forecast for that hour. The percentage is the chance of rain.",
        "chart": "See it as a chart", "choose": "Show me", "measured": "measured", "expected": "forecast",
        "chart_note": "Grey = already measured. Blue = forecast. The dashed line is now. All times are Pakistan time.",
        "report": "The weather report", "by_llm": "Written {time} by a language model. Its numbers were checked against the forecast.",
        "by_template": "Written {time} from the forecast.",
        "help": "What do these words mean?", "table": "All hours as a table",
        "empty": "There is no forecast for the next 24 hours yet. It appears after the next run of the agents.",
        "late": "This forecast is from {time}. New data is late, so please be careful with it.",
        "official": "This is a student project and not an official warning service. For official warnings see the "
                    "Pakistan Meteorological Department. Data: Open-Meteo and OpenWeather.",
    },
    "ur": {
        "now": "پیمائش: {time}", "forecast_at": "پیش گوئی برائے {time}", "coming": "اگلے 24 گھنٹے",
        "warmest": "سب سے زیادہ", "coldest": "سب سے کم",
        "temperature": "درجہ حرارت", "air": "ہوا کا معیار", "rain": "بارش کا امکان", "humidity": "نمی",
        "sun": "دھوپ (یو وی)", "wind": "ہوا کی رفتار", "to": "سے", "up_to": "زیادہ سے زیادہ", "mostly": "زیادہ تر", "kmh": "کلومیٹر فی گھنٹہ",
        "go_out": "کیا باہر جانا محفوظ ہے؟",
        "calm": "{time} تک ہوا، گرمی، سردی، دھوپ، آندھی، بارش اور نمی ہماری انتباہ کی حد سے نیچے رہنے کی توقع ہے۔",
        "unsure": "نیا ڈیٹا دیر سے آ رہا ہے یا کچھ گھنٹے موجود نہیں، اس لیے صرف اس صفحے پر بھروسا نہ کریں۔",
        "basis": "یہ جواب اس صفحے کی مقررہ انتباہ کی حدوں سے بنا ہے۔ یہ پیش گوئی ہے، طبی مشورہ نہیں۔",
        "needs": "آج مجھے کیا چاہیے؟", "umbrella": "چھتری", "mask": "ماسک", "clothes": "گرم کپڑے",
        "cream": "سن کریم", "outside": "باہر سب سے صاف ہوا", "until": "{a} سے {b} تک",
        "yes": "ہاں", "no": "نہیں", "maybe": "شاید",
        "alerts": "خبردار", "no_alert": "اگلے 24 گھنٹوں میں کسی خطرے کی توقع نہیں۔",
        "alert_until": "{time} تک", "worst": "سب سے زیادہ اثر {time} کے قریب: {value}",
        "public": "سب کے لیے", "sensitive": "بچے، بزرگ اور بیمار افراد", "outdoor": "باہر کام کرنے والے",
        "steps": "گھنٹہ بہ گھنٹہ", "steps_note": "ہر خانہ اس گھنٹے کی پیش گوئی ہے۔ فیصد بارش کا امکان ہے۔",
        "chart": "چارٹ میں دیکھیں", "choose": "دکھائیں", "measured": "پیمائش", "expected": "پیش گوئی",
        "chart_note": "سرمئی = پیمائش۔ نیلا = پیش گوئی۔ نقطے دار لکیر = ابھی۔ تمام اوقات پاکستان کے مطابق ہیں۔",
        "report": "موسم کا حال", "by_llm": "", "by_template": "{time} کی پیش گوئی سے تیار کیا گیا۔",
        "help": "ان الفاظ کا کیا مطلب ہے؟", "table": "تمام گھنٹے جدول میں",
        "empty": "ابھی اگلے 24 گھنٹوں کی پیش گوئی موجود نہیں۔ کچھ دیر بعد دوبارہ دیکھیں۔",
        "late": "یہ پیش گوئی {time} کی ہے۔ نیا ڈیٹا دیر سے آ رہا ہے، اس لیے احتیاط کریں۔",
        "official": "یہ ایک طالب علم کا منصوبہ ہے، سرکاری ادارہ نہیں۔ سرکاری انتباہ کے لیے محکمہ موسمیات پاکستان دیکھیں۔ "
                    "ڈیٹا: Open-Meteo اور OpenWeather۔",
    },
}
# highest warning level of the next 24 hours -> answer to "Is it safe to go outside?". None = not enough data
GO_OUT = {
    "en": {None: "We cannot say right now", 0: "Yes, no warnings", 1: "Yes, but with care", 2: "Only with extra care",
           3: "Better avoid the worst hours", 4: "No, better stay inside"},
    "ur": {None: "ابھی کچھ نہیں کہا جا سکتا", 0: "جی ہاں، کوئی انتباہ نہیں", 1: "جی ہاں، مگر احتیاط سے", 2: "صرف خاص احتیاط کے ساتھ",
           3: "سب سے خراب گھنٹوں میں باہر نہ جائیں", 4: "نہیں، گھر کے اندر رہنا بہتر ہے"}}
COMMA = {"en": ", ", "ur": "، "}
CITY = {"en": {}, "ur": {"karachi": "کراچی", "lahore": "لاہور"}}

# upper limit -> word. The AQI limits are the US EPA categories, the UV limits are from the WHO
AQI = ((50, "good"), (100, "moderate"), (150, "sensitive"), (200, "unhealthy"), (300, "very"), (9999, "hazardous"))
AQI_WORDS = {
    "en": {"good": "Good", "moderate": "Moderate", "sensitive": "Bad for sensitive people", "unhealthy": "Unhealthy",
           "very": "Very unhealthy", "hazardous": "Hazardous"},
    "ur": {"good": "اچھی", "moderate": "مناسب", "sensitive": "حساس افراد کے لیے مضر", "unhealthy": "مضرِ صحت",
           "very": "بہت مضرِ صحت", "hazardous": "خطرناک"}}
WORDS = {
    "temperature_c": ((10, "Cold", "سرد"), (18, "Cool", "ٹھنڈا"), (28, "Mild", "خوشگوار"), (35, "Warm", "گرم"), (99, "Hot", "شدید گرم")),
    "humidity_pct": ((30, "Dry", "خشک"), (60, "Comfortable", "مناسب"), (80, "Humid", "مرطوب"), (100, "Very humid", "بہت مرطوب")),
    "uv_index": ((2, "Low", "کم"), (5, "Medium", "درمیانی"), (7, "High", "تیز"), (99, "Very high", "بہت تیز")),
    "wind_kmh": ((11, "Light", "ہلکی"), (28, "Breezy", "درمیانی"), (38, "Fresh", "تیز"), (999, "Strong", "بہت تیز")),
}
SKY = {"en": {"rain": "rain", "smog": "bad air", "dry": "dry"}, "ur": {"rain": "بارش", "smog": "آلودہ ہوا", "dry": "خشک موسم"}}

HAZARDS_UR = {"unhealthy air": "آلودہ ہوا", "heat": "شدید گرمی", "cold": "سردی", "strong sun": "تیز دھوپ", "strong wind": "تیز ہوا",
              "heavy rain": "تیز بارش", "very humid air": "بہت زیادہ نمی", "very dry air": "بہت خشک ہوا"}
SEVERITY_UR = {"advisory": "احتیاط", "warning": "انتباہ", "severe": "شدید خطرہ", "extreme": "انتہائی خطرہ"}
ADVICE_UR = {
    "unhealthy air": {
        "public": "باہر زیادہ دیر نہ رہیں اور کھڑکیاں بند رکھیں۔",
        "sensitive": "بچے، بزرگ اور دمے یا دل کے مریض گھر کے اندر رہیں اور دوا پاس رکھیں۔",
        "outdoor": "اچھی طرح فٹ ہونے والا N95 ماسک پہنیں اور اندر جا کر وقفہ کریں۔"},
    "heat": {
        "public": "بار بار پانی پئیں اور دوپہر کی دھوپ سے بچیں۔",
        "sensitive": "بزرگ، چھوٹے بچے اور حاملہ خواتین ٹھنڈے کمرے میں رہیں۔",
        "outdoor": "بھاری کام صبح سویرے کریں اور ہر گھنٹے سائے میں آرام کریں۔"},
    "cold": {
        "public": "گرم کپڑے پہنیں، خاص طور پر رات اور صبح سویرے۔",
        "sensitive": "بچوں، بزرگوں اور پھیپھڑوں کے مریضوں کو گرم رکھیں۔ بند کمرے میں کوئلہ کبھی نہ جلائیں۔",
        "outdoor": "دستانے اور گرم ٹوپی پہنیں اور گرم جگہ پر وقفہ کریں۔"},
    "strong sun": {
        "public": "دوپہر کے وقت سن کریم، ٹوپی اور دھوپ کا چشمہ استعمال کریں۔",
        "sensitive": "بچے اور حساس جلد والے افراد دوپہر کی دھوپ سے دور رہیں۔",
        "outdoor": "بازو اور گردن ڈھانپیں اور ممکن ہو تو سائے میں کام کریں۔"},
    "strong wind": {
        "public": "چھت اور بالکونی کی کھلی چیزیں باندھ دیں، پرانے درختوں اور بل بورڈز سے دور رہیں۔",
        "sensitive": "بزرگ باہر چلنے سے گریز کریں، دمے کے مریض گرد سے بچیں۔",
        "outdoor": "سیڑھی، مچان اور کرین پر کام روک دیں، چھوٹی کشتیوں میں نہ جائیں۔"},
    "heavy rain": {
        "public": "پانی سے بھری سڑکوں اور بجلی کے کھمبوں سے دور رہیں۔",
        "sensitive": "بزرگ اور چلنے میں دشواری والے افراد سفر ملتوی کر دیں۔",
        "outdoor": "باہر بجلی کا کام روک دیں، گڑھوں اور انڈر پاس سے دور رہیں۔"},
    "very humid air": {
        "public": "دھند ہو سکتی ہے۔ گاڑی آہستہ اور مدھم لائٹ کے ساتھ چلائیں۔",
        "sensitive": "دمے یا جوڑوں کے درد والے افراد خشک کمرے میں رہیں۔",
        "outdoor": "پھسلن اور کم نظر آنے سے ہوشیار رہیں۔"},
    "very dry air": {
        "public": "کافی پانی پئیں اور کھلی آگ سے احتیاط کریں۔",
        "sensitive": "دمے یا خشک آنکھوں اور جلد والے افراد کریم لگائیں اور دوا پاس رکھیں۔",
        "outdoor": "باقاعدگی سے پانی پئیں اور گرد سے بچیں۔"},
}

HELP = {
    "en": """
- **Air quality (AQI)**: how much dust and smoke is in the air. 0 to 50 is good, over 100 is bad for sensitive people, over 150 is bad for everyone.
- **Chance of rain**: 30 % means that it rains in about 3 of 10 hours like this one.
- **Humidity**: how much water is in the air. Below 30 % skin and eyes feel dry, above 80 % it feels sticky or foggy.
- **Sun (UV)**: how fast the sun burns your skin. From 3 on use sun cream, from 6 on avoid the midday sun.
- **Wind**: below 11 km/h you hardly feel it, above 38 km/h walking and riding a motorbike get difficult.
- **Measured** is what really happened. **Forecast** is a calculation and can be wrong.
""",
    "ur": """
- **ہوا کا معیار (AQI)**: ہوا میں گرد اور دھواں کتنا ہے۔ 50 تک اچھی، 100 سے اوپر حساس افراد کے لیے اور 150 سے اوپر سب کے لیے مضر۔
- **بارش کا امکان**: 30 فیصد کا مطلب ہے کہ ایسے 10 میں سے تقریباً 3 گھنٹوں میں بارش ہوتی ہے۔
- **نمی**: ہوا میں پانی کی مقدار۔ 30 فیصد سے کم ہو تو جلد خشک ہوتی ہے، 80 سے اوپر حبس یا دھند۔
- **دھوپ (یو وی)**: 3 سے اوپر سن کریم لگائیں، 6 سے اوپر دوپہر کی دھوپ سے بچیں۔
- **ہوا کی رفتار**: 38 کلومیٹر فی گھنٹہ سے اوپر پیدل چلنا اور موٹر سائیکل چلانا مشکل ہو جاتا ہے۔
- **پیمائش** وہ ہے جو واقعی ہوا۔ **پیش گوئی** حساب ہے اور غلط بھی ہو سکتی ہے۔
""",
}


def ltr(text: str) -> str:
    """Invisible marks that keep '17 °C' in this order inside an Urdu sentence."""
    return f"\u2066{text}\u2069"


def city_name(city, lang: str) -> str:
    return CITY[lang].get(city.key, city.name)


def aqi_level(value: float) -> str:
    return next(name for limit, name in AQI if round(value) <= limit)


def word(metric: str, value: float, lang: str) -> str:
    """12 °C -> 'Cool'."""
    if metric == "aqi_us":
        return AQI_WORDS[lang][aqi_level(value)]
    return next(row[1 if lang == "en" else 2] for row in WORDS[metric] if value <= row[0] or row is WORDS[metric][-1])


def when(moment, now, lang: str) -> str:
    """'3 PM today', 'صبح 7 بجے'. Shorter and easier than a date."""
    t, today = local_time(moment), local_time(now).normalize()
    days = (t.normalize() - today).days
    hour = t.hour % 12 or 12
    if lang == "ur":
        part = "رات" if t.hour < 4 or t.hour >= 19 else "صبح" if t.hour < 12 else "دوپہر" if t.hour < 16 else "شام"
        day = {0: "آج ", 1: "کل "}.get(days, f"{t:%d/%m} ")
        return f"{day}{part} {hour} بجے"
    day = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(days, f"{t:%d %b}")
    return f"{hour} {'AM' if t.hour < 12 else 'PM'} {day}"


def short_hour(moment, lang: str) -> str:
    t = local_time(moment)
    return f"{t.hour % 12 or 12} {('AM' if t.hour < 12 else 'PM') if lang == 'en' else 'بجے'}"


def go_out(hours: pd.DataFrame, hazards: list[dict], late: bool, now, lang: str) -> tuple[int | None, str, list[str]]:
    """(level, answer, sentences) for "Is it safe to go outside?". `hazards` come from the fixed rules in hazards.py, nothing
    new is calculated here. Without a hazard the answer is only "yes" if the forecast is fresh and has no missing hour."""
    t = TEXT[lang]
    last = hours.index[-1]
    expected = int((last - pd.Timestamp(now).floor("h")) / pd.Timedelta(hours=1))
    unsure = late or len(hours) < expected or bool(hours.isna().any(axis=None))
    if not hazards:
        level = None if unsure else 0
        return level, GO_OUT[lang][level], [t["unsure"] if unsure else t["calm"].format(time=when(last, now, lang)), t["basis"]]

    order = [r.hazard for r in RULES]
    hazards = sorted(hazards, key=lambda h: (-h["level"], order.index(h["hazard"])))
    lines = []
    for h in hazards:
        name = HAZARDS_UR[h["hazard"]] if lang == "ur" else h["hazard"].capitalize()
        value = ltr(f"{h['value']:g} {h['unit']}")
        lines.append(f"{name}{': ' if lang == 'ur' else '. '}{t['worst'].format(time=when(h['peak_time'], now, lang), value=value)}")
    advice = (ADVICE_UR if lang == "ur" else ADVICE)[hazards[0]["hazard"]]
    lines += [advice["public"], advice["sensitive"]] + ([t["unsure"]] if unsure else []) + [t["basis"]]
    return hazards[0]["level"], GO_OUT[lang][hazards[0]["level"]], lines


def needs(hours: pd.DataFrame, lang: str, now) -> list[tuple[str, str, str, str]]:
    """(picture, question, answer, reason) from the wide forecast table of one city: one row per hour."""
    t, comma = TEXT[lang], COMMA[lang]

    def answer(yes: bool, maybe: bool) -> str:
        return t["yes"] if yes else t["maybe"] if maybe else t["no"]

    def at(metric: str, lowest: bool = False) -> str:
        return when(hours[metric].idxmin() if lowest else hours[metric].idxmax(), now, lang)

    result = []
    if "rain_probability" in hours:
        rain, amount = hours["rain_probability"].max(), hours.get("precip_mm", pd.Series([0.0])).max()
        result.append(("umbrella", t["umbrella"], answer(rain >= .4 or amount >= 1, rain >= .15), f"{t['rain']}: {ltr(f'{rain:.0%}')}"))
    if "aqi_us" in hours:
        aqi = hours["aqi_us"].max()
        result.append(("mask", t["mask"], answer(aqi > 150, aqi > 100), f"{ltr(f'AQI {aqi:.0f}')}{comma}{at('aqi_us')}"))
    if "temperature_c" in hours:
        low = hours["temperature_c"].min()
        result.append(("coat", t["clothes"], answer(low <= 12, low <= 18), f"{ltr(f'{low:.0f} °C')}{comma}{at('temperature_c', True)}"))
    if "uv_index" in hours:
        uv = hours["uv_index"].max()
        result.append(("sun", t["cream"], answer(uv >= 6, uv >= 3), f"{ltr(f'UV {uv:.0f}')}{comma}{at('uv_index')}"))
    return result


def cleanest_hours(hours: pd.DataFrame, length: int = 3):
    """(start, end, average AQI) of the cleanest daytime hours, or None."""
    if "aqi_us" not in hours:
        return None
    local = hours.index.tz_convert("Asia/Karachi")
    day = hours["aqi_us"].where((local.hour >= 7) & (local.hour < 19))
    mean = day.rolling(length).mean()              # NaN as soon as one hour is not daytime
    if mean.notna().sum() == 0:
        return None
    end = mean.idxmin()
    return end - pd.Timedelta(hours=length - 1), end + pd.Timedelta(hours=1), float(mean.min())


def alert_words(alert: dict, lang: str) -> dict:
    """Title and texts of an alert. The template texts repeat the facts for every group, so only the advice is used."""
    if lang == "ur":
        return {"title": f"{SEVERITY_UR[alert['severity']]}: {HAZARDS_UR[alert['hazard']]}", **ADVICE_UR[alert["hazard"]]}
    texts = ADVICE[alert["hazard"]] if alert["written_by"] == "template" else alert
    return {"title": f"{alert['severity'].capitalize()}: {alert['hazard']}", **{g: texts[g] for g in ("public", "sensitive", "outdoor")}}


def urdu_report(hours: pd.DataFrame, name: str, now) -> str:
    """The report agent writes English. This is the same content for one city from fixed Urdu sentences."""
    s = []
    if "temperature_c" in hours:
        temp = hours["temperature_c"]
        s.append(f"{name} میں اگلے 24 گھنٹوں کے دوران درجہ حرارت {temp.min():.0f} سے {temp.max():.0f} ڈگری کے درمیان رہے گا۔ "
                 f"سب سے زیادہ گرمی {when(temp.idxmax(), now, 'ur')} اور سب سے زیادہ ٹھنڈ {when(temp.idxmin(), now, 'ur')} کے قریب ہوگی۔")
    if "aqi_us" in hours:
        aqi = hours["aqi_us"]
        s.append(f"ہوا کا معیار (AQI) {when(aqi.idxmax(), now, 'ur')} کے قریب {aqi.max():.0f} تک پہنچ سکتا ہے، یعنی {word('aqi_us', aqi.max(), 'ur')}۔")
    if "rain_probability" in hours:
        s.append(f"بارش کا زیادہ سے زیادہ امکان {ltr(format(hours['rain_probability'].max(), '.0%'))} ہے۔")
    if "wind_speed_ms" in hours:
        s.append(f"ہوا کی رفتار زیادہ سے زیادہ {hours['wind_speed_ms'].max() * 3.6:.0f} کلومیٹر فی گھنٹہ رہے گی۔")
    return " ".join(s)
