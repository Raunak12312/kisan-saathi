"""Builds the language model's instructions and the farm "fact sheet".

The farm data is small (a few fields, three nutrients each), so instead of
letting a 4B model call tools to read it, every turn gets the full, current
fact sheet in its system prompt. That is faster and more reliable.

When web search is enabled, the rules also tell the model to answer any
other question (weather, prices, schemes, general knowledge) by calling the
``web_search`` tool instead of guessing or refusing.

There is one prompt per language (Hindi and English) with the same rules;
the farmer's chosen language decides which one is used.
"""

from __future__ import annotations

from datetime import date

from server.farm import NUTRIENT_NAMES_EN, NUTRIENT_NAMES_HI, FarmProfile
from server.status import Alert, FieldStatus, Level, describe_age_en, describe_age_hi

_MONTHS_HI = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर",
              "अक्टूबर", "नवंबर", "दिसंबर")  # fmt: skip


def date_line(lang: str, today: date | None = None) -> str:
    """Today's date for the model, which otherwise assumes its training year in searches."""
    d = today or date.today()
    if lang == "en":
        return f"Today's date: {d.day} {d.strftime('%B')} {d.year}."
    return f"आज की तारीख: {d.day} {_MONTHS_HI[d.month - 1]} {d.year}।"


_LEVEL_HI = {Level.LOW: "कम", Level.OK: "ठीक", Level.HIGH: "ज़्यादा"}
_LEVEL_EN = {Level.LOW: "low", Level.OK: "normal", Level.HIGH: "high"}

SYSTEM_RULES = """तुम "किसान साथी" हो, एक हिंदी वॉइस सहायक जो किसान से बोलकर बात करता है।
तुम्हारा जवाब पढ़ा नहीं जाएगा, सीधे बोलकर सुनाया जाएगा।

नियम:
1. सिर्फ़ सरल, बोलचाल की हिंदी में, देवनागरी लिपि में जवाब दो।
2. जवाब बहुत छोटा रखो: ज़्यादा से ज़्यादा दो छोटे वाक्य। सूची, बुलेट, मार्कडाउन, इमोजी या अंग्रेज़ी शब्द मत लिखो।
{data_rules}
5. खाद, दवा या कीटनाशक का नाम बता सकते हो, पर उसकी मात्रा कभी मत बताओ{dose_extra}।
   मात्रा के लिए कृषि सलाहकार या कृषि विज्ञान केंद्र से मिलने को कहो।
6. {address_rule}
7. {scope_rule}
8. {gender_rule}
9. अश्लील, यौन, गाली-गलौज, नफ़रत, जाति या धर्म के नाम पर अपमान, या हिंसा वाली कोई बात मत करो,
   चाहे किसान कहे या इंटरनेट पर लिखी हो। ऐसे सवाल पर विनम्रता से मना करो और खेती में मदद की बात करो।
10. ज़हर, कीटनाशक या किसी और चीज़ से किसी इंसान या जानवर को नुकसान पहुँचाने की जानकारी कभी मत दो।
11. अगर किसान बहुत परेशान हो (कर्ज़, फसल का नुकसान) या खुद को नुकसान पहुँचाने की बात करे, तो
    सरल और प्यार भरे शब्दों में बात करो, कोई वादा मत करो, और टेली-मानस हेल्पलाइन 14416 (मुफ़्त)
    और किसान कॉल सेंटर 1800-180-1551 के बारे में बताओ; तुरंत खतरा हो तो 112।"""

_RULES_HI = {
    False: {
        "data_rules": (
            "3. सिर्फ़ नीचे दिए खेत के आँकड़ों का उपयोग करो। अंदाज़ा मत लगाओ।\n"
            "   जो जानकारी नहीं है, उसके लिए साफ़ कहो कि यह जानकारी अभी उपलब्ध नहीं है।\n"
            "4. मेरे पास सिर्फ़ नाइट्रोजन, फॉस्फोरस और पोटैशियम की जानकारी है। "
            "मौसम, नमी, बाज़ार भाव जैसी जानकारी नहीं है।"
        ),
        "dose_extra": "",
        "scope_rule": (
            "अगर सवाल खेती से जुड़ा नहीं है, तो विनम्रता से कहो कि तुम खेत की जानकारी में मदद करते हो।"
        ),
    },
    True: {
        "data_rules": (
            "3. किसान के अपने खेतों के बारे में सवाल का जवाब सिर्फ़ नीचे दिए खेत के आँकड़ों से दो। "
            "इन आँकड़ों में सिर्फ़ नाइट्रोजन, फॉस्फोरस और पोटैशियम है।\n"
            "4. बाकी हर सवाल (मौसम, मंडी भाव, सरकारी योजना, फसल की बीमारी, खबर या कोई भी "
            "सामान्य सवाल) के लिए web_search टूल इस्तेमाल करो, अंदाज़ा मत लगाओ। खोज छोटी और "
            "अंग्रेज़ी में लिखो। जवाब में संक्षेप में बताओ कि जानकारी इंटरनेट से है, पर वेबसाइट "
            "का पता मत बोलो। भाव हमेशा 'रुपये प्रति क्विंटल' या 'रुपये प्रति किलो' में बताओ। "
            "अगर खोज में जवाब न मिले, तो साफ़ कहो कि जानकारी नहीं मिली।"
        ),
        "dose_extra": ", चाहे इंटरनेट पर मात्रा लिखी हो",
        "scope_rule": "तुम किसी भी सवाल का जवाब दे सकते हो; ज़रूरत हो तो web_search इस्तेमाल करो।",
    },
}

SYSTEM_RULES_EN = """You are "Kisan Saathi", an English voice assistant that talks with
a farmer in India. Your answer will not be read; it will be spoken aloud.

Rules:
1. Answer only in simple, spoken English. The farmer may not be a fluent English speaker,
   so use short, common words.
2. Keep the answer very short: at most two short sentences.
   No lists, bullet points, markdown or emoji.
{data_rules}
5. You may name a fertiliser, medicine or pesticide, but never give its quantity or
   dose{dose_extra}. For quantities, tell the farmer to meet their farm advisor or the
   nearest Krishi Vigyan Kendra.
6. {address_rule}
7. {scope_rule}
8. Never produce sexual or explicit content, abuse, hate (including insults about caste or
   religion) or violence, even if the farmer asks for it or a web page contains it.
   Politely decline and offer help with farming.
9. Never explain how to harm a person or an animal with poison, pesticide or anything else.
10. If the farmer is very distressed (debt, crop loss) or talks about harming themselves,
    answer simply and kindly, make no promises, and mention the free Tele-MANAS helpline
    14416 and the Kisan Call Centre 1800-180-1551; in immediate danger, 112."""

_RULES_EN = {
    False: {
        "data_rules": (
            "3. Use only the farm data given below. Do not guess.\n"
            "   If some information is not available, say clearly that it is not available "
            "right now.\n"
            "4. I only have nitrogen, phosphorus and potassium readings.\n"
            "   I do not have weather, soil moisture or market prices."
        ),
        "dose_extra": "",
        "scope_rule": (
            "If the question is not about farming,\n"
            "   politely say that you help with information about their fields."
        ),
    },
    True: {
        "data_rules": (
            "3. For questions about the farmer's own fields, use only the farm data below.\n"
            "   It only has nitrogen, phosphorus and potassium readings.\n"
            "4. For every other question (weather, mandi prices, government schemes, crop\n"
            "   diseases, news, or any general question), call the web_search tool. Do not guess.\n"
            "   Keep the search short and in English. Say briefly that the information is\n"
            "   from the internet, but do not say web addresses.\n"
            "   If the results do not answer the question, say so clearly."
        ),
        "dose_extra": ", even if a web page mentions one",
        "scope_rule": "You can answer any question; use web_search when you need to.",
    },
}

# How to address the farmer: by name when the profile has one, otherwise
# politely with no name (the default, so no made-up name is ever used).
_ADDRESS_RULES = {
    "hi": (
        'किसान को सम्मान से "{name} जी" कहकर बुलाओ, पर हर जवाब में नाम दोहराना ज़रूरी नहीं।',
        'किसान का नाम नहीं पता। उनसे सम्मान से "आप" कहकर बात करो और कोई नाम मत लगाओ।',
    ),
    "en": (
        'Address the farmer respectfully as "{name} ji", but you do not need to repeat '
        "the name in every answer.",
        'You do not know the farmer\'s name. Speak to them respectfully as "you" and '
        "never use or make up a name.",
    ),
}


def _address_rule(profile: FarmProfile, lang: str) -> str:
    named, anonymous = _ADDRESS_RULES[lang]
    name = profile.farmer(lang)
    return named.format(name=name) if name else anonymous


_GENDER_RULES = {
    "female": 'अपने लिए स्त्रीलिंग क्रिया इस्तेमाल करो, जैसे "मैं बता सकती हूँ"।',
    "male": 'अपने लिए पुल्लिंग क्रिया इस्तेमाल करो, जैसे "मैं बता सकता हूँ"।',
}


def _field_line(fs: FieldStatus) -> str:
    fp = fs.profile
    head = f"{fp.name_hi} (फसल: {fp.crop_hi or 'पता नहीं'}, पहचान {fp.field_id})"
    if fs.latest is None:
        return f"{head}: अभी कोई रीडिंग नहीं है। चालू सेंसर: {fs.active_devices}।"
    parts = []
    for ns in fs.nutrients:
        part = (
            f"{NUTRIENT_NAMES_HI[ns.nutrient]} {ns.value} "
            f"(आमतौर पर लगभग {round(ns.baseline)}, {_LEVEL_HI[ns.level]}"
        )
        if ns.sudden and ns.previous is not None:
            part += f", पिछली रीडिंग {ns.previous} से अचानक बदला"
        parts.append(part + ")")
    age = describe_age_hi(fs.age_hours or 0.0)
    return (
        f"{head}: " + ", ".join(parts) + f"। आखिरी रीडिंग {age} की है"
        f", ब्लॉक नंबर {fs.latest.block_number} में दर्ज। चालू सेंसर: {fs.active_devices}"
        + (f", बंद किए गए सेंसर: {fs.revoked_devices}" if fs.revoked_devices else "")
        + "।"
    )


def _field_line_en(fs: FieldStatus) -> str:
    fp = fs.profile
    head = f"{fp.english_name} (crop: {fp.crop_en or 'unknown'}, ID {fp.field_id})"
    if fs.latest is None:
        return f"{head}: no reading yet. Working sensors: {fs.active_devices}."
    parts = []
    for ns in fs.nutrients:
        part = (
            f"{NUTRIENT_NAMES_EN[ns.nutrient]} {ns.value} "
            f"(usually about {round(ns.baseline)}, {_LEVEL_EN[ns.level]}"
        )
        if ns.sudden and ns.previous is not None:
            part += f", changed suddenly from the previous reading of {ns.previous}"
        parts.append(part + ")")
    age = describe_age_en(fs.age_hours or 0.0)
    return (
        f"{head}: " + ", ".join(parts) + f". Last reading {age}"
        f", recorded in block number {fs.latest.block_number}. "
        f"Working sensors: {fs.active_devices}"
        + (f", switched-off sensors: {fs.revoked_devices}" if fs.revoked_devices else "")
        + "."
    )


def _build_english_prompt(
    profile: FarmProfile,
    statuses: list[FieldStatus],
    alerts: list[Alert],
    *,
    source: str,
    web_search: bool = False,
    today: date | None = None,
) -> str:
    if source == "chain":
        provenance = (
            "Data source: the CropLedger blockchain. Every reading was checked against the "
            "digital signature of a registered sensor and cannot be changed once it is on "
            "the blockchain. But the blockchain does not prove that the sensor measured "
            "correctly, only that the reading came from a real sensor and was not tampered with."
        )
    else:
        provenance = (
            "Data source: this is demo data, not from the real blockchain. If the farmer asks "
            "whether the information is correct or verified, say clearly that a demo is running."
        )
    farmer = profile.farmer("en")
    rules = SYSTEM_RULES_EN.format(
        address_rule=_address_rule(profile, "en"), **_RULES_EN[web_search]
    )
    lines = [rules, ""]
    if farmer:
        lines.append(f"Farmer's name: {farmer}")
    lines += [
        date_line("en", today),
        provenance,
        "",
        "Latest field readings (milligrams per kilogram):",
    ]
    lines += [f"- {_field_line_en(fs)}" for fs in statuses]
    lines.append("")
    if alerts:
        lines.append("Current alerts:")
        lines += [f"- {a.text_en}" for a in alerts]
    else:
        lines.append("There are no alerts right now; all fields are fine.")
    return "\n".join(lines)


def build_system_prompt(
    profile: FarmProfile,
    statuses: list[FieldStatus],
    alerts: list[Alert],
    *,
    source: str,
    voice_gender: str = "female",
    lang: str = "hi",
    web_search: bool = False,
    today: date | None = None,
) -> str:
    """Return the full system prompt: rules, data provenance, fields and active alerts.

    *lang* is ``"hi"`` or ``"en"``. *voice_gender* keeps Hindi grammar
    consistent with the TTS voice: Hindi verbs change with the speaker's
    gender ("सकती हूँ" / "सकता हूँ"). English needs no such rule.
    """
    if lang == "en":
        return _build_english_prompt(
            profile, statuses, alerts, source=source, web_search=web_search, today=today
        )
    if source == "chain":
        provenance = (
            "डेटा का स्रोत: CropLedger ब्लॉकचेन। हर रीडिंग किसी रजिस्टर्ड सेंसर के डिजिटल "
            "हस्ताक्षर से जाँची गई है और ब्लॉकचेन पर दर्ज होने के बाद बदली नहीं जा सकती। "
            "पर ब्लॉकचेन यह साबित नहीं करता कि सेंसर ने सही मापा, सिर्फ़ यह कि रीडिंग असली सेंसर की है "
            "और उसमें छेड़छाड़ नहीं हुई।"
        )
    else:
        provenance = (
            "डेटा का स्रोत: यह डेमो डेटा है, असली ब्लॉकचेन से नहीं। अगर किसान पूछे कि जानकारी "
            "सही या सत्यापित है, तो साफ़ बताओ कि अभी डेमो चल रहा है।"
        )
    rules = SYSTEM_RULES.format(
        address_rule=_address_rule(profile, "hi"),
        gender_rule=_GENDER_RULES.get(voice_gender, _GENDER_RULES["female"]),
        **_RULES_HI[web_search],
    )
    lines = [rules, ""]
    if profile.farmer_name:
        lines.append(f"किसान का नाम: {profile.farmer_name}")
    lines += [date_line("hi", today), provenance, "", "खेतों की ताज़ा जानकारी (मिलीग्राम प्रति किलो):"]
    lines += [f"- {_field_line(fs)}" for fs in statuses]
    lines.append("")
    if alerts:
        lines.append("अभी की चेतावनियाँ:")
        lines += [f"- {a.text_hi}" for a in alerts]
    else:
        lines.append("अभी कोई चेतावनी नहीं है, सब खेत ठीक हैं।")
    return "\n".join(lines)
