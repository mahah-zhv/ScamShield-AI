
import json
import os
import re
import requests


# =====================================================
# 1. AI PROVIDER CONFIGURATION
# =====================================================

# Local development: ollama
# Render deployment: groq

AI_PROVIDER = os.getenv("AI_PROVIDER", "ollama").strip().lower()

OLLAMA_API_URL = os.getenv(
    "OLLAMA_API_URL",
    "http://localhost:11434/api/chat"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

AI_TIMEOUT = int(os.getenv("AI_TIMEOUT", "120"))


# =====================================================
# 2. EVIDENCE PATTERNS
# Each pattern contains:
# (regex, English reason, Tamil reason)
# =====================================================

EVIDENCE_PATTERNS = {
    "message": [
        (
            r"click(?:\s+\w+){0,4}\s+(?:link|here|now)",
            "Encourages the recipient to click a link.",
            "ஒரு link-ஐ click செய்யுமாறு தூண்டுகிறது."
        ),
        (
            r"claim your prize",
            "Encourages the recipient to claim an unexpected prize.",
            "எதிர்பாராத பரிசைப் பெறுமாறு தூண்டுகிறது."
        ),
        (
            r"free\s+(?:iphone|mobile|phone|gift|prize)",
            "Offers an unexpected free product or reward.",
            "எதிர்பாராத இலவச பொருள் அல்லது பரிசு வழங்குவதாகக் கூறுகிறது."
        ),
        (
            r"free prize",
            "Unexpected free prize offers may be associated with prize scams.",
            "எதிர்பாராத இலவச பரிசு மோசடியாக இருக்க வாய்ப்புள்ளது."
        ),
        (
            r"won a prize",
            "Unexpected prize claims should be independently verified.",
            "பரிசு வென்றதாக வரும் எதிர்பாராத தகவலைத் தனியாகச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"congratulations",
            "Unexpected congratulatory messages involving rewards should be verified.",
            "பரிசு தொடர்பான எதிர்பாராத வாழ்த்துச் செய்திகளைச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"cash reward",
            "Unexpected cash reward offers may be associated with scams.",
            "எதிர்பாராத பணப் பரிசு மோசடியுடன் தொடர்புடையதாக இருக்கலாம்."
        ),
        (
            r"urgent",
            "Urgent language may pressure recipients into acting quickly.",
            "அவசரமான மொழி உடனடியாகச் செயல்பட அழுத்தம் கொடுக்கலாம்."
        ),
        (
            r"verify your account",
            "Account verification requests may be used to obtain sensitive information.",
            "கணக்கைச் சரிபார்க்கும் கோரிக்கை தனிப்பட்ட தகவல்களைப் பெறப் பயன்படுத்தப்படலாம்."
        ),
        (
            r"share your otp",
            "Requests for OTP information are a serious security warning.",
            "OTP கேட்பது முக்கியமான பாதுகாப்பு எச்சரிக்கையாகும்."
        ),
        (
            r"password",
            "Requests involving passwords require careful verification.",
            "Password தொடர்பான கோரிக்கைகளை மிகவும் கவனமாகச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"bank details",
            "Requests for bank details may expose sensitive financial information.",
            "வங்கி விவரங்களைக் கேட்பது நிதி சார்ந்த தனிப்பட்ட தகவல்களை ஆபத்துக்குள்ளாக்கலாம்."
        ),
        (
            r"limited time",
            "Time pressure may encourage rushed decisions.",
            "குறைந்த நேரம் என்ற அழுத்தம் அவசர முடிவுகளை எடுக்கத் தூண்டலாம்."
        ),
        (
            r"send money",
            "Requests to send money should be independently verified.",
            "பணம் அனுப்புமாறு வரும் கோரிக்கைகளைத் தனியாகச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"click here",
            "Encourages the recipient to follow an unspecified link.",
            "குறிப்பிடப்படாத link-ஐ click செய்யுமாறு தூண்டுகிறது."
        ),
        (
            r"guaranteed prize",
            "Guaranteed prize claims should be independently verified.",
            "உறுதியான பரிசு கிடைக்கும் என்ற கூற்றைத் தனியாகச் சரிபார்க்க வேண்டும்."
        )
    ],

    "url": [
        (
            r"secure-login",
            "Login-related wording in an unfamiliar domain requires verification.",
            "அறிமுகமில்லாத domain-ல் login தொடர்பான சொற்கள் இருப்பதால் சரிபார்க்க வேண்டும்."
        ),
        (
            r"verify-account",
            "Account-verification wording in a domain may indicate phishing.",
            "Domain-ல் account verification தொடர்பான சொற்கள் இருப்பது phishing அறிகுறியாக இருக்கலாம்."
        ),
        (
            r"account-verify",
            "Account-verification wording in a domain requires careful inspection.",
            "Domain-ல் account verification தொடர்பான சொற்கள் இருப்பதால் கவனமாக ஆய்வு செய்ய வேண்டும்."
        ),
        (
            r"login",
            "Login-related domain wording should be checked against the official website.",
            "Login தொடர்பான domain பெயரை அதிகாரப்பூர்வ website-உடன் ஒப்பிட்டுச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"verify",
            "Verification-related domain wording requires careful inspection.",
            "Verification தொடர்பான domain பெயரை கவனமாக ஆய்வு செய்ய வேண்டும்."
        ),
        (
            r"secure",
            "Security-related wording alone does not establish domain trustworthiness.",
            "Secure போன்ற சொற்கள் இருப்பது மட்டுமே அந்த domain நம்பகமானது என்பதை உறுதிப்படுத்தாது."
        )
    ],

    "job": [
        (
            r"registration fee",
            "Requests for job registration fees may indicate recruitment fraud.",
            "வேலைக்கான registration fee கேட்பது வேலைவாய்ப்பு மோசடியின் அறிகுறியாக இருக்கலாம்."
        ),
        (
            r"processing fee",
            "Requests for job processing fees may indicate recruitment fraud.",
            "வேலைக்கான processing fee கேட்பது ஆட்சேர்ப்பு மோசடியைக் குறிக்கலாம்."
        ),
        (
            r"pay a fee",
            "Requests for payment to obtain a job are suspicious.",
            "வேலை பெறுவதற்குப் பணம் செலுத்துமாறு கேட்பது சந்தேகத்திற்குரியது."
        ),
        (
            r"no experience required",
            "This phrase alone is not proof of fraud, but should be assessed with other details.",
            "இந்தச் சொற்றொடர் மட்டும் மோசடியை நிரூபிக்காது; மற்ற விவரங்களுடன் சேர்த்துச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"guaranteed income",
            "Guaranteed income claims should be independently verified.",
            "உறுதியான வருமானம் கிடைக்கும் என்ற கூற்றைத் தனியாகச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"earn .* weekly",
            "Unusually attractive weekly earnings should be verified.",
            "வழக்கத்திற்கு மாறாக அதிக வார வருமானம் கிடைக்கும் என்ற கூற்றைச் சரிபார்க்க வேண்டும்."
        ),
        (
            r"work from home",
            "Work-from-home claims should be verified through official employer channels.",
            "வீட்டிலிருந்து வேலை என்ற வாய்ப்பை நிறுவனத்தின் அதிகாரப்பூர்வ வழிகளில் சரிபார்க்க வேண்டும்."
        ),
        (
            r"training fee",
            "Requests for training fees before employment may indicate recruitment fraud.",
            "வேலைக்கு முன்பாக training fee கேட்பது ஆட்சேர்ப்பு மோசடியின் அறிகுறியாக இருக்கலாம்."
        ),
        (
            r"immediate hiring",
            "Immediate hiring claims should be checked against the official recruitment process.",
            "உடனடி வேலைவாய்ப்பு என்ற கூற்றை நிறுவனத்தின் அதிகாரப்பூர்வ ஆட்சேர்ப்பு முறையுடன் ஒப்பிட்டுச் சரிபார்க்க வேண்டும்."
        )
    ]
}


# =====================================================
# 3. CONSTANTS AND HELPER FUNCTIONS
# =====================================================

MALICIOUS_PREDICTIONS = {
    "SPAM",
    "PHISHING",
    "FRAUDULENT"
}

COMPONENT_NAMES = {
    "message": "Message",
    "url": "URL",
    "job": "Job Description"
}

TAMIL_COMPONENT_NAMES = {
    "message": "செய்தி",
    "url": "URL",
    "job": "வேலை விவரம்"
}


def get_components(analysis_result):
    """
    Read predictions from the actual API response key.
    main.py uses 'components'.
    """

    if not isinstance(analysis_result, dict):
        return {}

    components = analysis_result.get("components", {})

    if not isinstance(components, dict):
        return {}

    return {
        name: result
        for name, result in components.items()
        if isinstance(result, dict)
    }


def get_prediction(result):

    if not isinstance(result, dict):
        return ""

    return str(
        result.get("prediction", "")
    ).upper().strip()


# =====================================================
# 4. EVIDENCE EXTRACTION
# =====================================================

def extract_evidence(original_inputs):

    evidence = {
        "message": [],
        "url": [],
        "job": []
    }

    if not isinstance(original_inputs, dict):
        return evidence

    message = str(
        original_inputs.get("message", "") or ""
    )

    url = str(
        original_inputs.get("url", "") or ""
    )

    job_description = str(
        original_inputs.get("job_description", "") or ""
    )

    job_data = original_inputs.get("job", {})

    if isinstance(job_data, dict):

        job_text = " ".join(
            str(value)
            for value in job_data.values()
            if value is not None
        )

    else:
        job_text = str(job_data or "")

    if job_description:
        job_text += " " + job_description

    inputs = {
        "message": message,
        "url": url,
        "job": job_text
    }

    for component, original_text in inputs.items():

        for pattern, reason_en, reason_ta in EVIDENCE_PATTERNS.get(
            component, []
        ):

            for match in re.finditer(
                pattern,
                original_text,
                re.IGNORECASE
            ):

                phrase = original_text[
                    match.start():match.end()
                ]

                item = {
                    "phrase": phrase,
                    "reason": reason_en,
                    "reason_ta": reason_ta
                }

                if item not in evidence[component]:
                    evidence[component].append(item)

    return evidence


# =====================================================
# 5. EXPLANATION VALIDATION
# =====================================================

def validate_explanation(data):

    if not isinstance(data, dict):
        data = {}

    summary = data.get("summary", "")

    if not isinstance(summary, str):
        summary = ""

    warning_signs = data.get("warning_signs", [])

    if not isinstance(warning_signs, list):
        warning_signs = []

    safety_tips = data.get("safety_tips", [])

    if not isinstance(safety_tips, list):
        safety_tips = []

    limitations = data.get("limitations", "")

    if not isinstance(limitations, str):
        limitations = ""

    return {
        "summary": summary.strip(),

        "warning_signs": [
            str(item).strip()
            for item in warning_signs
            if isinstance(item, str) and item.strip()
        ],

        "safety_tips": [
            str(item).strip()
            for item in safety_tips
            if isinstance(item, str) and item.strip()
        ],

        "limitations": limitations.strip()
    }


# =====================================================
# 6. VERIFIED WARNING GENERATOR
# =====================================================

def generate_verified_warnings(
    components,
    evidence,
    language="English"
):

    verified_warnings = []

    component_aliases = {
        "message": ["message"],
        "url": ["url"],
        "job": ["job"]
    }

    for component, result in components.items():

        prediction = get_prediction(result)

        if prediction not in MALICIOUS_PREDICTIONS:
            continue

        aliases = component_aliases.get(
            component,
            [component]
        )

        for alias in aliases:

            for item in evidence.get(alias, []):

                if not isinstance(item, dict):
                    continue

                phrase = str(
                    item.get("phrase", "")
                ).strip()

                if not phrase:
                    continue

                if language == "Tamil":

                    component_name = TAMIL_COMPONENT_NAMES.get(
                        component,
                        component
                    )

                    reason = item.get(
                        "reason_ta",
                        "இந்தச் சொற்றொடரைச் சரிபார்க்க வேண்டும்."
                    )

                    warning = (
                        f"{component_name}: "
                        f"'{phrase}' - {reason}"
                    )

                else:

                    component_name = COMPONENT_NAMES.get(
                        component,
                        component
                    )

                    reason = item.get(
                        "reason",
                        "This phrase requires verification."
                    )

                    warning = (
                        f"{component_name}: "
                        f"'{phrase}' - {reason}"
                    )

                if warning not in verified_warnings:
                    verified_warnings.append(warning)

    return verified_warnings


# =====================================================
# 7. TAMIL EXPLANATION
# =====================================================

def generate_tamil_explanation(
    analysis_result,
    evidence
):

    components = get_components(analysis_result)

    overall_level = analysis_result.get(
        "overall_risk_level",
        "Unknown"
    )

    overall_score = analysis_result.get(
        "overall_risk_score",
        0
    )

    warning_signs = generate_verified_warnings(
        components,
        evidence,
        language="Tamil"
    )

    malicious_components = [
        (component, result)
        for component, result in components.items()
        if get_prediction(result) in MALICIOUS_PREDICTIONS
    ]

    summary = (
        f"மொத்த Risk Level: {overall_level}. "
        f"மொத்த Risk Score: {overall_score}%. "
    )

    if malicious_components:

        for component, result in malicious_components:

            component_name = TAMIL_COMPONENT_NAMES.get(
                component,
                component
            )

            prediction = get_prediction(result)

            summary += (
                f"{component_name} "
                f"{prediction} என வகைப்படுத்தப்பட்டுள்ளது. "
            )

        if not warning_signs:
            summary += (
                "மாதிரியில் சந்தேகத்திற்குரிய வகைப்பாடு கிடைத்துள்ளது. "
                "ஆனால் முன்கூட்டியே வரையறுக்கப்பட்ட evidence patterns "
                "பொருந்தவில்லை. கூடுதல் சரிபார்ப்பு அவசியம்."
            )

    else:

        summary += (
            "தனித்தனி model predictions-ல் SPAM, PHISHING அல்லது "
            "FRAUDULENT வகைப்பாடு எதுவும் கிடைக்கவில்லை. "
            "இருப்பினும் Risk Score-ஐ மட்டும் வைத்து முழுமையான "
            "பாதுகாப்பை உறுதிப்படுத்த முடியாது."
        )

    safety_tips = [
        "சந்தேகமான links-ஐ click செய்ய வேண்டாம்.",
        "OTP, password மற்றும் வங்கி விவரங்களை யாரிடமும் பகிர வேண்டாம்.",
        "நிறுவனத்தின் அதிகாரப்பூர்வ website மூலம் தகவல்களைச் சரிபார்க்கவும்."
    ]

    if str(overall_level).lower() == "high":

        safety_tips.insert(
            0,
            "இந்த உள்ளடக்கத்தில் அதிக risk உள்ளது. உடனடியாக நம்பி செயல்பட வேண்டாம்."
        )

    elif str(overall_level).lower() == "low":

        safety_tips = [
            "தகவலின் உண்மைத்தன்மையை அதிகாரப்பூர்வ வழிகளில் சரிபார்க்கவும்.",
            "தனிப்பட்ட தகவல்களைப் பகிர்வதற்கு முன்பு கவனமாக இருங்கள்."
        ]

    return {
        "summary": summary,
        "warning_signs": warning_signs,
        "safety_tips": safety_tips,
        "limitations": (
            "ScamShield AI ஒரு பரிசோதனை நிலையில் உள்ள "
            "Machine Learning மற்றும் AI detection system ஆகும். "
            "Risk Score என்பது ஒரு கணிப்பு மட்டுமே; "
            "மோசடி அல்லது பாதுகாப்புக்கான இறுதியான ஆதாரம் அல்ல. "
            "தகவல்களைத் தனியாகச் சரிபார்க்கவும்."
        )
    }


# =====================================================
# 8. ENGLISH SYSTEM PROMPT
# =====================================================

def build_english_prompt(
    analysis_result,
    original_inputs,
    evidence
):

    system_prompt = """
You are ScamShield AI, an AI security analysis assistant.

Your task is to explain machine-learning detection results.

STRICT RULES:

1. Never change model predictions or risk scores.
2. HAM means a legitimate message.
3. Do not describe HAM as suspicious.
4. Do not invent evidence.
5. Explain only the supplied evidence.
6. Do not claim a legitimate result proves complete safety.
7. Keep the explanation clear and professional.
8. Distinguish model predictions from verified evidence.
9. Do not claim a URL was visited or checked online.
10. Do not claim malware was found unless the supplied evidence says so.
11. Return valid JSON only.

Required JSON structure:

{
    "summary": "Explanation of the analysis",
    "warning_signs": [],
    "safety_tips": [],
    "limitations": "Experimental model limitations"
}
"""

    user_prompt = f"""
ANALYSIS RESULT:

{json.dumps(analysis_result, indent=2, ensure_ascii=False)}

ORIGINAL INPUTS:

{json.dumps(original_inputs, indent=2, ensure_ascii=False)}

EXTRACTED EVIDENCE:

{json.dumps(evidence, indent=2, ensure_ascii=False)}

Generate a concise English explanation.

Explain the supplied model predictions.
Do not change predictions or risk scores.
Do not invent suspicious evidence.
Do not assume that a high score proves fraud.
Mention only risks relevant to the supplied input.
Return JSON only.
"""

    return system_prompt, user_prompt


# =====================================================
# 9. AI RESPONSE PARSER
# =====================================================

def parse_ai_json(content):

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("AI provider returned an empty response.")

    content = content.strip()

    # Remove Markdown JSON fences if present.

    if content.startswith("```"):

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE
        )

        content = re.sub(
            r"\s*```$",
            "",
            content
        )

    try:
        result = json.loads(content)

    except json.JSONDecodeError as error:

        raise RuntimeError(
            f"AI provider returned invalid JSON: {error}"
        )

    if not isinstance(result, dict):
        raise RuntimeError(
            "AI provider response must be a JSON object."
        )

    return result


# =====================================================
# 10. OLLAMA API CALL
# =====================================================

def call_ollama(
    system_prompt,
    user_prompt
):

    payload = {
        "model": OLLAMA_MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "stream": False,

        "format": "json",

        "options": {
            "temperature": 0.2
        }
    }

    try:

        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=AI_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        content = result.get(
            "message",
            {}
        ).get(
            "content",
            ""
        )

        return parse_ai_json(content)

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Ollama API connection failed: {error}"
        ) from error


# =====================================================
# 11. GROQ API CALL
# =====================================================

def call_groq(
    system_prompt,
    user_prompt
):

    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Configure it in the environment."
        )

    payload = {
        "model": GROQ_MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        "temperature": 0.2,

        "response_format": {
            "type": "json_object"
        }
    }

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    try:

        response = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=AI_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        choices = result.get("choices", [])

        if not choices:
            raise RuntimeError(
                "Groq returned no response choices."
            )

        content = (
            choices[0]
            .get("message", {})
            .get("content", "")
        )

        return parse_ai_json(content)

    except requests.exceptions.HTTPError as error:

        # Avoid printing or exposing the API key.

        status_code = (
            error.response.status_code
            if error.response is not None
            else "unknown"
        )

        response_text = ""

        if error.response is not None:
            response_text = error.response.text[:500]

        raise RuntimeError(
            f"Groq API HTTP error ({status_code}): {response_text}"
        ) from error

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Groq API connection failed: {error}"
        ) from error


# =====================================================
# 12. AI PROVIDER ROUTER
# =====================================================

def call_ai_provider(
    system_prompt,
    user_prompt
):

    if AI_PROVIDER == "ollama":

        return call_ollama(
            system_prompt,
            user_prompt
        )

    elif AI_PROVIDER == "groq":

        return call_groq(
            system_prompt,
            user_prompt
        )

    else:

        raise RuntimeError(
            f"Unsupported AI_PROVIDER: {AI_PROVIDER}. "
            "Use 'ollama' or 'groq'."
        )


# =====================================================
# 13. DETERMINISTIC FALLBACK EXPLANATION
# =====================================================

def generate_fallback_explanation(
    analysis_result,
    components,
    evidence
):

    overall_level = analysis_result.get(
        "overall_risk_level",
        "Unknown"
    )

    overall_score = analysis_result.get(
        "overall_risk_score",
        0
    )

    malicious_components = [
        (component, result)
        for component, result in components.items()
        if get_prediction(result) in MALICIOUS_PREDICTIONS
    ]

    if malicious_components:

        detected_names = [
            COMPONENT_NAMES.get(component, component)
            for component, _ in malicious_components
        ]

        summary = (
            f"The analysis classified the following component(s) "
            f"as potentially malicious: {', '.join(detected_names)}. "
            f"Overall risk level: {overall_level}. "
            f"Overall risk score: {overall_score}%. "
            "Review the detected indicators before taking action."
        )

    else:

        summary = (
            f"No SPAM, PHISHING, or FRAUDULENT component prediction "
            f"was returned by the models. Overall risk level: "
            f"{overall_level}. Overall risk score: {overall_score}%. "
            "This result does not guarantee complete safety."
        )

    warning_signs = generate_verified_warnings(
        components,
        evidence,
        language="English"
    )

    safety_tips = [
        "Verify suspicious requests through official channels.",
        "Never share OTPs, passwords, or banking credentials.",
        "Avoid clicking unexpected or unverified links."
    ]

    if str(overall_level).lower() == "high":

        safety_tips.insert(
            0,
            "Treat this result with caution and do not act on the request until verified."
        )

    return {
        "summary": summary,
        "warning_signs": warning_signs,
        "safety_tips": safety_tips,
        "limitations": (
            "The AI explanation service was unavailable, so a "
            "rule-based fallback explanation was generated. "
            "ScamShield AI is an experimental detection system. "
            "Risk scores are estimates, not proof of fraud or safety."
        )
    }


# =====================================================
# 14. ENGLISH EXPLANATION GENERATOR
# =====================================================

def generate_english_explanation(
    analysis_result,
    original_inputs,
    evidence
):

    components = get_components(analysis_result)

    system_prompt, user_prompt = build_english_prompt(
        analysis_result,
        original_inputs,
        evidence
    )

    try:

        ai_result = call_ai_provider(
            system_prompt,
            user_prompt
        )

        explanation = validate_explanation(ai_result)

        if not explanation["summary"]:
            raise RuntimeError(
                "AI provider returned an empty summary."
            )

    except (RuntimeError, ValueError, TypeError) as error:

        print(
            f"AI explanation unavailable. Using fallback: {error}"
        )

        return generate_fallback_explanation(
            analysis_result,
            components,
            evidence
        )

    # Correct HAM terminology.

    explanation["summary"] = explanation["summary"].replace(
        "HAM (Highly Acceptable Mail)",
        "HAM (legitimate message)"
    )

    explanation["summary"] = explanation["summary"].replace(
        "HAM (Highly Acceptable Message)",
        "HAM (legitimate message)"
    )

    # Never depend on AI-generated warnings.
    # Generate warnings only from verified extracted evidence.

    explanation["warning_signs"] = generate_verified_warnings(
        components,
        evidence,
        language="English"
    )

    # Always use the official project disclaimer.

    explanation["limitations"] = analysis_result.get(
        "disclaimer",
        "This is an experimental AI detection system. "
        "Risk scores are estimates, not proof of fraud or safety."
    )

    return explanation


# =====================================================
# 15. MAIN EXPLANATION FUNCTION
# =====================================================

def generate_explanation(
    analysis_result,
    original_inputs,
    language="English"
):

    if not isinstance(analysis_result, dict):
        analysis_result = {}

    if not isinstance(original_inputs, dict):
        original_inputs = {}

    evidence = extract_evidence(
        original_inputs
    )

    normalized_language = (
        language.strip().lower()
        if isinstance(language, str)
        else "english"
    )

    if normalized_language in ["tamil", "ta"]:

        return generate_tamil_explanation(
            analysis_result,
            evidence
        )

    return generate_english_explanation(
        analysis_result,
        original_inputs,
        evidence
    )
