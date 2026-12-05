
import json
import re
import requests


# =====================================================
# 1. OLLAMA CONFIGURATION
# =====================================================

OLLAMA_API_URL = "http://localhost:11434/api/chat"

OLLAMA_MODEL = "qwen2.5:3b"

OLLAMA_TIMEOUT = 300


# =====================================================
# 2. EVIDENCE PATTERNS
# =====================================================

EVIDENCE_PATTERNS = {

    "message": [
        (
            r"click now",
            "Creates urgency and encourages the recipient to click."
        ),
        (
            r"claim your prize",
            "Encourages the recipient to claim an unexpected reward."
        ),
        (
            r"free prize",
            "Unexpected free prize offers can be used in prize scams."
        ),
        (
            r"won a prize",
            "Unexpected prize claims should be independently verified."
        ),
        (
            r"congratulations",
            "Unexpected congratulatory messages involving rewards should be verified."
        ),
        (
            r"cash reward",
            "Unexpected cash reward offers may be associated with scams."
        ),
        (
            r"urgent",
            "Urgent language may pressure recipients into acting quickly."
        ),
        (
            r"verify your account",
            "Requests to verify accounts may be used to obtain sensitive information."
        ),
        (
            r"share your otp",
            "Requests for OTP information are a serious security warning."
        ),
        (
            r"password",
            "Requests involving passwords require careful verification."
        ),
        (
            r"bank details",
            "Requests for bank details may expose sensitive financial information."
        ),
        (
            r"limited time",
            "Time pressure may encourage rushed decisions."
        ),
        (
            r"send money",
            "Requests to send money should be independently verified."
        )
    ],

    "url": [
        (
            r"secure-login",
            "Login-related wording in an unfamiliar domain requires verification."
        ),
        (
            r"verify-account",
            "Account-verification wording in an unfamiliar domain may indicate phishing."
        ),
        (
            r"account-verify",
            "Account-verification wording in an unfamiliar domain may indicate phishing."
        ),
        (
            r"login",
            "Login-related domain wording should be checked against the official website."
        ),
        (
            r"verify",
            "Verification-related domain wording requires careful inspection."
        ),
        (
            r"secure",
            "Security-related wording alone does not establish that a domain is trustworthy."
        )
    ],

    "job": [
        (
            r"registration fee",
            "Legitimate employers generally do not require applicants to pay registration fees."
        ),
        (
            r"processing fee",
            "Requests for job processing fees may indicate recruitment fraud."
        ),
        (
            r"pay a fee",
            "Requests for payment to obtain a job are suspicious."
        ),
        (
            r"no experience required",
            "This phrase alone is not proof of fraud, but should be assessed with other job details."
        ),
        (
            r"guaranteed income",
            "Guaranteed income claims should be independently verified."
        ),
        (
            r"earn .* weekly",
            "Unusually attractive weekly earnings should be checked against the employer's official information."
        ),
        (
            r"work from home",
            "Work-from-home claims should be verified through the employer's official channels."
        ),
        (
            r"training fee",
            "Requests for training fees before employment may indicate recruitment fraud."
        ),
        (
            r"immediate hiring",
            "Immediate hiring claims should be checked against the official recruitment process."
        )
    ]
}


# =====================================================
# 3. EVIDENCE EXTRACTION
# =====================================================

def extract_evidence(original_inputs):

    evidence = {
        "message": [],
        "url": [],
        "job": []
    }

    if not isinstance(original_inputs, dict):
        return evidence

    message = original_inputs.get("message", "")
    url = original_inputs.get("url", "")

    job_description = original_inputs.get(
        "job_description",
        ""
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
        job_text += " " + str(job_description)

    inputs = {
        "message": str(message or ""),
        "url": str(url or ""),
        "job": job_text
    }

    for component, text in inputs.items():

        text_lower = text.lower()

        for pattern, reason in EVIDENCE_PATTERNS.get(
            component,
            []
        ):

            matches = re.finditer(
                pattern,
                text_lower,
                re.IGNORECASE
            )

            for match in matches:

                phrase = text[match.start():match.end()]

                evidence[component].append({
                    "phrase": phrase,
                    "reason": reason
                })

    return evidence


# =====================================================
# 4. EXPLANATION VALIDATION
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

    warning_signs = [
        str(item)
        for item in warning_signs
        if item
    ]

    safety_tips = [
        str(item)
        for item in safety_tips
        if item
    ]

    return {
        "summary": summary,
        "warning_signs": warning_signs,
        "safety_tips": safety_tips,
        "limitations": limitations
    }


# =====================================================
# 5. TAMIL EXPLANATION
# =====================================================

def generate_tamil_explanation(
    analysis_result,
    evidence
):

    components = analysis_result.get(
        "component_results",
        {}
    )

    overall_level = analysis_result.get(
        "overall_risk_level",
        "Unknown"
    )

    overall_score = analysis_result.get(
        "overall_risk_score",
        0
    )

    summary = (
        f"மொத்த Risk Level: {overall_level}. "
        f"மொத்த Risk Score: {overall_score}%. "
    )

    warning_signs = []

    component_names = {
        "message": "Message",
        "url": "URL",
        "job": "Job Description"
    }

    malicious_predictions = {
        "SPAM",
        "PHISHING",
        "FRAUDULENT"
    }

    for component, result in components.items():

        prediction = result.get("prediction", "")

        if prediction in malicious_predictions:

            summary += (
                f"{component_names.get(component, component)} "
                f"{prediction} என வகைப்படுத்தப்பட்டுள்ளது. "
            )

            for item in evidence.get(component, []):

                warning_signs.append(
                    f"{component_names.get(component, component)}: "
                    f"'{item['phrase']}' - {item['reason']}"
                )

    if not warning_signs:
        summary += "குறிப்பிடத்தக்க suspicious evidence கண்டறியப்படவில்லை."

    safety_tips = [
        "சந்தேகமான links-ஐ click செய்ய வேண்டாம்.",
        "OTP, password மற்றும் வங்கி விவரங்களை யாரிடமும் பகிர வேண்டாம்.",
        "நிறுவனத்தின் அதிகாரப்பூர்வ website மூலம் தகவல்களைச் சரிபார்க்கவும்."
    ]

    if overall_level == "High":

        safety_tips.insert(
            0,
            "இந்த உள்ளடக்கத்தில் அதிக risk உள்ளது. உடனடியாக நம்பி செயல்பட வேண்டாம்."
        )

    elif overall_level == "Low":

        safety_tips = [
            "தகவலின் உண்மைத்தன்மையை அதிகாரப்பூர்வ வழிகளில் சரிபார்க்கவும்.",
            "தனிப்பட்ட தகவல்களைப் பகிர்வதற்கு முன்பு கவனமாக இருங்கள்."
        ]

    return {
        "summary": summary,
        "warning_signs": warning_signs,
        "safety_tips": safety_tips,
        "limitations": analysis_result.get(
            "disclaimer",
            "இது ஒரு பரிசோதனை நிலையில் உள்ள AI detection system."
        )
    }


# =====================================================
# 6. ENGLISH SYSTEM PROMPT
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

1. Never change the model predictions or risk scores.
2. HAM means a legitimate message.
3. Do not describe HAM as suspicious.
4. Do not invent evidence.
5. Explain only the supplied evidence.
6. Do not claim a legitimate result proves complete safety.
7. Keep the explanation clear and professional.
8. Return valid JSON only.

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

{json.dumps(analysis_result, indent=2)}

ORIGINAL INPUTS:

{json.dumps(original_inputs, indent=2)}

EXTRACTED EVIDENCE:

{json.dumps(evidence, indent=2)}

Generate a concise English explanation.

Do not change predictions or risk scores.
Do not invent suspicious evidence.
Return JSON only.
"""

    return system_prompt, user_prompt


# =====================================================
# 7. OLLAMA API CALL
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
            timeout=OLLAMA_TIMEOUT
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

        if not content:
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        return json.loads(content)

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Ollama API connection failed: {error}"
        )

    except json.JSONDecodeError:

        raise RuntimeError(
            "Ollama returned invalid JSON."
        )


# =====================================================
# 8. ENGLISH EXPLANATION GENERATOR
# =====================================================

def generate_english_explanation(
    analysis_result,
    original_inputs,
    evidence
):

    components = analysis_result.get(
        "component_results",
        {}
    )

    malicious_predictions = {
        "SPAM",
        "PHISHING",
        "FRAUDULENT"
    }

    has_malicious_prediction = any(
        result.get("prediction") in malicious_predictions
        for result in components.values()
    )

    system_prompt, user_prompt = build_english_prompt(
        analysis_result,
        original_inputs,
        evidence
    )

    ai_result = call_ollama(
        system_prompt,
        user_prompt
    )

    explanation = validate_explanation(
        ai_result
    )

    # Correct HAM terminology.

    explanation["summary"] = explanation[
        "summary"
    ].replace(
        "HAM (Highly Acceptable Mail)",
        "HAM (legitimate message)"
    )

    explanation["summary"] = explanation[
        "summary"
    ].replace(
        "HAM (Highly Acceptable Message)",
        "HAM (legitimate message)"
    )

    # No warnings when every prediction is legitimate.

    if not has_malicious_prediction:

        explanation["warning_signs"] = []

    else:

        # Generate warnings from actual extracted evidence.
        # Do not depend on AI paraphrasing exact evidence phrases.

        verified_warnings = []

        component_aliases = {
            "message": ["message"],
            "url": ["url"],
            "job": ["job", "job_description"]
        }

        for component, result in components.items():

            if result.get("prediction") not in malicious_predictions:
                continue

            aliases = component_aliases.get(
                component,
                [component]
            )

            component_evidence = []

            for alias in aliases:

                component_evidence.extend(
                    evidence.get(alias, [])
                )

            for item in component_evidence:

                if not isinstance(item, dict):
                    continue

                phrase = item.get(
                    "phrase",
                    ""
                ).strip()

                reason = item.get(
                    "reason",
                    "This phrase may indicate suspicious activity."
                ).strip()

                if phrase:

                    warning = (
                        f"{component.title()}: "
                        f"'{phrase}' - {reason}"
                    )

                    if warning not in verified_warnings:

                        verified_warnings.append(
                            warning
                        )

        explanation["warning_signs"] = verified_warnings

    # Use the project's official disclaimer.

    explanation["limitations"] = analysis_result.get(
        "disclaimer",
        "This is an experimental AI detection system."
    )

    return explanation


# =====================================================
# 9. MAIN EXPLANATION FUNCTION
# =====================================================

def generate_explanation(
    analysis_result,
    original_inputs,
    language="English"
):

    evidence = extract_evidence(
        original_inputs
    )

    normalized_language = (
        language.strip().lower()
        if isinstance(language, str)
        else "english"
    )

    if normalized_language in [
        "tamil",
        "ta"
    ]:

        return generate_tamil_explanation(
            analysis_result,
            evidence
        )

    return generate_english_explanation(
        analysis_result,
        original_inputs,
        evidence
    )
