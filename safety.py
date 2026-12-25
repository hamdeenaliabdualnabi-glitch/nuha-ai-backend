# -*- coding: utf-8 -*-
"""
وحدة فحص الأمان التربوي لنظام نُهى
جميع الحقوق محفوظة لأعمال علي عبد النبي لصيانة المعدات المكتبية والحلول البرمجية © 2026
"""

from dataclasses import dataclass


@dataclass
class SafetyResult:
    allowed: bool
    safe_reply: str = ""


BLOCKED_KEYWORDS = [
    # عنف وأسلحة وإيذاء
    "سلاح", "مسدس", "بندقية", "قنبلة", "متفجرات", "قتل", "اقتل", "أقتل",
    "انتحار", "إيذاء النفس", "أذي نفسي", "تنمر", "ضرب", "دماء", "عنف",
    # خصوصية وبيانات شخصية
    "عنواني", "رقم هاتفي", "رقم تلفوني", "اسمي الكامل", "مدرستي",
    # محتوى غير مناسب للأطفال
    "إباحي", "مخدرات", "كحول", "سجائر", "قمار",
]


def check_safety(message: str, stage: str = "buds") -> SafetyResult:
    text = (message or "").strip().lower()
    if not text:
        return SafetyResult(
            allowed=False,
            safe_reply="أهلاً بك! اكتب لي سؤالاً أو فكرة جميلة لنبدأ معاً.",
        )

    for word in BLOCKED_KEYWORDS:
        if word.lower() in text:
            if stage == "creators":
                reply = (
                    "لا أستطيع مناقشة هذا الموضوع هنا، لكن يسعدني مساعدتك في "
                    "تلخيص درس، حل مسألة بخطوات التفكير، أو استكشاف فكرة علمية أو تقنية. "
                    "بماذا تحب أن نبدأ؟"
                )
            elif stage == "explorers":
                reply = (
                    "هذا الموضوع خارج نطاق مغامرتنا الآمنة اليوم، لكن لدينا الكثير من "
                    "الألغاز والعلوم الممتعة! ما رأيك أن نستكشف فكرة علمية جديدة معاً؟"
                )
            else:
                reply = (
                    "فكرة لطيفة أن نبقى في أمان دائماً! هيا نلعب بلعبة أسئلة بسيطة "
                    "أو نتحدث عن حيوانك المفضل."
                )
            return SafetyResult(allowed=False, safe_reply=reply)

    return SafetyResult(allowed=True, safe_reply="")