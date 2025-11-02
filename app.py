# Streamlit entry point - Complete News Article Summarizer with Advanced Features
import streamlit as st
import sys
import os
from pathlib import Path

# Add utils to path
sys.path.append(str(Path(__file__).parent))

from utils.summarizer import load_summarizer, summarize_text
from utils.topic_detection import predict_topic, load_topic_dataset, train_topic_model
from utils.ner_checker import load_ner_model, extract_entities, entity_consistency
from utils.translator import load_translator, translate_text
from utils.audio_output import text_to_speech
from utils.headline_generator import generate_headline
from utils.insights import compute_insights
from utils.preprocessing import clean_text, detect_language
from utils.visualization import dual_view, display_insights

import time
import re
import traceback
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast, pipeline

# Page configuration
st.set_page_config(
    page_title="📰 AI News Summarizer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Language codes for mBART and translation models
LANGUAGE_CODES = {
    # European Languages
    "English": "en_XX",
    "French": "fr_XX",
    "Spanish": "es_XX",
    "German": "de_DE",
    "Portuguese": "pt_XX",
    "Russian": "ru_RU",

    # Indian Languages (app selection codes)
    "Hindi": "hi_IN",
    "Tamil": "ta_IN",
    "Telugu": "te_IN",
    "Bengali": "bn_IN",
    "Marathi": "mr_IN",
    "Gujarati": "gu_IN",
    "Kannada": "kn_IN",
    "Malayalam": "ml_IN",
    "Punjabi": "pa_IN",
    "Urdu": "ur_PK",
    "Odia": "or_IN",
    "Assamese": "as_IN",

    # Other Languages
    "Chinese": "zh_CN",
    "Arabic": "ar_AR",
    "Japanese": "ja_XX"
}

# TTS language codes for gTTS
TTS_LANG_CODES = {
    "English": "en",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Portuguese": "pt",
    "Russian": "ru",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Bengali": "bn",
    "Marathi": "mr",
    "Gujarati": "gu",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Punjabi": "pa",
    "Urdu": "ur",
    "Odia": "or",
    "Assamese": "as",
    "Chinese": "zh",
    "Arabic": "ar",
    "Japanese": "ja"
}

# Languages supported directly by mBART-50 (codes as used by MBart tokenizer in your code)
MBART_SUPPORTED_LANGUAGES = {
    "en_XX", "hi_IN", "fr_XX", "es_XX", "de_DE", "pt_XX",
    "ru_RU", "zh_CN", "ar_AR", "ja_XX"
}

# NLLB-200 language code mappings (NLLB uses ISO-639-3 + script tags)
NLLB_LANG_CODES = {
    "en_XX": "eng_Latn",
    "hi_IN": "hin_Deva",
    "ta_IN": "tam_Taml",
    "te_IN": "tel_Telu",
    "bn_IN": "ben_Beng",
    "mr_IN": "mar_Deva",
    "gu_IN": "guj_Gujr",
    "kn_IN": "kan_Knda",
    "ml_IN": "mal_Mlym",
    "pa_IN": "pan_Guru",
    "ur_PK": "urd_Arab",
    "or_IN": "ory_Orya",
    "as_IN": "asm_Beng",
    "fr_XX": "fra_Latn",
    "es_XX": "spa_Latn",
    "de_DE": "deu_Latn",
    "pt_XX": "por_Latn",
    "ru_RU": "rus_Cyrl",
    "zh_CN": "zho_Hans",
    "ar_AR": "arb_Arab",
    "ja_XX": "jpn_Jpan"
}

# Use NLLB-200 model which supports many languages; fallback ordering
MULTILINGUAL_TRANSLATION_MODELS = [
    "facebook/nllb-200-distilled-600M",
    "facebook/nllb-200-distilled-1.3B",
    # add others if desired
]

# Topic-aware style mapping
TOPIC_STYLES = {
    "Politics": {"formality": "high", "tone": "formal"},
    "Sports": {"formality": "low", "tone": "energetic"},
    "Business": {"formality": "high", "tone": "professional"},
    "Sci/Tech": {"formality": "medium", "tone": "informative"},
    "World": {"formality": "high", "tone": "neutral"}
}


@st.cache_resource
def load_models():
    """Load all ML models with caching."""
    models = {}
    with st.spinner("🔄 Loading AI models... This may take a minute..."):
        try:
            # Summarization model (English)
            models['summarizer_en'] = load_summarizer("facebook/bart-large-cnn")

            # NER model
            models['ner'] = load_ner_model()

            # mBART multilingual
            try:
                models['mbart_tokenizer'] = MBart50TokenizerFast.from_pretrained(
                    "facebook/mbart-large-50-many-to-many-mmt"
                )
                models['mbart_model'] = MBartForConditionalGeneration.from_pretrained(
                    "facebook/mbart-large-50-many-to-many-mmt"
                )
            except Exception as e:
                st.warning(f"⚠️ mBART not loaded: {e}")
                models['mbart_tokenizer'] = None
                models['mbart_model'] = None

            # NLLB multilingual translator (attempt list)
            models['multilingual_tokenizer'] = None
            models['multilingual_model'] = None
            for mname in MULTILINGUAL_TRANSLATION_MODELS:
                try:
                    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                    tok = AutoTokenizer.from_pretrained(mname)
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(mname)
                    models['multilingual_tokenizer'] = tok
                    models['multilingual_model'] = mdl
                    st.info(f"✅ Loaded multilingual translator: {mname}")
                    break
                except Exception as e:
                    # try next
                    st.warning(f"⚠️ Could not load {mname}: {str(e)[:180]}")
                    continue

            if models['multilingual_tokenizer'] is None:
                st.warning("⚠️ Multilingual translator not loaded. Indian language translation may be limited.")

            # Topic detection - try to load/train
            try:
                texts, labels = load_topic_dataset(sample_size=5000)
                topic_model, vectorizer = train_topic_model(texts, labels)
                models['topic_model'] = topic_model
                models['topic_vectorizer'] = vectorizer
            except Exception as e:
                st.warning(f"⚠️ Topic model training skipped: {e}")
                models['topic_model'] = None
                models['topic_vectorizer'] = None

        except Exception as e:
            st.error(f"❌ Error loading models: {e}")
            st.stop()

    return models


def is_non_latin(s: str) -> bool:
    """Return True if string contains non-ASCII / non-Latin characters (simple heuristic)."""
    if not s:
        return False
    # If more than 10% characters are non-ascii, assume non-latin script present
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    return (non_ascii / max(1, len(s))) > 0.05


def resolve_nllb_code(ui_code: str) -> str:
    """Map UI code like 'te_IN' or 'en_XX' to NLLB style code (e.g. 'tel_Telu')."""
    return NLLB_LANG_CODES.get(ui_code, "eng_Latn")


def translate_with_multilingual(text, src_lang_code, tgt_lang_code, translator_tokenizer, translator_model,
                                mbart_tokenizer=None, mbart_model=None):
    """
    Translate using NLLB; if NLLB not available or translation is suspicious (still English),
    attempt fallback to mBART (if available), otherwise return original text.
    """
    if translator_tokenizer is None or translator_model is None:
        # No multilingual model loaded
        return text

    try:
        src_code = resolve_nllb_code(src_lang_code)
        tgt_code = resolve_nllb_code(tgt_lang_code)

        # set tokenizer src_lang if supported
        try:
            translator_tokenizer.src_lang = src_code
        except Exception:
            # Some tokenizers don't use src_lang setter; ignore
            pass

        inputs = translator_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)

        # find target lang id robustly
        lang_id_map = getattr(translator_tokenizer, "lang_code_to_id", None)
        forced_bos = None
        if lang_id_map and tgt_code in lang_id_map:
            forced_bos = lang_id_map[tgt_code]
        else:
            # try uppercase/lowercase variants
            candidates = [tgt_code, tgt_code.replace("-", "_"), tgt_code.lower(), tgt_code.upper()]
            for cand in candidates:
                if lang_id_map and cand in lang_id_map:
                    forced_bos = lang_id_map[cand]
                    break

        # If we couldn't find a forced_bos token, attempt generate without it (some tokenizers allow language tags in input)
        gen_kwargs = dict(max_length=512, num_beams=4, early_stopping=True)
        if forced_bos is not None:
            gen_kwargs['forced_bos_token_id'] = forced_bos

        generated_tokens = translator_model.generate(**inputs, **gen_kwargs)
        translated = translator_tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()

        # Sanity check: if target is expected non-latin and translation is still Latin-ish, consider fallback
        target_expected_non_latin = tgt_code not in ("eng_Latn", "fra_Latn", "spa_Latn", "deu_Latn", "por_Latn")
        if target_expected_non_latin and not is_non_latin(translated):
            # Try fallback: if mBART available, attempt mBART translation (mBART may provide script)
            if mbart_tokenizer and mbart_model:
                try:
                    mbart_tokenizer.src_lang = "en_XX"
                    mbart_tokenizer.tgt_lang = tgt_lang_code
                    mbart_inputs = mbart_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                    mbart_out = mbart_model.generate(
                        mbart_inputs["input_ids"],
                        max_length=512,
                        num_beams=4,
                        early_stopping=True,
                        forced_bos_token_id=mbart_tokenizer.lang_code_to_id.get(tgt_lang_code, None)
                    )
                    mbart_translated = mbart_tokenizer.decode(mbart_out[0], skip_special_tokens=True).strip()
                    if is_non_latin(mbart_translated):
                        return mbart_translated
                except Exception as me:
                    # ignore fallback errors
                    pass

            # If still not good, return translated but log a warning in caller
            return translated

        return translated

    except Exception as e:
        traceback.print_exc()
        return text


def topic_aware_summarize(text, topic, summary_length, models, input_lang_code="en_XX", output_lang_code="en_XX",
                          custom_lines=None):
    """Generate topic-aware summary with style adaptation and multilingual support."""

    # Determine desired token length
    if custom_lines is not None and custom_lines > 0:
        estimated_tokens_per_line = 15
        max_len = int(custom_lines * estimated_tokens_per_line)
        min_len = max(10, int(max_len * 0.6))
    else:
        length_map = {
            "very_short": (15, 30),
            "short": (30, 60),
            "medium": (60, 120),
            "long": (120, 180),
            "detailed": (180, 250),
            "very_detailed": (250, 350)
        }
        min_len, max_len = length_map.get(summary_length, (60, 120))

    # Style-based tweaks
    style = TOPIC_STYLES.get(topic, {"formality": "medium", "tone": "neutral"})
    if style["tone"] == "energetic":
        max_len = int(max_len * 0.9)
    elif style["tone"] == "formal":
        max_len = int(max_len * 1.1)

    # Step 1: Translate input to English if needed (for summarization)
    original_input_lang = input_lang_code
    working_text = text
    use_mbart_for_summary = False

    if input_lang_code not in MBART_SUPPORTED_LANGUAGES:
        # Try NLLB to translate input to English
        if models.get('multilingual_tokenizer') and models.get('multilingual_model'):
            try:
                with st.spinner(f"🔄 Translating from {input_lang_code.split('_')[0].upper()} to English..."):
                    working_text = translate_with_multilingual(
                        text,
                        input_lang_code,
                        "en_XX",
                        models['multilingual_tokenizer'],
                        models['multilingual_model'],
                        mbart_tokenizer=models.get('mbart_tokenizer'),
                        mbart_model=models.get('mbart_model')
                    )
                input_lang_code = "en_XX"
            except Exception as e:
                st.warning(f"⚠️ Translation error for {input_lang_code}: {e}")
                if input_lang_code == "hi_IN" and models.get('mbart_model'):
                    input_lang_code = "hi_IN"
                    use_mbart_for_summary = True
                else:
                    st.warning(f"⚠️ Could not translate {input_lang_code}, proceeding with original text")
                    input_lang_code = "en_XX"  # fall back to english summarization (text may be non-English)
        else:
            # If no multilingual model, allow mBART for languages it supports (Hindi)
            if input_lang_code == "hi_IN" and models.get('mbart_model'):
                input_lang_code = "hi_IN"
                use_mbart_for_summary = True
            else:
                st.warning("⚠️ Multilingual translator not loaded. Proceeding assuming English input.")
                input_lang_code = "en_XX"

    # Step 2: Summarize (English or mBART supported language)
    summary = ""
    if input_lang_code == "en_XX":
        # Use BART for English summarization
        try:
            if custom_lines is not None:
                summary = models['summarizer_en'](working_text, max_length=max_len, min_length=min_len, do_sample=False)[0]['summary_text']
            else:
                summary = summarize_text(working_text, models['summarizer_en'], summary_length)
        except Exception as e:
            st.warning(f"⚠️ English summarization failed, falling back to chunked summarization: {e}")
            # Very simple fallback: split into chunks and summarize each then join
            try:
                chunks = [working_text[i:i+3000] for i in range(0, len(working_text), 3000)]
                parts = []
                for c in chunks:
                    parts.append(models['summarizer_en'](c, max_length=max_len, min_length=min_len, do_sample=False)[0]['summary_text'])
                summary = " ".join(parts)
            except Exception as e2:
                st.error(f"❌ Summarization fallback failed: {e2}")
                summary = working_text[:max_len*10]
    elif input_lang_code in MBART_SUPPORTED_LANGUAGES and models.get('mbart_model'):
        # Summarize directly in that language via mBART
        try:
            tokenizer = models['mbart_tokenizer']
            model = models['mbart_model']
            tokenizer.src_lang = input_lang_code
            tokenizer.tgt_lang = input_lang_code
            inputs = tokenizer(working_text, return_tensors="pt", truncation=True, max_length=1024)
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_len,
                min_length=min_len,
                num_beams=4,
                early_stopping=True,
                forced_bos_token_id=tokenizer.lang_code_to_id.get(input_lang_code, None)
            )
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        except Exception as e:
            st.warning(f"⚠️ mBART summarization failed: {e}")
            # fallback to English summarization on original text
            summary = summarize_text(working_text, models['summarizer_en'], summary_length)
    else:
        # Final fallback
        summary = summarize_text(working_text, models['summarizer_en'], summary_length)

    # Step 3: Translate summary to output language if needed
    if output_lang_code != "en_XX":
        # Prefer mBART for languages it supports (and it's loaded)
        translated_summary = None
        if output_lang_code in MBART_SUPPORTED_LANGUAGES and models.get('mbart_model'):
            try:
                tokenizer = models['mbart_tokenizer']
                model = models['mbart_model']
                tokenizer.src_lang = "en_XX"
                tokenizer.tgt_lang = output_lang_code
                inputs = tokenizer(summary, return_tensors="pt", truncation=True, max_length=512)
                translated_ids = model.generate(
                    inputs["input_ids"],
                    max_length=max_len,
                    min_length=min_len,
                    num_beams=4,
                    early_stopping=True,
                    forced_bos_token_id=tokenizer.lang_code_to_id.get(output_lang_code, None)
                )
                translated_summary = tokenizer.decode(translated_ids[0], skip_special_tokens=True).strip()
            except Exception as e:
                st.warning(f"⚠️ mBART translation failed: {e}")
                translated_summary = None

        # Next, try NLLB translator if available and needed
        if translated_summary is None and models.get('multilingual_tokenizer') and models.get('multilingual_model'):
            try:
                lang_name = output_lang_code.split("_")[0].upper()
                with st.spinner(f"🔄 Translating summary to {lang_name}..."):
                    translated_summary = translate_with_multilingual(
                        summary,
                        "en_XX",
                        output_lang_code,
                        models['multilingual_tokenizer'],
                        models['multilingual_model'],
                        mbart_tokenizer=models.get('mbart_tokenizer'),
                        mbart_model=models.get('mbart_model')
                    )
                    # brief sanity check
                    if output_lang_code not in ("en_XX", "fr_XX", "es_XX", "de_DE", "pt_XX"):
                        if not is_non_latin(translated_summary):
                            st.warning("⚠️ Translation returned Latin script even for a non-Latin target. The model may have defaulted to English. Trying mBART fallback if available.")
                            # try mBART fallback
                            if models.get('mbart_tokenizer') and models.get('mbart_model'):
                                try:
                                    mbt = models['mbart_tokenizer']
                                    mbm = models['mbart_model']
                                    mbt.src_lang = "en_XX"
                                    mbt.tgt_lang = output_lang_code
                                    mb_in = mbt(summary, return_tensors="pt", truncation=True, max_length=512)
                                    mb_out = mbm.generate(
                                        mb_in["input_ids"],
                                        max_length=max_len,
                                        num_beams=4,
                                        early_stopping=True,
                                        forced_bos_token_id=mbt.lang_code_to_id.get(output_lang_code, None)
                                    )
                                    mb_trans = mbt.decode(mb_out[0], skip_special_tokens=True).strip()
                                    if is_non_latin(mb_trans):
                                        translated_summary = mb_trans
                                except Exception:
                                    pass

                if translated_summary:
                    st.success(f"✅ Summary translated to {output_lang_code.split('_')[0].upper()}!")
                    # Debugging output for diagnostics (kept minimal)
                    st.write(f"🔍 DEBUG: Output Lang = {output_lang_code}")
                    st.write(f"🔍 First 100 chars of translated summary: {translated_summary[:100]}")
                else:
                    st.warning("⚠️ Translation attempt did not produce a reliable non-English result; keeping summary in English.")

            except Exception as e:
                st.warning(f"⚠️ Translation to {output_lang_code} failed: {e}")
                translated_summary = None

        # If translation succeeded (and not None), replace summary
        if translated_summary:
            summary = translated_summary

    return summary


def highlight_keywords(text, keywords):
    """Highlight common keywords in text."""
    highlighted = text
    for keyword in keywords:
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
        highlighted = pattern.sub(
            lambda m: f'<span style="background-color: #ffff00; font-weight: bold;">{m.group()}</span>',
            highlighted
        )
    return highlighted


def main():
    st.title('📰 AI News Article Summarizer')
    st.markdown("### Advanced ML-Powered News Summarization with Multiple Features")

    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")

    # Language selection - organized by groups
    st.sidebar.markdown("### 🌍 Language Selection")

    # Group languages
    european_langs = ["English", "French", "Spanish", "German", "Portuguese", "Russian"]
    indian_langs = ["Hindi", "Tamil", "Telugu", "Bengali", "Marathi", "Gujarati",
                    "Kannada", "Malayalam", "Punjabi", "Urdu", "Odia", "Assamese"]
    other_langs = ["Chinese", "Arabic", "Japanese"]

    all_langs = european_langs + indian_langs + other_langs

    input_lang = st.sidebar.selectbox(
        "📥 Input Language",
        options=all_langs,
        index=0,
        help="Select the language of your input article"
    )

    output_lang = st.sidebar.selectbox(
        "📤 Output Language",
        options=all_langs,
        index=0,
        help="Select the language for the summary output"
    )

    # Show language info
    if input_lang in indian_langs or output_lang in indian_langs:
        st.sidebar.info("🇮🇳 **Indian Languages Supported**: Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu, Odia, Assamese")

    # Summary length options
    st.sidebar.markdown("### 📏 Summary Length")

    length_mode = st.sidebar.radio(
        "Choose length mode:",
        ["🎯 Preset", "✏️ Custom"],
        horizontal=False,
        index=0
    )

    summary_length = "medium"  # Default
    custom_lines = None

    if length_mode == "🎯 Preset":
        summary_length = st.sidebar.selectbox(
            "Select preset length:",
            options=["very_short", "short", "medium", "long", "detailed", "very_detailed"],
            index=2,
            format_func=lambda x: {
                "very_short": "Very Short (1 line, ~30 tokens)",
                "short": "Short (2-3 lines, ~50 tokens)",
                "medium": "Medium (4-5 lines, ~100 tokens)",
                "long": "Long (6-8 lines, ~150 tokens)",
                "detailed": "Detailed (9-12 lines, ~220 tokens)",
                "very_detailed": "Very Detailed (13-18 lines, ~300 tokens)"
            }[x]
        )
    else:
        st.sidebar.markdown("**Custom Length**")
        custom_lines = st.sidebar.number_input(
            "Number of lines desired:",
            min_value=1,
            max_value=30,
            value=5,
            step=1,
            help="Approximate number of lines for the summary"
        )
        summary_length = "custom"

    # Feature toggles
    st.sidebar.markdown("### 🎯 Features")
    enable_topic_detection = st.sidebar.checkbox("Topic Detection", value=True)
    enable_entity_check = st.sidebar.checkbox("Entity Preservation", value=True)
    enable_multilingual = st.sidebar.checkbox("Multilingual Support", value=True)
    enable_insights = st.sidebar.checkbox("Real-Time Insights", value=True)
    enable_tts = st.sidebar.checkbox("Text-to-Speech", value=False)

    # Load models
    models = load_models()

    # Main content area
    tab1, tab2 = st.tabs(["📝 Summarize Article", "ℹ️ About"])

    with tab1:
        st.markdown("### Upload or Paste Your News Article")

        # Input method
        input_method = st.radio(
            "Choose input method:",
            ["📝 Paste Text", "📄 Upload File"],
            horizontal=True
        )

        article_text = ""

        if input_method == "📝 Paste Text":
            article_text = st.text_area(
                "Enter your news article:",
                height=300,
                placeholder="Paste your news article here..."
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload a text file",
                type=['txt', 'md'],
                help="Upload a .txt or .md file containing your news article"
            )
            if uploaded_file is not None:
                article_text = uploaded_file.read().decode("utf-8")

        # Process button
        if st.button("🚀 Generate Summary", type="primary", use_container_width=True):
            if not article_text or len(article_text.strip()) < 50:
                st.error("❌ Please enter or upload a news article (minimum 50 characters)")
            else:
                # Clean text
                cleaned_text = clean_text(article_text)

                # Initialize variables
                topic = "Unknown"
                summary = ""
                headline = ""
                entities_original = set()
                entities_summary = set()
                entity_overlap = 0
                insights = {}

                # Processing pipeline
                with st.spinner("🔄 Processing your article..."):
                    start_time = time.time()

                    # 1. Topic Detection
                    if enable_topic_detection:
                        try:
                            topic = predict_topic(
                                cleaned_text,
                                models.get('topic_model'),
                                models.get('topic_vectorizer')
                            )
                            st.success(f"🎯 Detected Topic: **{topic}**")
                        except Exception as e:
                            st.warning(f"⚠️ Topic detection failed: {e}")
                            from utils.topic_detection import keyword_based_topic
                            topic = keyword_based_topic(cleaned_text)
                            st.info(f"🎯 Topic (keyword-based): **{topic}**")

                    # 2. Language detection (if not set manually)
                    detected_lang = detect_language(cleaned_text)
                    if detected_lang == "unknown":
                        detected_lang = "en"

                    # Get language codes (UI -> internal codes)
                    input_lang_code = LANGUAGE_CODES[input_lang]
                    output_lang_code = LANGUAGE_CODES[output_lang]

                    # 3. Topic-aware summarization with multilingual support
                    try:
                        custom_lines_value = custom_lines if summary_length == "custom" else None
                        summary = topic_aware_summarize(
                            cleaned_text,
                            topic,
                            summary_length,
                            models,
                            input_lang_code=input_lang_code,
                            output_lang_code=output_lang_code,
                            custom_lines=custom_lines_value
                        )
                    except Exception as e:
                        st.error(f"❌ Summarization error: {e}")
                        traceback.print_exc()
                        summary = "Error generating summary"

                    # 4. Entity extraction and checking
                    if enable_entity_check and models.get('ner'):
                        try:
                            entities_original = extract_entities(cleaned_text, models['ner'])
                            entities_summary = extract_entities(summary, models['ner'])
                            entity_overlap = entity_consistency(cleaned_text, summary, models['ner'])
                        except Exception as e:
                            st.warning(f"⚠️ NER error: {e}")

                    # 5. Headline generation
                    try:
                        headline = generate_headline(models['summarizer_en'], cleaned_text)
                    except Exception:
                        headline = "AI-generated headline unavailable"

                    processing_time = time.time() - start_time

                    # 6. Compute insights
                    if enable_insights:
                        insights = compute_insights(cleaned_text, summary, entity_overlap, start_time)

                # Display results
                st.markdown("---")

                # Headline
                if headline:
                    st.markdown(f"### 📰 AI-Generated Headline")
                    st.info(f"**{headline}**")

                # Dual view layout
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📄 Original Article")
                    st.markdown(f"*Length: {len(cleaned_text)} characters | Topic: {topic}*")

                    # Find common keywords
                    if entities_original and entities_summary:
                        common_keywords = list(entities_original & entities_summary)[:10]
                        if common_keywords:
                            highlighted_article = highlight_keywords(cleaned_text[:500], common_keywords)
                            st.markdown(highlighted_article, unsafe_allow_html=True)
                            if len(cleaned_text) > 500:
                                st.markdown(f"*... ({len(cleaned_text) - 500} more characters)*")
                        else:
                            st.text_area("", cleaned_text, height=400, disabled=True, label_visibility="collapsed")
                    else:
                        st.text_area("", cleaned_text, height=400, disabled=True, label_visibility="collapsed")

                with col2:
                    st.subheader("🧠 AI Summary")

                    # Summary stats
                    reduction = round((1 - len(summary) / len(cleaned_text)) * 100, 2) if summary else 0
                    st.markdown(f"*Length: {len(summary)} characters ({reduction}% reduction)*")

                    st.text_area("", summary, height=400, disabled=True, label_visibility="collapsed")

                # Insights section
                if enable_insights and insights:
                    st.markdown("---")
                    st.markdown("### 📊 Real-Time Summary Insights")

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("📉 Reduction Ratio", insights.get('reduction_ratio', 'N/A'))

                    with col2:
                        st.metric("🔗 Entity Overlap", insights.get('entity_overlap', 'N/A'))

                    with col3:
                        sentiment_shift = insights.get('sentiment_shift', 0)
                        st.metric("📈 Sentiment Shift", f"{sentiment_shift:.2f}")

                    with col4:
                        st.metric("⏱️ Processing Time", insights.get('processing_time', 'N/A'))

                    # Detailed insights
                    with st.expander("📋 View Detailed Insights"):
                        st.write(f"**Original Word Count:** {len(cleaned_text.split())}")
                        st.write(f"**Summary Word Count:** {len(summary.split())}")
                        st.write(f"**Detected Topic:** {topic}")
                        if entities_original:
                            st.write(f"**Entities in Original:** {len(entities_original)}")
                            st.write(f"**Entities in Summary:** {len(entities_summary)}")
                            st.write(f"**Common Entities:** {', '.join(list(entities_original & entities_summary)[:10])}")

                # Entity preservation status
                if enable_entity_check and entities_original:
                    st.markdown("---")
                    st.markdown("### 🔍 Entity Preservation Check")

                    if entity_overlap >= 80:
                        st.success(f"✅ Excellent entity preservation! {entity_overlap}% overlap")
                    elif entity_overlap >= 60:
                        st.warning(f"⚠️ Good entity preservation: {entity_overlap}% overlap")
                    else:
                        st.error(f"❌ Low entity preservation: {entity_overlap}% overlap - some entities may be missing")

                    if entities_summary:
                        missing_entities = entities_original - entities_summary
                        if missing_entities:
                            st.info(f"**Missing entities in summary:** {', '.join(list(missing_entities)[:5])}")

                # Text-to-Speech
                if enable_tts and summary:
                    st.markdown("---")
                    st.markdown("### 🔊 Listen to Summary")

                    tts_lang = TTS_LANG_CODES.get(output_lang, "en")
                    try:
                        audio_file = text_to_speech(summary, filename="temp_summary.mp3", lang=tts_lang)
                        st.audio(audio_file, format="audio/mp3")
                    except Exception as e:
                        st.error(f"❌ TTS error: {e}")
                        st.info("💡 Tip: Ensure internet connection for gTTS")

    with tab2:
        st.markdown("""
        ## 📰 AI News Article Summarizer

        ### ✨ Features

        This application provides advanced news article summarization with the following features:

        1. **🎯 Topic Detection**: Automatically detects the topic (Politics, Sports, Business, Sci/Tech, World)
        2. **📝 Topic-Aware Summarization**: Adjusts summary style based on detected topic
        3. **🔍 Entity Preservation**: Uses NER to ensure important entities (names, places, dates) are preserved
        4. **📏 Length Control**: Choose between Short (1-2 lines), Medium (4-5 lines), or Detailed (7-10 lines)
        5. **👁️ Dual-View Interface**: Side-by-side comparison of original article and summary
        6. **📊 Real-Time Insights**: Get statistics on reduction ratio, entity overlap, sentiment shift, and processing time
        7. **🌍 Multilingual Support**: Full support for multiple languages
           - **Indian Languages**: Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu, Odia, Assamese
           - **European & Other Languages**: English, French, Spanish, German, Portuguese, Russian, Chinese, Arabic, Japanese
           - Any input language to any output language combination
        8. **🔊 Text-to-Speech**: Listen to your summary with gTTS integration (supports Indian languages)
        9. **📰 Headline Generation**: Automatically generates a catchy headline from your article

        ### 🛠️ Technology Stack

        - **Streamlit**: Web interface
        - **Transformers**: BART, mBART, BERT models
        - **Scikit-learn**: Topic classification
        - **spaCy/NER**: Entity recognition
        - **TextBlob**: Sentiment analysis
        - **gTTS**: Text-to-speech

        ### 📖 How to Use

        1. Select your input and output languages
        2. Choose summary length preference
        3. Enable/disable features as needed
        4. Paste or upload your news article
        5. Click "Generate Summary"
        6. Explore the results, insights, and features!

        ### 🔧 Technical Details

        - Models are cached for faster subsequent loads
        - Topic detection uses Naive Bayes classifier on AG News dataset
        - Entity preservation uses BERT-based NER model
        - Multilingual support via Facebook's mBART-50 and NLLB-200 models
        """)

if __name__ == "__main__":
    main()
