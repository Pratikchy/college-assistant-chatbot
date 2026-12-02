import json
import os
import re
import sys
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATHS = [
    os.path.join(BASE_DIR, "dataset_fixed.json"),
    os.path.join(BASE_DIR, "..", "dataset.json"),
]

THRESHOLD = 0.30
BOT_NAME = "CollegeBot"

FALLBACK_RESPONSE = (
    "Sorry, I couldn't understand that. Try 'mess menu' 🍽️, "
    "'fee structure' 💰, 'exam schedule' 📅, or 'help'."
)

# Global model state
data = None
model = None
model_lock = threading.Lock()
model_loaded = False
model_error = None


def configure_console_encoding():
    """Ensure UTF-8 output works on Windows terminals without crashing on emojis."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def normalize_word(word: str) -> str:
    """Apply lightweight plural/suffix normalization for better TF-IDF recall."""
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-1]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def preprocess(text: str, stem: bool = False) -> str:
    """Normalize text while preserving meaningful single-character tokens like 'e'."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if stem and text:
        return " ".join(normalize_word(w) for w in text.split())
    return text


def load_dataset():
    """Load cleaned dataset from configured locations."""
    for full_path in DATASET_PATHS:
        norm_path = os.path.normpath(full_path)
        try:
            with open(norm_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
        except FileNotFoundError:
            continue
        except json.JSONDecodeError as e:
            print(f"❌ JSON decode error in {norm_path}: {e}")
            continue
        except Exception as e:
            print(f"❌ Error loading {norm_path}: {e}")
            continue

        if isinstance(raw_data, dict) and isinstance(raw_data.get("intents"), list):
            items = raw_data["intents"]
        elif isinstance(raw_data, list):
            items = raw_data
        else:
            continue

        valid_items = [
            item for item in items
            if isinstance(item, dict)
            and item.get("tag")
            and isinstance(item.get("patterns"), list)
            and item.get("patterns")
            and item.get("response")
        ]
        if valid_items:
            print(f"✅ Dataset loaded from: {norm_path} ({len(valid_items)} intents)")
            return valid_items

    print("❌ Could not load dataset from any path!")
    return None


def build_model(dataset):
    """Build exact-lookup + dual TF-IDF model (stopword-filtered + full-vocab fallback)."""
    exact_lookup = {}
    patterns_raw = []
    patterns_stem = []
    tag_map = []
    intent_docs = []

    for idx, item in enumerate(dataset):
        stem_patterns = []
        for pattern in item["patterns"]:
            raw_clean = preprocess(pattern, stem=False)
            stem_clean = preprocess(pattern, stem=True)
            if raw_clean:
                exact_lookup.setdefault(raw_clean, idx)
                patterns_raw.append(raw_clean)
                patterns_stem.append(stem_clean)
                tag_map.append(idx)
                stem_patterns.append(stem_clean)
        intent_docs.append(" ".join(stem_patterns))

    if not patterns_raw:
        raise ValueError("No patterns found in dataset!")

    vec_sw = TfidfVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2), stop_words="english")
    mat_sw = vec_sw.fit_transform(patterns_stem)

    vec_intent = TfidfVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2), stop_words="english")
    mat_intent = vec_intent.fit_transform(intent_docs)

    vec_full = TfidfVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))
    mat_full = vec_full.fit_transform(patterns_raw)

    return {
        "exact_lookup": exact_lookup,
        "tag_map": tag_map,
        "vec_sw": vec_sw,
        "mat_sw": mat_sw,
        "vec_intent": vec_intent,
        "mat_intent": mat_intent,
        "vec_full": vec_full,
        "mat_full": mat_full,
    }


def init_model():
    """Thread-safe, idempotent model initialization."""
    global data, model, model_loaded, model_error
    with model_lock:
        if model_loaded and model is not None:
            return True

        try:
            loaded = load_dataset()
            if not loaded:
                model_error = "Dataset not found. Ensure dataset_fixed.json exists."
                print(f"❌ {model_error}")
                return False

            built = build_model(loaded)
            data = loaded
            model = built
            model_loaded = True
            model_error = None
            print(f"✅ {BOT_NAME} ready with {len(data)} intents (threshold={THRESHOLD})")
            return True
        except Exception as e:
            model_error = str(e)
            print(f"❌ Error during initialization: {e}")
            return False


def get_response(user_input: str):
    """Match user query using exact normalized lookup followed by TF-IDF similarity."""
    if not isinstance(user_input, str) or not user_input.strip():
        return "Please type a message.", "empty", 0.0

    if not model_loaded or model is None:
        init_model()

    with model_lock:
        if not model_loaded or model is None or data is None:
            if model_error:
                return f"⚠️ Bot initialization error: {model_error}", "error", 0.0
            return "❌ Bot not initialized properly. Please restart the server.", "error", 0.0

        raw_clean = preprocess(user_input, stem=False)
        stem_clean = preprocess(user_input, stem=True)

        if not raw_clean:
            return FALLBACK_RESPONSE, "unknown", 0.0

        # Stage 1: Exact normalized pattern match
        exact_idx = model["exact_lookup"].get(raw_clean)
        if exact_idx is not None:
            item = data[exact_idx]
            return item["response"], item["tag"], 1.0

        # Stage 2: Stopword-filtered pattern + intent TF-IDF similarity
        tag_map = model["tag_map"]
        qv_sw = model["vec_sw"].transform([stem_clean])
        if qv_sw.nnz > 0:
            pat_scores = cosine_similarity(qv_sw, model["mat_sw"]).flatten()
            int_scores = cosine_similarity(
                model["vec_intent"].transform([stem_clean]),
                model["mat_intent"],
            ).flatten()

            best_pat_per_intent = np.zeros(len(data))
            for p_idx, score in enumerate(pat_scores):
                i_idx = tag_map[p_idx]
                if score > best_pat_per_intent[i_idx]:
                    best_pat_per_intent[i_idx] = score

            combined_scores = 0.7 * best_pat_per_intent + 0.3 * int_scores
            best_idx = int(np.argmax(combined_scores))
            confidence = round(float(max(best_pat_per_intent[best_idx], combined_scores[best_idx])), 2)
        else:
            # Stage 3: Full-vocabulary fallback for stopword-only queries
            qv_full = model["vec_full"].transform([raw_clean])
            scores = cosine_similarity(qv_full, model["mat_full"]).flatten()
            best_pat_idx = int(np.argmax(scores))
            best_idx = tag_map[best_pat_idx]
            confidence = round(float(scores[best_pat_idx]), 2)

        if confidence < THRESHOLD:
            return FALLBACK_RESPONSE, "unknown", confidence

        matched_item = data[best_idx]
        return matched_item["response"], matched_item["tag"], confidence


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("message"), str):
        return jsonify({"error": "Invalid JSON payload. Expected {'message': '...'}"}), 400

    user_input = payload["message"].strip()
    if not user_input:
        return jsonify({"response": "Please type a message.", "tag": "empty", "score": 0.0})

    response, tag, score = get_response(user_input)
    return jsonify({"response": response, "tag": tag, "score": score})


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "model_loaded": model_loaded,
        "error": model_error,
        "intents_count": len(data) if data else 0,
    })


configure_console_encoding()
init_model()

if __name__ == "__main__":
    if not model_loaded:
        print("\n⚠️ WARNING: Model failed to load. Bot will show error messages.\n")
    print("📱 Open: http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000, use_reloader=False)
