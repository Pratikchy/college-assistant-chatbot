"""
============================================================
  College Student Assistant Chatbot
  Model  : Rule-Based (Exact Match + TF-IDF Cosine Similarity)
  Web + Console Support
============================================================
"""

from datetime import datetime
import json
import os
import re
import sys
import threading

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Flask Web Support
try:
    from flask import Flask, jsonify, request
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

# ─────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.json")
LOG_FILE = os.path.join(BASE_DIR, "chat_log.txt")
THRESHOLD = 0.30
COLLEGE_NAME = "PAST Engineering College"
BOT_NAME = "CollegeBot"

BANNER = f"""
╔══════════════════════════════════════════════════════════╗
║         🎓  {COLLEGE_NAME}  🎓         ║
║                  Student Assistant Bot                   ║
╚══════════════════════════════════════════════════════════╝
  Type your question and press Enter.
  Type 'help' to see all topics.
  Type 'quit' or 'exit' to stop.
──────────────────────────────────────────────────────────
"""

FALLBACK_RESPONSE = (
    "Sorry, I couldn't understand that. Try asking about:\n"
    "- 'mess menu' or 'canteen'\n"
    "- 'fee structure' or 'scholarship'\n"
    "- 'hostel facilities' or 'transport'\n"
    "- 'exam schedule' or 'library hours'\n"
    "- Type 'help' to see all topics."
)

# ─────────────────────────────────────────────────────────
#  GLOBAL MODEL STATE
# ─────────────────────────────────────────────────────────
data = None
model = None
model_lock = threading.Lock()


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


def load_dataset(path: str = DATASET_PATH) -> list:
    """Load FAQ intents from a JSON file (supports list or {'intents': [...]})"""
    if not os.path.exists(path):
        print(f"[ERROR] Dataset file '{path}' not found!")
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"[ERROR] Loading dataset: {e}")
        return []

    if isinstance(raw_data, list):
        items = raw_data
    elif isinstance(raw_data, dict) and isinstance(raw_data.get("intents"), list):
        items = raw_data["intents"]
    else:
        print("[ERROR] Invalid JSON dataset format!")
        return []

    valid_items = [
        item for item in items
        if isinstance(item, dict)
        and item.get("tag")
        and isinstance(item.get("patterns"), list)
        and item.get("patterns")
        and item.get("response")
    ]
    return valid_items


def build_model(dataset: list):
    """Build exact-lookup + dual TF-IDF model (stopword-filtered + full-vocab fallback)."""
    if not dataset:
        return None

    exact_lookup = {}
    patterns_stem = []
    patterns_raw = []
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
        return None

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


def init_model(path: str = DATASET_PATH) -> bool:
    """Initialize global dataset and TF-IDF model safely once."""
    global data, model
    with model_lock:
        if model is not None and data:
            return True
        loaded = load_dataset(path)
        built = build_model(loaded)
        if not loaded or built is None:
            return False
        data = loaded
        model = built
        return True


def get_response(user_input: str) -> tuple:
    """Match user query against exact patterns first, then combined TF-IDF similarity."""
    global data, model

    if not isinstance(user_input, str) or not user_input.strip():
        return "Please type a question.", "empty", 0.0

    if model is None or not data:
        if not init_model():
            return "Bot model is not loaded. Please check dataset.json.", "error", 0.0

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
        # Stage 3: Full-vocabulary fallback for stopword-only queries (e.g. "what can you do for me")
        qv_full = model["vec_full"].transform([raw_clean])
        scores = cosine_similarity(qv_full, model["mat_full"]).flatten()
        best_pat_idx = int(np.argmax(scores))
        best_idx = tag_map[best_pat_idx]
        confidence = round(float(scores[best_pat_idx]), 2)

    if confidence < THRESHOLD:
        return FALLBACK_RESPONSE, "unknown", confidence

    matched_item = data[best_idx]
    return matched_item["response"], matched_item["tag"], confidence


def log_interaction(user_input: str, response: str, tag: str, score: float):
    """Append a chat turn to LOG_FILE without crashing if logging fails."""
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        preview = response.replace("\n", " ")[:120]
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"[{timestamp}] TAG:{tag} SCORE:{score}\n"
                f"  USER : {user_input}\n"
                f"  BOT  : {preview}...\n\n"
            )
    except OSError:
        pass


# ─────────────────────────────────────────────────────────
#  CONSOLE MODE
# ─────────────────────────────────────────────────────────
def console_chat():
    configure_console_encoding()
    print(BANNER)

    if not init_model():
        print("❌ No data loaded. Exiting.")
        return

    print(f"✅ Loaded {len(data)} topics | Model ready!\n")

    total, matched, unknown = 0, 0, 0

    while True:
        try:
            user_input = input("💬 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q", "bye"):
            response, tag, score = get_response("bye")
            print(f"\n🤖 {BOT_NAME}: {response}")
            log_interaction(user_input, response, tag, score)
            break

        query = "help" if user_input.strip() == "?" else user_input
        response, tag, score = get_response(query)

        total += 1
        if tag == "unknown":
            unknown += 1
        else:
            matched += 1

        log_interaction(user_input, response, tag, score)

        conf_emoji = "🟢" if score > 0.8 else "🟡" if score > 0.5 else "🔴"
        print(f"\n🤖 {BOT_NAME}: {response}")
        print(f"  ({conf_emoji} {tag} | {score:.0%})\n{'─'*60}")

    if total > 0:
        print(f"\n📊 Session summary: {total} queries ({matched} matched, {unknown} unmatched)")


# ─────────────────────────────────────────────────────────
#  FLASK WEB MODE
# ─────────────────────────────────────────────────────────
if FLASK_AVAILABLE:
    app = Flask(__name__)

    @app.route("/")
    def home():
        return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CollegeBot</title>
<style>
  *{box-sizing:border-box}
  body{padding:20px;background:#f0f2f5;font-family:'Segoe UI',sans-serif;margin:0}
  .chat{max-width:640px;margin:auto;background:white;border-radius:12px;overflow:hidden;box-shadow:0 10px 30px rgba(0,0,0,0.1);display:flex;flex-direction:column;height:85vh}
  .header{background:#4f46e5;color:white;padding:18px;text-align:center;font-size:1.2rem;font-weight:600}
  .messages{flex:1;overflow-y:auto;padding:20px;background:#f8fafc}
  .msg{margin:10px 0;padding:12px 16px;border-radius:16px;max-width:80%;white-space:pre-wrap;word-wrap:break-word;line-height:1.45}
  .user{background:#4f46e5;color:white;margin-left:auto}
  .bot{background:white;border:1px solid #e2e8f0;color:#1e293b}
  .input{padding:16px;background:white;border-top:1px solid #e2e8f0;display:flex;gap:10px}
  input{flex:1;min-width:0;padding:12px 16px;border:1px solid #d1d5db;border-radius:25px;font-size:15px;outline:none}
  button{padding:12px 24px;background:#4f46e5;color:white;border:none;border-radius:25px;cursor:pointer;font-weight:600}
  button:disabled{opacity:0.6;cursor:not-allowed}
</style>
</head>
<body>
<div class="chat">
  <div class="header">🎓 College Student Assistant</div>
  <div class="messages" id="messages">
    <div class="msg bot">Hi! Ask me about "mess menu", "hostel fees", "fee structure", or type "help" 👋</div>
  </div>
  <div class="input">
    <input id="input" placeholder="Type your question..." autocomplete="off">
    <button id="sendBtn" onclick="send()">Send</button>
  </div>
</div>
<script>
const messagesEl = document.getElementById("messages");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");

function appendMessage(text, cls) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function send() {
  const msg = inputEl.value.trim();
  if (!msg) return;
  appendMessage(msg, "user");
  inputEl.value = "";
  sendBtn.disabled = true;
  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: msg})
    });
    const data = await res.json();
    appendMessage(data.response || "Sorry, no response received.", "bot");
  } catch (err) {
    appendMessage("Sorry, something went wrong. Please try again.", "bot");
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

inputEl.addEventListener("keydown", function(e) {
  if (e.key === "Enter") send();
});
inputEl.focus();
</script>
</body>
</html>"""

    @app.route("/chat", methods=["POST"])
    def flask_chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), str):
            return jsonify({"error": "Invalid JSON payload. Expected {'message': '...'}"}), 400
        msg = payload["message"].strip()
        if not msg:
            return jsonify({"response": "Please type a message.", "tag": "empty", "confidence": 0.0})
        response, tag, confidence = get_response(msg)
        log_interaction(msg, response, tag, confidence)
        return jsonify({"response": response, "tag": tag, "confidence": confidence})

    @app.route("/status", methods=["GET"])
    def status():
        return jsonify({
            "model_loaded": model is not None,
            "intents_count": len(data) if data else 0,
        })

    def web_chat():
        configure_console_encoding()
        if not init_model():
            print("❌ Failed to load dataset. Web server aborted.")
            return
        print("🌐 Web server starting on http://127.0.0.1:5000")
        app.run(debug=False, host="127.0.0.1", port=5000, use_reloader=False)


# ─────────────────────────────────────────────────────────
#  MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        if FLASK_AVAILABLE:
            web_chat()
        else:
            print("❌ Install Flask: pip install flask")
    else:
        console_chat()
