import os
import uuid
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(override=True)

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
# pyrefly: ignore [missing-import]
from langchain.chains import create_retrieval_chain
# pyrefly: ignore [missing-import]
from langchain.chains.combine_documents import create_stuff_documents_chain

# ── Constants ──────────────────────────────────────────────────────────────────
DB_FAISS_PATH  = "vectorstore/db_faiss"
REPO_ID        = "Qwen/Qwen2.5-7B-Instruct"
HF_TOKEN       = os.environ.get("HF_TOKEN", "")
ASSETS         = "assets"

# PROMPT is built dynamically per-request so profile context is injected; see build_prompt()
def build_prompt(profile=None):
    if profile:
        blood = profile.get('blood_type','Unknown')
        conds = profile.get('conditions','None') or 'None'
        allgs = profile.get('allergies','None') or 'None'
        meds  = profile.get('medications','None') or 'None'
        profile_ctx = f"""
Patient Profile:
- Name: {profile.get('name','Unknown')}, Age: {profile.get('age','?')}, Gender: {profile.get('gender','?')}
- Weight: {profile.get('weight','?')} kg, Height: {profile.get('height','?')} cm
- Blood Type: {blood}
- Medical Conditions: {conds}
- Allergies: {allgs}
- Current Medications: {meds}
- Fitness Goal: {profile.get('goal','General Fitness')}
- Activity Level: {profile.get('activity','Moderate')}
Always personalise your advice to this patient's profile above."""
    else:
        profile_ctx = ""
    return ChatPromptTemplate.from_messages([
        ("system", f"""You are MediBot, a professional medical assistant.{profile_ctx}
Use the context below to answer the user's question accurately and concisely.
If the answer is not in the context, say you don't know — never fabricate information.
Context: {{context}}"""),
        ("human", "{input}"),
    ])

PROMPT = build_prompt()  # fallback (no profile yet)

# ── Per-exercise image map (exercise name → asset file) ───────────────────────
EXERCISE_IMG_MAP = {
    # Chest / Triceps
    "Flat Bench Press":            f"{ASSETS}/ex_bench_press.png",
    "Incline Dumbbell Press":      f"{ASSETS}/ex_bench_press.png",
    "Cable Chest Fly":             f"{ASSETS}/ex_lateral_raise.png",
    "Tricep Rope Pushdown":        f"{ASSETS}/ex_overhead_press.png",
    "Skull Crushers":              f"{ASSETS}/ex_barbell_curl.png",
    # Back / Biceps
    "Deadlift":                    f"{ASSETS}/ex_deadlift.png",
    "Pull-Ups / Lat Pulldown":     f"{ASSETS}/ex_pull_up.png",
    "Seated Cable Row":            f"{ASSETS}/ex_cable_row.png",
    "Barbell Curl":                f"{ASSETS}/ex_barbell_curl.png",
    "Hammer Curl":                 f"{ASSETS}/ex_barbell_curl.png",
    # Legs
    "Barbell Squat":               f"{ASSETS}/ex_squat.png",
    "Romanian Deadlift":           f"{ASSETS}/ex_rdl.png",
    "Leg Press":                   f"{ASSETS}/ex_squat.png",
    "Walking Lunges":              f"{ASSETS}/ex_lunge.png",
    "Calf Raises":                 f"{ASSETS}/ex_lunge.png",
    # Shoulders / Abs
    "Overhead Press":              f"{ASSETS}/ex_overhead_press.png",
    "Lateral Raises":              f"{ASSETS}/ex_lateral_raise.png",
    "Front Raises":                f"{ASSETS}/ex_lateral_raise.png",
    "Plank":                       f"{ASSETS}/ex_plank.png",
    "Cable Crunch":                f"{ASSETS}/ex_plank.png",
    # Full Body
    "Kettlebell Swing":            f"{ASSETS}/ex_kb_swing.png",
    "Goblet Squat":                f"{ASSETS}/ex_squat.png",
    "Dumbbell Row":                f"{ASSETS}/ex_cable_row.png",
    "Push-Ups":                    f"{ASSETS}/ex_push_up.png",
    "Mountain Climbers":           f"{ASSETS}/ex_push_up.png",
    # HIIT
    "Jump Squats":                 f"{ASSETS}/ex_jump_squat.png",
    "Burpees":                     f"{ASSETS}/ex_burpee.png",
    "High Knees":                  f"{ASSETS}/ex_jump_squat.png",
    "Box Jumps":                   f"{ASSETS}/ex_jump_squat.png",
    "Sprint Intervals":            f"{ASSETS}/ex_jump_squat.png",
    # Recovery
    "Foam Roll (full body)":        f"{ASSETS}/ex_plank.png",
    "Cat-Cow Stretch":             f"{ASSETS}/ex_rdl.png",
    "Hip Flexor Stretch":          f"{ASSETS}/ex_lunge.png",
    "Doorway Chest Stretch":       f"{ASSETS}/ex_lateral_raise.png",
    "10-min Easy Walk":            f"{ASSETS}/ex_burpee.png",
}

YOGA_IMAGE = f"{ASSETS}/ex_yoga.png"   # fallback

# ── Per-pose yoga image map ────────────────────────────────────────────────────
YOGA_IMG_MAP = {
    # Day 0 – Energising Morning Flow
    "Sun Salutation A":           f"{ASSETS}/yoga_warrior.png",
    "Warrior I":                  f"{ASSETS}/yoga_warrior.png",
    "Warrior II":                 f"{ASSETS}/yoga_warrior.png",
    "Triangle Pose":              f"{ASSETS}/yoga_triangle.png",
    "Boat Pose":                  f"{ASSETS}/ex_plank.png",
    # Day 1 – Hip & Hamstring Release
    "Pigeon Pose":                f"{ASSETS}/ex_lunge.png",
    "Seated Forward Fold":        f"{ASSETS}/ex_rdl.png",
    "Lizard Pose":                f"{ASSETS}/ex_lunge.png",
    "Reclined Spinal Twist":      f"{ASSETS}/ex_rdl.png",
    "Happy Baby":                 f"{ASSETS}/ex_plank.png",
    # Day 2 – Core & Balance Flow
    "Plank to Downward Dog":      f"{ASSETS}/ex_push_up.png",
    "Tree Pose":                  f"{ASSETS}/yoga_warrior.png",
    "Warrior III":                f"{ASSETS}/yoga_warrior.png",
    "Chair Pose":                 f"{ASSETS}/ex_squat.png",
    "Hollow Body Hold":           f"{ASSETS}/ex_plank.png",
    # Day 3 – Spinal Mobility
    "Cat-Cow (dynamic)":          f"{ASSETS}/ex_rdl.png",
    "Cobra / Upward Dog":         f"{ASSETS}/ex_push_up.png",
    "Child's Pose":               f"{ASSETS}/ex_rdl.png",
    "Bridge Pose":                f"{ASSETS}/ex_rdl.png",
    "Seated Spinal Twist":        f"{ASSETS}/yoga_triangle.png",
    # Day 4 – Strength & Power Yoga
    "Chair Pose (Utkatasana)":    f"{ASSETS}/ex_squat.png",
    "Crow Pose (attempt)":        f"{ASSETS}/ex_push_up.png",
    "Chaturanga Push-Ups":        f"{ASSETS}/ex_push_up.png",
    "Dolphin Pose":               f"{ASSETS}/ex_push_up.png",
    "Side Plank":                 f"{ASSETS}/ex_plank.png",
    # Day 5 – Restorative
    "Legs Up the Wall":           f"{ASSETS}/ex_plank.png",
    "Supported Bridge":           f"{ASSETS}/ex_rdl.png",
    "Supine Butterfly":           f"{ASSETS}/ex_lunge.png",
    "Savasana (body scan)":       f"{ASSETS}/ex_plank.png",
    "4-7-8 Breathing":            f"{ASSETS}/ex_plank.png",
    # Day 6 – Full-Body Yin
    "Yin Butterfly":              f"{ASSETS}/ex_lunge.png",
    "Dragon Pose":                f"{ASSETS}/ex_lunge.png",
    "Sleeping Swan":              f"{ASSETS}/ex_lunge.png",
    "Caterpillar":                f"{ASSETS}/ex_rdl.png",
    "Savasana":                   f"{ASSETS}/ex_plank.png",
}

import base64
def b64_img(path: str) -> str:
    """Return a data-URI string for an image file, or empty string if missing."""
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return ""

# ── Food images by goal keyword ────────────────────────────────────────────────
FOOD_IMAGES = {
    "Muscle Gain":           f"{ASSETS}/food_muscle_gain.png",
    "Toning & Lean Muscle":  f"{ASSETS}/food_muscle_gain.png",
    "Weight Loss":           f"{ASSETS}/food_weight_loss.png",
    "General Fitness":       f"{ASSETS}/food_balanced.png",
    "Flexibility & Wellness":f"{ASSETS}/food_balanced.png",
}

# ── Fitness & Nutrition Data ────────────────────────────────────────────────────
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

GYM_SPLITS = {
    0: {"name": "Chest & Triceps",    "icon": "💪", "color": "#f97316",
        "exercises": [
            {"name": "Flat Bench Press",          "sets": "4×10",      "rest": "90s",  "tip": "Keep chest squeezed at the top"},
            {"name": "Incline Dumbbell Press",    "sets": "3×12",      "rest": "75s",  "tip": "Control the descent"},
            {"name": "Cable Chest Fly",           "sets": "3×15",      "rest": "60s",  "tip": "Squeeze at the centre"},
            {"name": "Tricep Rope Pushdown",      "sets": "3×15",      "rest": "60s",  "tip": "Lock elbows to your sides"},
            {"name": "Skull Crushers",            "sets": "3×12",      "rest": "75s",  "tip": "Bar touches forehead softly"},
        ]},
    1: {"name": "Back & Biceps",      "icon": "🏋️", "color": "#3b82f6",
        "exercises": [
            {"name": "Deadlift",                  "sets": "4×6",       "rest": "2min", "tip": "Neutral spine; drive through heels"},
            {"name": "Pull-Ups / Lat Pulldown",   "sets": "4×10",      "rest": "90s",  "tip": "Lead with elbows"},
            {"name": "Seated Cable Row",          "sets": "3×12",      "rest": "75s",  "tip": "Retract shoulder blades"},
            {"name": "Barbell Curl",              "sets": "3×12",      "rest": "60s",  "tip": "Don't swing the body"},
            {"name": "Hammer Curl",               "sets": "3×15",      "rest": "60s",  "tip": "Neutral grip for brachialis"},
        ]},
    2: {"name": "Legs & Glutes",      "icon": "🦵", "color": "#8b5cf6",
        "exercises": [
            {"name": "Barbell Squat",             "sets": "4×8",       "rest": "2min", "tip": "Knees track over toes"},
            {"name": "Romanian Deadlift",         "sets": "3×10",      "rest": "90s",  "tip": "Hinge at hips, soft knees"},
            {"name": "Leg Press",                 "sets": "3×12",      "rest": "90s",  "tip": "Full range; don't lock knees"},
            {"name": "Walking Lunges",            "sets": "3×20 steps","rest": "60s",  "tip": "Upright torso"},
            {"name": "Calf Raises",               "sets": "4×20",      "rest": "45s",  "tip": "Pause at the top"},
        ]},
    3: {"name": "Shoulders & Abs",    "icon": "🎯", "color": "#10b981",
        "exercises": [
            {"name": "Overhead Press",            "sets": "4×8",       "rest": "90s",  "tip": "Brace core, no lumbar arch"},
            {"name": "Lateral Raises",            "sets": "4×15",      "rest": "45s",  "tip": "Lead with elbows"},
            {"name": "Front Raises",              "sets": "3×12",      "rest": "60s",  "tip": "Controlled lowering"},
            {"name": "Plank",                     "sets": "3×45s",     "rest": "30s",  "tip": "Squeeze glutes and abs"},
            {"name": "Cable Crunch",              "sets": "3×20",      "rest": "45s",  "tip": "Round the spine fully"},
        ]},
    4: {"name": "Full Body Strength",  "icon": "⚡", "color": "#eab308",
        "exercises": [
            {"name": "Kettlebell Swing",          "sets": "4×15",      "rest": "90s",  "tip": "Explosive hip drive"},
            {"name": "Goblet Squat",              "sets": "3×12",      "rest": "75s",  "tip": "Chest tall, elbows inside knees"},
            {"name": "Dumbbell Row",              "sets": "3×12 each", "rest": "60s",  "tip": "Row to hip, not chest"},
            {"name": "Push-Ups",                  "sets": "3×15",      "rest": "45s",  "tip": "Scapula packed"},
            {"name": "Mountain Climbers",         "sets": "3×30s",     "rest": "30s",  "tip": "Hips level, fast feet"},
        ]},
    5: {"name": "HIIT & Cardio",       "icon": "🔥", "color": "#ef4444",
        "exercises": [
            {"name": "Jump Squats",               "sets": "4×20",      "rest": "30s",  "tip": "Land soft, knees bent"},
            {"name": "Burpees",                   "sets": "3×15",      "rest": "45s",  "tip": "Fast but controlled"},
            {"name": "High Knees",                "sets": "4×30s",     "rest": "20s",  "tip": "Drive arms"},
            {"name": "Box Jumps",                 "sets": "3×10",      "rest": "60s",  "tip": "Full hip extension at top"},
            {"name": "Sprint Intervals",          "sets": "8×20s sprint / 40s walk","rest":"—","tip":"Give 90% effort each sprint"},
        ]},
    6: {"name": "Active Recovery",     "icon": "🧘", "color": "#06b6d4",
        "exercises": [
            {"name": "Foam Roll (full body)",     "sets": "10–15 min", "rest": "—",    "tip": "Pause on tender spots"},
            {"name": "Cat-Cow Stretch",           "sets": "3×10 breaths","rest": "—",  "tip": "Sync breath with movement"},
            {"name": "Hip Flexor Stretch",        "sets": "3×30s each","rest": "—",    "tip": "Tuck pelvis under"},
            {"name": "Doorway Chest Stretch",     "sets": "3×30s",     "rest": "—",    "tip": "Keep core engaged"},
            {"name": "10-min Easy Walk",          "sets": "1×10 min",  "rest": "—",    "tip": "Easy pace, breathe deeply"},
        ]},
}

YOGA_FLOWS = {
    0: {"name": "Energising Morning Flow", "icon": "🌅",
        "poses": [
            {"name": "Sun Salutation A",       "hold": "5 rounds",      "benefit": "Full-body warm-up"},
            {"name": "Warrior I",              "hold": "5 breaths each","benefit": "Strength & focus"},
            {"name": "Warrior II",             "hold": "5 breaths each","benefit": "Hip opening"},
            {"name": "Triangle Pose",          "hold": "5 breaths each","benefit": "Lateral stretch"},
            {"name": "Boat Pose",              "hold": "5 breaths × 3", "benefit": "Core activation"},
        ]},
    1: {"name": "Hip & Hamstring Release", "icon": "🦋",
        "poses": [
            {"name": "Pigeon Pose",            "hold": "1 min each",    "benefit": "Deep hip flexor release"},
            {"name": "Seated Forward Fold",    "hold": "1 min",         "benefit": "Hamstring stretch"},
            {"name": "Lizard Pose",            "hold": "45s each",      "benefit": "Groin & hip flexor"},
            {"name": "Reclined Spinal Twist",  "hold": "1 min each",    "benefit": "Spinal decompression"},
            {"name": "Happy Baby",             "hold": "1 min",         "benefit": "Lower back relief"},
        ]},
    2: {"name": "Core & Balance Flow", "icon": "⚖️",
        "poses": [
            {"name": "Plank to Downward Dog",  "hold": "10 reps",       "benefit": "Core + shoulder strength"},
            {"name": "Tree Pose",              "hold": "1 min each",    "benefit": "Balance & focus"},
            {"name": "Warrior III",            "hold": "5 breaths each","benefit": "Balance & glutes"},
            {"name": "Chair Pose",             "hold": "1 min",         "benefit": "Quad & core strength"},
            {"name": "Hollow Body Hold",       "hold": "3×30s",         "benefit": "Deep core stability"},
        ]},
    3: {"name": "Spinal Mobility & Flexibility", "icon": "🌀",
        "poses": [
            {"name": "Cat-Cow (dynamic)",      "hold": "2 min",         "benefit": "Spinal mobility"},
            {"name": "Cobra / Upward Dog",     "hold": "5 breaths × 3", "benefit": "Back extension"},
            {"name": "Child's Pose",           "hold": "2 min",         "benefit": "Lower back rest"},
            {"name": "Bridge Pose",            "hold": "1 min × 3",     "benefit": "Glutes & spine"},
            {"name": "Seated Spinal Twist",    "hold": "1 min each",    "benefit": "Thoracic rotation"},
        ]},
    4: {"name": "Strength & Power Yoga", "icon": "🔱",
        "poses": [
            {"name": "Chair Pose (Utkatasana)","hold": "1 min × 3",     "benefit": "Lower body strength"},
            {"name": "Crow Pose (attempt)",    "hold": "5 breaths × 3", "benefit": "Upper body & core"},
            {"name": "Chaturanga Push-Ups",   "hold": "3×10",           "benefit": "Tricep & chest"},
            {"name": "Dolphin Pose",           "hold": "1 min",         "benefit": "Shoulder endurance"},
            {"name": "Side Plank",             "hold": "45s each",      "benefit": "Oblique strength"},
        ]},
    5: {"name": "Restorative & Stress Relief", "icon": "🌙",
        "poses": [
            {"name": "Legs Up the Wall",       "hold": "5 min",         "benefit": "Circulation & calm"},
            {"name": "Supported Bridge",       "hold": "3 min",         "benefit": "Passive chest open"},
            {"name": "Supine Butterfly",       "hold": "3 min",         "benefit": "Hip release"},
            {"name": "Savasana (body scan)",   "hold": "10 min",        "benefit": "Full relaxation"},
            {"name": "4-7-8 Breathing",        "hold": "5 cycles",      "benefit": "Activates parasympathetic NS"},
        ]},
    6: {"name": "Full-Body Yin Stretch", "icon": "✨",
        "poses": [
            {"name": "Yin Butterfly",          "hold": "3 min",         "benefit": "Inner thigh & groin"},
            {"name": "Dragon Pose",            "hold": "3 min each",    "benefit": "Hip flexor & quad"},
            {"name": "Sleeping Swan",          "hold": "3 min each",    "benefit": "Outer hip & IT band"},
            {"name": "Caterpillar",            "hold": "3 min",         "benefit": "Spine & hamstrings"},
            {"name": "Savasana",               "hold": "5 min",         "benefit": "Integration & rest"},
        ]},
}

# Meal templates keyed by (gender, goal)
MEAL_PLANS = {
    ("Male", "Muscle Gain"): {
        "meals": {
            "🌄 Breakfast (7–8 AM)":          ["5 whole eggs + 2 egg whites scrambled","2 slices whole-grain toast with PB","1 cup oats with banana & honey","1 glass whole milk or protein shake"],
            "🥗 Mid-Morning Snack (10 AM)":   ["Greek yogurt (200g) + mixed nuts (30g)","1 apple or orange"],
            "🍛 Lunch (1–2 PM)":              ["200g chicken breast / paneer / tuna","1.5 cups brown rice or 2 roti","Mixed dal + sabzi","Salad with olive oil drizzle"],
            "🥤 Pre-Workout Snack (4 PM)":    ["1 banana + 1 scoop whey protein","OR peanut butter sandwich (whole wheat)"],
            "🍽️ Dinner (7–8 PM)":            ["200g salmon / mutton / soya chunks","1 medium sweet potato or 1 cup quinoa","Steamed broccoli & carrots"],
            "🌙 Before Bed (10 PM)":          ["1 cup cottage cheese / casein shake","Handful of almonds"],
        },
        "tips": ["Eat within 30 min post-workout","Drink 3–4 L water daily","7–9 hrs sleep for recovery","Don't skip carbs — they fuel growth"],
    },
    ("Male", "Weight Loss"): {
        "meals": {
            "🌄 Breakfast (7–8 AM)":          ["3 egg omelette with spinach & mushrooms","1 multigrain toast","Black coffee or green tea (no sugar)"],
            "🥗 Mid-Morning Snack (10 AM)":   ["1 cup low-fat Greek yogurt + berries","OR 1 handful mixed seeds"],
            "🍛 Lunch (1–2 PM)":              ["150g grilled chicken / fish / tofu","1 cup brown rice or 1 roti","Large salad with lemon-olive oil dressing"],
            "🥤 Pre-Workout (4 PM)":          ["1 small apple or 1 cup papaya","Black coffee optional (30 min before)"],
            "🍽️ Dinner (7 PM)":              ["150g baked fish / chicken / lentils","Steamed veggies (no oil)","1 cup mixed dal (no cream)"],
            "🌙 Before Bed (optional)":       ["Chamomile tea","OR 5 almonds"],
        },
        "tips": ["300–500 kcal deficit daily","High protein preserves muscle","Avoid sugary drinks","Walk 8,000–10,000 steps/day"],
    },
    ("Male", "General Fitness"): {
        "meals": {
            "🌄 Breakfast (7–8 AM)":  ["Oats with fruits & chia seeds","2–3 boiled eggs","1 cup low-fat milk"],
            "🥗 Mid-Morning Snack":   ["Handful of walnuts + 1 fruit"],
            "🍛 Lunch (1–2 PM)":      ["2 chapati + dal + sabzi","100g curd","Fresh salad"],
            "🥤 Snack (4–5 PM)":      ["Banana or 3–4 dates","OR roasted chana"],
            "🍽️ Dinner (7 PM)":      ["150g grilled protein + veggies","1 cup brown rice or soup"],
        },
        "tips": ["Eat whole, minimally processed foods","½ plate veggies, ¼ protein, ¼ carbs","Stay consistent — 4–8 weeks for results","Limit alcohol"],
    },
    ("Female", "Toning & Lean Muscle"): {
        "meals": {
            "🌄 Breakfast (7–8 AM)":          ["2 egg omelette + 1 egg white with veggies","1 slice multigrain toast","½ avocado or 1 tbsp almond butter","Green tea or matcha latte"],
            "🥗 Mid-Morning Snack (10 AM)":   ["Greek yogurt (150g) with berries","1 tsp flaxseeds stirred in"],
            "🍛 Lunch (1 PM)":                ["120g chicken / paneer / chickpeas","Quinoa salad with lemon dressing","Loads of colourful veggies"],
            "🥤 Pre-Workout (4:30 PM)":       ["1 banana or rice cake with honey","OR small protein shake"],
            "🍽️ Dinner (7 PM)":              ["120g baked fish / tofu / dal","Roasted veggies with olive oil","1 roti or ½ cup brown rice"],
            "🌙 Before Bed":                  ["Warm turmeric milk (low fat)","OR 1 tsp peanut butter"],
        },
        "tips": ["Protein is essential — don't fear it","Iron-rich foods (leafy greens, legumes) for women","Calcium: dairy / fortified plant milk daily","Don't go below 1200 kcal"],
    },
    ("Female", "Weight Loss"): {
        "meals": {
            "🌄 Breakfast (7–8 AM)":  ["Overnight oats (½ cup + chia + almond milk + berries)","1 boiled egg","Black coffee or green tea"],
            "🥗 Mid-Morning Snack":   ["1 small apple + 10 almonds"],
            "🍛 Lunch (12–1 PM)":     ["Large salad: greens, chickpeas, cucumber, tomato","Lemon-tahini dressing (light)","100g grilled chicken / paneer / tofu"],
            "🥤 Afternoon (4 PM)":    ["1 cup sprouts chaat or fruit salad","Herbal tea / infused water"],
            "🍽️ Dinner (6:30 PM)":   ["Vegetable soup + 1 roti","OR 100g fish + stir-fried veggies (no oil)"],
        },
        "tips": ["Hormonal cycles affect hunger — listen to your body","High-fibre foods keep you full","Don't skip meals — causes overeating","Period week: allow slightly more iron-rich foods"],
    },
    ("Female", "Flexibility & Wellness"): {
        "meals": {
            "🌄 Breakfast":        ["Smoothie: banana, spinach, almond milk, protein","Handful of granola"],
            "🥗 Mid-Morning":      ["Mixed fruit bowl + 1 tbsp seeds"],
            "🍛 Lunch":            ["2 chapati + dal + sabzi + curd","Seasonal salad with seeds"],
            "🥤 Afternoon Snack":  ["Roasted pumpkin seeds + herbal tea"],
            "🍽️ Dinner":          ["Vegetable khichdi with ghee","OR lentil soup + toast","Warm jeera water after"],
        },
        "tips": ["2–3 L of water daily","Magnesium-rich foods (pumpkin seeds, leafy greens)","Omega-3 (flaxseed, walnuts, fish) reduce inflammation","Mindful eating: eat slowly, no screens"],
    },
}

# ── BMR / TDEE helpers ─────────────────────────────────────────────────────────
ACTIVITY_OPTIONS = [
    "Sedentary (desk job, little/no exercise)",
    "Lightly Active (1–3 days/week)",
    "Moderately Active (3–5 days/week)",
    "Very Active (6–7 days/week)",
    "Extremely Active (athlete / physical job)",
]
ACTIVITY_MULTIPLIERS = {
    ACTIVITY_OPTIONS[0]: 1.20,
    ACTIVITY_OPTIONS[1]: 1.375,
    ACTIVITY_OPTIONS[2]: 1.55,
    ACTIVITY_OPTIONS[3]: 1.725,
    ACTIVITY_OPTIONS[4]: 1.90,
}
GOAL_OPTIONS = {
    "Male":   ["General Fitness", "Muscle Gain", "Weight Loss"],
    "Female": ["Flexibility & Wellness", "Toning & Lean Muscle", "Weight Loss"],
}
GOAL_CALORIE_DELTA = {
    "Muscle Gain":            +300,
    "Toning & Lean Muscle":   +150,
    "Weight Loss":            -400,
    "General Fitness":           0,
    "Flexibility & Wellness":    0,
}
INTENSITY_NOTE = {
    "Muscle Gain":            ("🔴 Heavy",            "Push to near-failure on last set"),
    "Weight Loss":            ("🟠 Moderate",          "Short rest (45–60s) for calorie burn"),
    "General Fitness":        ("🟡 Moderate",          "Focus on form, not max weight"),
    "Toning & Lean Muscle":   ("🟠 Moderate-Heavy",    "12–15 reps with progressive overload"),
    "Flexibility & Wellness": ("🟢 Light-Moderate",    "Listen to your body; never push pain"),
}

def calc_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if gender == "Male" else base - 161

def calc_macros(weight_kg: float, tdee: float, goal: str) -> dict:
    calories = tdee + GOAL_CALORIE_DELTA.get(goal, 0)
    protein_g = round(weight_kg * 1.8)
    fat_g     = round(calories * 0.25 / 9)
    carbs_g   = round((calories - protein_g * 4 - fat_g * 9) / 4)
    return {
        "calories": round(calories),
        "protein":  protein_g,
        "carbs":    max(carbs_g, 0),
        "fat":      fat_g,
        "tdee":     round(tdee),
        "bmr":      round(tdee / ACTIVITY_MULTIPLIERS.get(list(ACTIVITY_MULTIPLIERS.keys())[2], 1.55)),
    }

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediBot – AI Health & Fitness",
    page_icon="🪦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
#MainMenu,footer,header{visibility:hidden;}

/* ── Global background: Apple dark charcoal ── */
.stApp{background:#1c1c1e;}

/* ── Sidebar ── */
[data-testid="stSidebar"]{
    background:#242426!important;
    border-right:1px solid rgba(255,255,255,0.06);
}
.sb-logo{padding:1.4rem 0 1rem 0;text-align:center;}
.sb-logo-icon{font-size:2.4rem;display:block;margin-bottom:.3rem;}
.sb-logo-title{font-family:'Outfit',sans-serif;font-size:1.35rem;font-weight:700;color:#f5f5f7;letter-spacing:.02em;}
.sb-logo-sub{font-size:.72rem;color:rgba(255,255,255,.3);letter-spacing:.06em;text-transform:uppercase;}

/* ── Buttons ── */
.stButton>button[kind="primary"]{
    background:linear-gradient(135deg,#636366,#48484a)!important;
    color:white!important;border:none!important;
    border-radius:12px!important;font-weight:600!important;
    letter-spacing:.02em!important;transition:all .2s!important;
}
.stButton>button[kind="primary"]:hover{opacity:.82!important;transform:translateY(-1px)!important;}

/* ── Sidebar history label ── */
.hist-label{font-size:.68rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:rgba(255,255,255,.25);padding:.6rem 0 .3rem 0;}

/* ══ WELCOME SCREEN ════════════════════════════════════════════════════════════ */
.welcome-wrap{
    display:flex;flex-direction:column;
    align-items:center;justify-content:center;
    min-height:72vh;text-align:center;padding:2rem;
    gap:0;
}

/* App icon – rounded square with glow */
.welcome-app-icon{
    width:82px;height:82px;
    background:radial-gradient(circle at 60% 38%, #fff 18%, #2c2c2e 55%);
    border-radius:22px;
    box-shadow:
        0 0 0 1px rgba(255,255,255,.1),
        0 16px 48px rgba(0,0,0,.55),
        0 0 60px rgba(232,30,255,.12);
    position:relative;
    margin-bottom:1.5rem;
    display:flex;align-items:center;justify-content:center;
    overflow:hidden;
}
.welcome-app-icon::after{
    content:'';
    position:absolute;
    width:12px;height:12px;
    background:radial-gradient(circle, #e81fff 0%, transparent 70%);
    border-radius:50%;
    top:36%;left:58%;
    filter:blur(3px);
}
.welcome-icon-inner{
    font-size:2.4rem;
    filter:drop-shadow(0 2px 8px rgba(0,0,0,.6));
    z-index:1;
}

/* Hero title */
.welcome-title{
    font-family:'Outfit',sans-serif;
    font-size:1.85rem;
    font-weight:700;
    color:#f5f5f7;
    letter-spacing:-.02em;
    margin-bottom:2rem;
    line-height:1.25;
}

/* Quick-action icon row */
.welcome-icon-row{
    display:flex;gap:1rem;justify-content:center;
    margin-bottom:2.5rem;
}
.wq-btn{
    width:52px;height:52px;
    background:rgba(255,255,255,.07);
    border:1px solid rgba(255,255,255,.1);
    border-radius:50%;
    display:flex;align-items:center;justify-content:center;
    font-size:1.3rem;
    cursor:pointer;
    transition:all .18s;
    box-shadow:0 4px 16px rgba(0,0,0,.3);
}
.wq-btn:hover{
    background:rgba(255,255,255,.14);
    border-color:rgba(255,255,255,.25);
    transform:scale(1.08);
}
.wq-dot{
    width:5px;height:5px;border-radius:50%;
    background:#e81fff;margin:3px auto 0;
}

/* Suggestion pills */
.welcome-pills{display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;max-width:560px;margin-bottom:1.5rem;}
.pill{
    background:rgba(255,255,255,.05);
    border:1px solid rgba(255,255,255,.09);
    border-radius:999px;padding:.42rem 1rem;
    font-size:.8rem;color:rgba(255,255,255,.5);
    cursor:pointer;transition:all .18s;
}
.pill:hover{background:rgba(255,255,255,.1);color:rgba(255,255,255,.85);}
.disclaimer{margin-top:1rem;font-size:.7rem;color:rgba(255,255,255,.2);letter-spacing:.03em;}
/* ═══════════════════════════════════════════════════════════════════════════════ */

/* ── Chat messages ── */
[data-testid="stChatMessage"]{background:transparent!important;border:none!important;padding:.2rem 0!important;}
.stExpander{background:rgba(255,255,255,.03)!important;border:1px solid rgba(255,255,255,.07)!important;border-radius:10px!important;}

/* ── Section headings ── */
.section-heading{font-family:'Outfit',sans-serif;font-size:1.1rem;font-weight:700;color:#f5f5f7;margin:1.4rem 0 .6rem 0;padding-bottom:.3rem;border-bottom:1px solid rgba(255,255,255,.07);}

/* ── Cards ── */
.ex-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:.85rem 1.1rem;margin-bottom:.55rem;display:flex;align-items:center;justify-content:space-between;gap:1rem;transition:background .2s;}
.ex-card:hover{background:rgba(255,255,255,.09);}
.ex-name{font-weight:600;font-size:.93rem;color:#f5f5f7;}
.ex-meta{font-size:.76rem;color:rgba(255,255,255,.38);margin-top:2px;}
.ex-tip{font-size:.73rem;color:rgba(120,180,255,.8);margin-top:3px;}
.ex-sets{font-family:'Outfit',sans-serif;font-weight:700;font-size:.88rem;white-space:nowrap;color:#a5b4fc;}
.yoga-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:.85rem 1.1rem;margin-bottom:.55rem;}
.yoga-name{font-weight:600;font-size:.91rem;color:#f5f5f7;}
.yoga-hold{font-size:.76rem;color:rgba(167,139,250,.85);margin-top:2px;}
.yoga-benefit{font-size:.73rem;color:rgba(255,255,255,.35);margin-top:2px;}
.meal-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:1rem 1.2rem;margin-bottom:.65rem;}
.meal-title{font-weight:600;font-size:.88rem;color:#f5f5f7;margin-bottom:.45rem;}
.meal-item{font-size:.81rem;color:rgba(255,255,255,.48);padding:.16rem 0 .16rem .8rem;border-left:2px solid rgba(120,180,255,.3);margin-bottom:.18rem;}
.tip-item{font-size:.82rem;color:rgba(255,255,255,.48);padding:.28rem 0;display:flex;align-items:flex-start;gap:.5rem;}
.macro-box{border-radius:14px;padding:.9rem;text-align:center;}
.macro-val{font-size:1.35rem;font-weight:800;font-family:'Outfit',sans-serif;}
.macro-lbl{font-size:.73rem;color:rgba(255,255,255,.38);margin-top:3px;}
.profile-badge{background:linear-gradient(135deg,rgba(80,80,90,.5),rgba(60,60,70,.5));border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:.75rem 1rem;margin-bottom:1rem;font-size:.82rem;color:rgba(255,255,255,.55);}
.profile-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:1rem 1.2rem;margin-bottom:.5rem;cursor:pointer;transition:all .2s;}
.profile-card.active{background:rgba(100,100,115,.25);border-color:rgba(255,255,255,.2);}
.profile-card:hover{background:rgba(255,255,255,.09);}
.water-note{background:rgba(6,182,212,.07);border:1px solid rgba(6,182,212,.18);border-radius:12px;padding:.7rem 1rem;font-size:.82rem;color:rgba(255,255,255,.48);margin-bottom:1rem;}
/* ── Hide the Streamlit tab bar (navigation is via icon buttons + back button) ── */
[data-testid="stTabs"] [role="tablist"]{display:none!important;}
[data-testid="stTabs"]{border-top:none!important;padding-top:0!important;}
</style>
""", unsafe_allow_html=True)


# ── Cached resources ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model…")
def get_llm():
    endpoint = HuggingFaceEndpoint(
        repo_id=REPO_ID,
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.5,
        max_new_tokens=512,
    )
    return ChatHuggingFace(llm=endpoint)

@st.cache_resource(show_spinner="Loading knowledge base…")
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

# ── Session state ──────────────────────────────────────────────────────────────
def _default_profile(name="My Profile"):
    return {
        "id":           str(uuid.uuid4()),
        "name":         name,
        "age":          25,
        "weight":       70.0,
        "height":       170.0,
        "gender":       "Male",
        "activity":     ACTIVITY_OPTIONS[2],
        "goal":         "General Fitness",
        # Medical fields
        "blood_type":   "",
        "conditions":   "",
        "allergies":    "",
        "medications":  "",
        "emergency_name":  "",
        "emergency_phone": "",
        "doctor_name":  "",
        "doctor_phone": "",
        "notes":        "",
    }

# ── Today helpers (must be before session state) ────────────────────────────
today_idx  = datetime.now().weekday()
today_name = DAYS[today_idx]
gym_today  = GYM_SPLITS[today_idx]
yoga_today = YOGA_FLOWS[today_idx]

if "conversations"     not in st.session_state: st.session_state.conversations     = []
if "active_id"         not in st.session_state: st.session_state.active_id         = None
if "current_msgs"      not in st.session_state: st.session_state.current_msgs      = []
if "profiles"          not in st.session_state: st.session_state.profiles          = [_default_profile("My Profile")]
if "active_profile_id" not in st.session_state: st.session_state.active_profile_id = st.session_state.profiles[0]["id"]
if "show_add_profile"  not in st.session_state: st.session_state.show_add_profile  = False
if "edit_mode"         not in st.session_state: st.session_state.edit_mode         = False
if "selected_day_idx"  not in st.session_state: st.session_state.selected_day_idx  = today_idx
if "pending_question"  not in st.session_state: st.session_state.pending_question  = ""
if "switch_to_tab"     not in st.session_state: st.session_state.switch_to_tab     = None
if "go_to_chat"        not in st.session_state: st.session_state.go_to_chat        = False

def active_profile():
    for p in st.session_state.profiles:
        if p["id"] == st.session_state.active_profile_id:
            return p
    return st.session_state.profiles[0]

def new_chat():
    if st.session_state.current_msgs:
        title = st.session_state.current_msgs[0]["content"][:40] + "…"
        st.session_state.conversations.insert(0, {
            "id":       len(st.session_state.conversations),
            "title":    title,
            "messages": st.session_state.current_msgs.copy(),
            "time":     datetime.now().strftime("%b %d, %H:%M"),
        })
    st.session_state.current_msgs = []
    st.session_state.active_id    = None

def load_conversation(conv_id):
    st.session_state.active_id = conv_id

def get_active_messages():
    if st.session_state.active_id is not None:
        for c in st.session_state.conversations:
            if c["id"] == st.session_state.active_id:
                return c["messages"], True
    return st.session_state.current_msgs, False


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Logo with generated image ──
    logo_uri = b64_img(f"{ASSETS}/medibot_logo.png")
    if logo_uri:
        st.markdown(f"""
        <div class='sb-logo'>
            <img src='{logo_uri}' style='width:64px;height:64px;border-radius:16px;
                box-shadow:0 4px 20px rgba(0,0,0,.5);margin-bottom:.5rem;'/>
            <div class='sb-logo-title'>MediBot</div>
            <div class='sb-logo-sub'>AI Health &amp; Fitness</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='sb-logo'>
            <span class='sb-logo-icon'>🪦</span>
            <div class='sb-logo-title'>MediBot</div>
            <div class='sb-logo-sub'>AI Health &amp; Fitness</div>
        </div>""", unsafe_allow_html=True)

    if st.button("＋  New Chat", use_container_width=True, type="primary"):
        new_chat(); st.rerun()

    st.divider()


    # Chat history
    if st.session_state.conversations:
        st.markdown("<div class='hist-label'>Recent chats</div>", unsafe_allow_html=True)
        for conv in st.session_state.conversations:
            if st.button(f"💬  {conv['title']}", key=f"hist_{conv['id']}",
                         use_container_width=True, help=conv["time"]):
                load_conversation(conv["id"]); st.rerun()
    else:
        st.markdown("""
        <div style='padding:1.5rem .5rem;text-align:center;color:rgba(255,255,255,.2);font-size:.8rem;line-height:1.7;'>
            Your conversations<br>will appear here.
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>" * 3, unsafe_allow_html=True)
    st.markdown("""
    <div style='position:absolute;bottom:1.2rem;left:0;right:0;text-align:center;
                font-size:.65rem;color:rgba(255,255,255,.15);padding:0 1rem;'>
        ⚕️ For informational use only.<br>Consult a physician for medical advice.
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════
# ── Auto-navigate to Medical Chat tab if back button was clicked ──────────────
if st.session_state.go_to_chat:
    st.session_state.go_to_chat = False
    import streamlit.components.v1 as _nav
    _nav.html("""
    <script>
    (function(){
        // Try by text content first (most reliable)
        var found = false;
        var btns = window.parent.document.querySelectorAll('button[role="tab"]');
        for(var i=0;i<btns.length;i++){
            if(btns[i].innerText && btns[i].innerText.toLowerCase().includes('medical')){
                btns[i].click(); found=true; break;
            }
        }
        // Fallback: click first tab
        if(!found && btns[0]) btns[0].click();
    })();
    </script>
    """, height=0)

tab_chat, tab_fitness, tab_nutrition, tab_profile = st.tabs(
    ["🩺 Medical Chat", "🏋️ Daily Fitness", "🥗 Nutrition Guide", "👤 Profile"])

# ── Compute personalised macros for active profile ─────────────────────────────
ap     = active_profile()
bmr    = calc_bmr(ap["weight"], ap["height"], ap["age"], ap["gender"])
tdee   = bmr * ACTIVITY_MULTIPLIERS[ap["activity"]]
macros = calc_macros(ap["weight"], tdee, ap["goal"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – MEDICAL CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    msgs, read_only = get_active_messages()

    if not msgs:
        import streamlit.components.v1 as stc
        suggestions = [
            "What are the symptoms of diabetes?",
            "How is hypertension treated?",
            "What causes pneumonia?",
            "Signs of a heart attack?",
            "How does asthma affect breathing?",
            "What is the treatment for anemia?",
        ]

        # ── MediBot logo ──────────────────────────────────────────────────────
        logo_uri = b64_img(f"{ASSETS}/medibot_logo.png")
        if logo_uri:
            st.markdown(f"""
            <div style='text-align:center;margin-top:2rem;margin-bottom:1.2rem;'>
                <img src='{logo_uri}'
                     style='width:90px;height:90px;border-radius:24px;
                            box-shadow:0 0 0 1px rgba(255,255,255,.1),
                                       0 18px 50px rgba(0,0,0,.55),
                                       0 0 70px rgba(6,182,212,.14);'
                     alt='MediBot'/>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div style='text-align:center;font-size:3.5rem;margin:2rem 0 1.2rem;'>🪦</div>",
                unsafe_allow_html=True)

        # ── Hero title ────────────────────────────────────────────────────────
        st.markdown("""
        <div style='text-align:center;margin-bottom:1.8rem;'>
            <div style='font-family:Outfit,sans-serif;font-size:1.7rem;font-weight:700;
                        color:#f5f5f7;letter-spacing:-.02em;'>How can I help you today?</div>
        </div>""", unsafe_allow_html=True)

        # ── Icon nav buttons — JS clicks the Streamlit tab button directly ────
        stc.html("""
        <style>
        *{box-sizing:border-box;margin:0;padding:0;}
        body{background:transparent;font-family:Inter,sans-serif;}
        .ico-row{display:flex;gap:1rem;justify-content:center;align-items:flex-start;padding:4px 0;}
        .ico-wrap{display:flex;flex-direction:column;align-items:center;gap:6px;
                  cursor:pointer;-webkit-tap-highlight-color:transparent;}
        .ico-btn{
            width:56px;height:56px;
            background:rgba(255,255,255,.09);
            border:1px solid rgba(255,255,255,.13);
            border-radius:50%;
            display:flex;align-items:center;justify-content:center;
            font-size:1.5rem;
            transition:background .15s,transform .15s;
            box-shadow:0 4px 18px rgba(0,0,0,.4);
        }
        .ico-btn:hover,.ico-btn:active{background:rgba(255,255,255,.18);transform:scale(1.1);}
        .ico-label{font-size:11px;color:rgba(255,255,255,.4);letter-spacing:.04em;}
        .dot{width:5px;height:5px;border-radius:50%;background:#06b6d4;margin:4px auto 0;}
        </style>
        <div class="ico-row">
          <div class="ico-wrap">
            <div class="ico-btn">💬<div class="dot"></div></div>
            <span class="ico-label">Chat</span>
          </div>
          <div class="ico-wrap" onclick="switchTab(1)">
            <div class="ico-btn">🏋️</div>
            <span class="ico-label">Fitness</span>
          </div>
          <div class="ico-wrap" onclick="switchTab(2)">
            <div class="ico-btn">🥗</div>
            <span class="ico-label">Nutrition</span>
          </div>
          <div class="ico-wrap" onclick="openProfile()">
            <div class="ico-btn">👤</div>
            <span class="ico-label">Profile</span>
          </div>
        </div>
        <script>
        function switchTab(n){
            var tabs=window.parent.document.querySelectorAll('button[role="tab"]');
            if(tabs[n]) tabs[n].click();
        }
        function openProfile(){
            var tabs=window.parent.document.querySelectorAll('button[role="tab"]');
            if(tabs[3]) tabs[3].click();
        }
        </script>
        """, height=100, scrolling=False)

        # ── Suggestion pills — real Streamlit buttons styled as rounded pills ─
        st.markdown("""
        <style>
        div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button{
            background:rgba(255,255,255,.05)!important;
            border:1px solid rgba(255,255,255,.09)!important;
            border-radius:999px!important;
            color:rgba(255,255,255,.55)!important;
            font-size:.82rem!important;
            font-weight:400!important;
            padding:.48rem 1rem!important;
            transition:all .18s!important;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button:hover{
            background:rgba(255,255,255,.1)!important;
            color:rgba(255,255,255,.9)!important;
            border-color:rgba(255,255,255,.22)!important;
        }
        </style>""", unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1.5rem'>", unsafe_allow_html=True)
        for i in range(0, len(suggestions), 2):
            row = suggestions[i:i+2]
            cols = st.columns(len(row))
            for col, q in zip(cols, row):
                with col:
                    if st.button(q, key=f"sq_{i}_{q[:8]}", use_container_width=True):
                        st.session_state.pending_question = q
                        st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""
        <p style='text-align:center;margin-top:1.2rem;font-size:.7rem;
                  color:rgba(255,255,255,.18);'>
            ⚕️ For informational purposes only &mdash; not a substitute for professional medical advice.
        </p>""", unsafe_allow_html=True)

    else:
        if read_only:
            st.info("📖 Viewing past conversation — start a **New Chat** to ask more questions.", icon="ℹ️")
        with st.container():
            for msg in msgs:
                avatar = "👤" if msg["role"] == "user" else "🩺"
                with st.chat_message(msg["role"], avatar=avatar):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        with st.expander("📄 Sources", expanded=False):
                            for src in msg["sources"]:
                                st.markdown(f"""
                                <div style='border-left:3px solid rgba(99,179,237,.5);padding:.6rem 1rem;
                                            margin-bottom:.4rem;background:rgba(99,179,237,.04);border-radius:0 6px 6px 0;'>
                                    <span style='color:rgba(99,179,237,.8);font-size:.75rem;font-weight:600;'>Page {src['page']}</span>
                                    <p style='color:rgba(255,255,255,.5);font-size:.8rem;margin:.3rem 0 0 0;line-height:1.5;'>{src['text']}</p>
                                </div>""", unsafe_allow_html=True)

    if not read_only:
        if not HF_TOKEN:
            st.error("⚠️ HF_TOKEN not found in `.env`.")
            st.stop()
        user_input = st.chat_input("Ask a medical question…")
        # Handle suggestion pill click – auto-submit the pending question
        if not user_input and st.session_state.pending_question:
            user_input = st.session_state.pending_question
            st.session_state.pending_question = ""
        if user_input:
            with st.chat_message("user", avatar="👤"):
                st.markdown(user_input)
            st.session_state.current_msgs.append({"role": "user", "content": user_input})
            with st.chat_message("assistant", avatar="🩺"):
                with st.spinner("Thinking…"):
                    try:
                        db    = get_vectorstore()
                        llm   = get_llm()
                        personalized_prompt = build_prompt(active_profile())
                        chain = create_retrieval_chain(
                            db.as_retriever(search_kwargs={"k": 3}),
                            create_stuff_documents_chain(llm, personalized_prompt),
                        )
                        result  = chain.invoke({"input": user_input})
                        answer  = result["answer"]
                        context = result.get("context", [])
                        st.markdown(answer)
                        sources = []
                        if context:
                            with st.expander("📄 Sources", expanded=False):
                                for doc in context:
                                    page    = doc.metadata.get("page", "N/A")
                                    preview = doc.page_content[:280] + "…" if len(doc.page_content) > 280 else doc.page_content
                                    sources.append({"page": page, "text": preview})
                                    st.markdown(f"""
                                    <div style='border-left:3px solid rgba(99,179,237,.5);padding:.6rem 1rem;
                                                margin-bottom:.4rem;background:rgba(99,179,237,.04);border-radius:0 6px 6px 0;'>
                                        <span style='color:rgba(99,179,237,.8);font-size:.75rem;font-weight:600;'>Page {page}</span>
                                        <p style='color:rgba(255,255,255,.5);font-size:.8rem;margin:.3rem 0 0 0;line-height:1.5;'>{preview}</p>
                                    </div>""", unsafe_allow_html=True)
                        st.session_state.current_msgs.append({"role": "assistant", "content": answer, "sources": sources})
                    except Exception as e:
                        err = f"Sorry, something went wrong: {str(e)}"
                        st.error(err)
                        st.session_state.current_msgs.append({"role": "assistant", "content": err})
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – DAILY FITNESS
# ══════════════════════════════════════════════════════════════════════════════
with tab_fitness:
    # ── Back button ───────────────────────────────────────────────────────────
    import streamlit.components.v1 as _stc
    st.markdown("""
    <style>
    div[data-testid="stButton"].back-wrap>button{
        background:rgba(255,255,255,.06)!important;
        border:1px solid rgba(255,255,255,.1)!important;
        border-radius:10px!important;
        color:rgba(255,255,255,.55)!important;
        font-size:.82rem!important;
        font-weight:400!important;
        padding:.38rem .9rem!important;
        transition:all .18s!important;
        min-height:unset!important;
    }
    div[data-testid="stButton"].back-wrap>button:hover{
        background:rgba(255,255,255,.12)!important;
        color:#f5f5f7!important;
        border-color:rgba(255,255,255,.22)!important;
        transform:translateX(-2px)!important;
    }
    </style>""", unsafe_allow_html=True)
    st.markdown('<div class="back-wrap">', unsafe_allow_html=True)
    if st.button("←  Back to Chat", key="back_fitness"):
        st.session_state.go_to_chat = True
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Resolve selected day ─────────────────────────────────────────────────────
    sel_idx  = st.session_state.selected_day_idx
    sel_name = DAYS[sel_idx]
    gym_sel  = GYM_SPLITS[sel_idx]
    yoga_sel = YOGA_FLOWS[sel_idx]
    is_viewing_today = (sel_idx == today_idx)

    # ── Profile badge ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class='profile-badge'>
        👤 <strong style='color:#e2e8f0;'>{ap["name"]}</strong>
        &nbsp;·&nbsp; {ap["gender"]} &nbsp;·&nbsp; {ap["age"]} yrs &nbsp;·&nbsp;
        {ap["weight"]} kg &nbsp;·&nbsp; {ap["height"]} cm &nbsp;·&nbsp;
        🎯 <strong style='color:#a5b4fc;'>{ap["goal"]}</strong>
        &nbsp;·&nbsp; 🔥 <strong style='color:#fb923c;'>{macros["calories"]} kcal/day</strong>
    </div>""", unsafe_allow_html=True)

    # ── Interactive Day Switcher ───────────────────────────────────────────────
    st.markdown("""
    <style>
    /* Day switcher pill buttons */
    div[data-testid="column"] div[data-testid="stButton"] button {
        width:100%!important;border-radius:12px!important;
        font-family:'Outfit',sans-serif!important;
        font-size:.8rem!important;font-weight:700!important;
        padding:.55rem .2rem!important;transition:all .18s!important;
        letter-spacing:.03em;
    }
    </style>""", unsafe_allow_html=True)

    day_cols = st.columns(7, gap="small")
    for i, (dcol, day) in enumerate(zip(day_cols, DAYS)):
        split    = GYM_SPLITS[i]
        is_sel   = (i == sel_idx)
        is_tod   = (i == today_idx)
        label    = f"{split['icon']}\n{day[:3]}"
        if is_tod:
            label = f"{split['icon']}\n{day[:3]} ★"
        with dcol:
            if st.button(label, key=f"day_pill_{i}",
                         use_container_width=True,
                         type="primary" if is_sel else "secondary"):
                st.session_state.selected_day_idx = i
                st.rerun()

    # ── Day heading ───────────────────────────────────────────────────────────
    today_banner = ""
    if is_viewing_today:
        today_banner = f"<span style='font-size:.75rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:{gym_sel['color']};background:rgba(255,255,255,.06);border-radius:999px;padding:.25rem .75rem;margin-left:.6rem;vertical-align:middle;'>Today</span>"
    else:
        today_banner = f"<span style='font-size:.75rem;color:rgba(255,255,255,.28);background:rgba(255,255,255,.04);border-radius:999px;padding:.25rem .75rem;margin-left:.6rem;vertical-align:middle;'>Today is {DAYS[today_idx][:3]}</span>"

    st.markdown(f"""
    <div style='margin:1.1rem 0 .6rem 0;display:flex;align-items:center;gap:.2rem;flex-wrap:wrap;'>
        <span style='font-family:Outfit,sans-serif;font-size:1.65rem;font-weight:800;
            background:linear-gradient(135deg,{gym_sel["color"]},#b794f4);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;'>
            {gym_sel["icon"]} {sel_name} — {gym_sel["name"]}
        </span>
        {today_banner}
    </div>""", unsafe_allow_html=True)

    col_gym, col_yoga = st.columns([1, 1], gap="large")

    # ── GYM WORKOUT ──────────────────────────────────────────────────────────
    with col_gym:
        st.markdown(f"""
        <div style='font-family:Outfit,sans-serif;font-size:1rem;font-weight:700;
                    color:{gym_sel["color"]};letter-spacing:.04em;text-transform:uppercase;
                    margin-bottom:.85rem;display:flex;align-items:center;gap:.5rem;'>
            {gym_sel["icon"]} Gym Workout &nbsp;<span style='color:rgba(255,255,255,.25);font-weight:400;font-size:.8rem;text-transform:none;letter-spacing:0;'>· {gym_sel["name"]}</span>
        </div>""", unsafe_allow_html=True)

        for idx_ex, ex in enumerate(gym_sel["exercises"]):
            img_src = b64_img(EXERCISE_IMG_MAP.get(ex["name"], ""))
            img_html = f"""<img src='{img_src}'
                style='width:88px;height:88px;object-fit:cover;
                       border-radius:10px;flex-shrink:0;
                       border:1px solid rgba(255,255,255,.08);'
                alt='{ex["name"]}'/>""".replace("\n"," ") if img_src else ""

            accent = gym_sel["color"]
            st.markdown(f"""
            <div style='
                display:flex;align-items:center;gap:.9rem;
                background:rgba(255,255,255,.04);
                border:1px solid rgba(255,255,255,.07);
                border-left:3px solid {accent};
                border-radius:12px;padding:.85rem 1rem;
                margin-bottom:.6rem;
                transition:background .2s;
            '>
                {img_html}
                <div style='flex:1;min-width:0;'>
                    <div style='font-weight:700;font-size:.95rem;color:#e2e8f0;margin-bottom:3px;'>{ex["name"]}</div>
                    <div style='font-size:.75rem;color:rgba(255,255,255,.38);margin-bottom:4px;'>Rest: {ex["rest"]}</div>
                    <div style='font-size:.73rem;color:rgba(99,179,237,.7);'>💡 {ex["tip"]}</div>
                </div>
                <div style='
                    font-family:Outfit,sans-serif;font-weight:800;
                    font-size:.95rem;color:{accent};
                    background:rgba(255,255,255,.05);
                    border-radius:8px;padding:.4rem .65rem;
                    white-space:nowrap;flex-shrink:0;text-align:center;
                '>{ex["sets"]}</div>
            </div>""", unsafe_allow_html=True)

        intensity, note = INTENSITY_NOTE.get(ap["goal"], ("🟡 Moderate", "Adjust to your level"))
        st.markdown(f"""
        <div style='background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);
                    border-radius:10px;padding:.7rem 1rem;margin-top:.3rem;
                    font-size:.8rem;color:rgba(255,255,255,.4);'>
            <strong style='color:#e2e8f0;'>Intensity for your goal:</strong>&nbsp;
            {intensity} — {note}
        </div>""", unsafe_allow_html=True)

    # ── YOGA ALTERNATIVE ─────────────────────────────────────────────────────
    with col_yoga:
        st.markdown(f"""
        <div style='font-family:Outfit,sans-serif;font-size:1rem;font-weight:700;
                    color:#06b6d4;letter-spacing:.04em;text-transform:uppercase;
                    margin-bottom:.85rem;display:flex;align-items:center;gap:.5rem;'>
            {yoga_sel["icon"]} Yoga Alternative
            <span style='color:rgba(255,255,255,.25);font-weight:400;font-size:.8rem;
                         text-transform:none;letter-spacing:0;'>· {yoga_sel["name"]}</span>
        </div>""", unsafe_allow_html=True)

        for pose in yoga_sel["poses"]:
            pose_img_path = YOGA_IMG_MAP.get(pose["name"], YOGA_IMAGE)
            pose_uri      = b64_img(pose_img_path)
            img_html = f"""<img src='{pose_uri}'
                style='width:88px;height:88px;object-fit:cover;
                       object-position:center top;
                       border-radius:10px;flex-shrink:0;
                       border:1px solid rgba(6,182,212,.15);'
                alt='{pose["name"]}'/>""".replace("\n"," ") if pose_uri else ""

            st.markdown(f"""
            <div style='
                display:flex;align-items:center;gap:.9rem;
                background:rgba(255,255,255,.04);
                border:1px solid rgba(255,255,255,.07);
                border-left:3px solid #06b6d4;
                border-radius:12px;padding:.85rem 1rem;
                margin-bottom:.6rem;
            '>
                {img_html}
                <div style='flex:1;min-width:0;'>
                    <div style='font-weight:700;font-size:.93rem;color:#e2e8f0;margin-bottom:3px;'>{pose["name"]}</div>
                    <div style='font-size:.75rem;color:rgba(167,139,250,.8);margin-bottom:3px;'>⏱ {pose["hold"]}</div>
                    <div style='font-size:.72rem;color:rgba(255,255,255,.35);'>✨ {pose["benefit"]}</div>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div style='background:rgba(6,182,212,.05);border:1px solid rgba(6,182,212,.15);
                    border-radius:10px;padding:.7rem 1rem;margin-top:.3rem;
                    font-size:.8rem;color:rgba(255,255,255,.4);'>
            <strong style='color:#67e8f9;'>💡 Yoga Tip:</strong>&nbsp;
            Always warm up 2–3 min first. Never force a pose — breathe through
            discomfort but stop at pain.
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – NUTRITION GUIDE
# ══════════════════════════════════════════════════════════════════════════════
with tab_nutrition:
    # ── Back button ───────────────────────────────────────────────────────────
    st.markdown('<div class="back-wrap">', unsafe_allow_html=True)
    if st.button("←  Back to Chat", key="back_nutrition"):
        st.session_state.go_to_chat = True
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    plan_key = (ap["gender"], ap["goal"])
    plan     = MEAL_PLANS.get(plan_key)

    # Header
    goal_icon = {"Muscle Gain":"💪","Weight Loss":"🔥","General Fitness":"⚡",
                 "Toning & Lean Muscle":"🌸","Flexibility & Wellness":"🧘"}.get(ap["goal"], "🥗")
    st.markdown(f"""
    <div style='margin-bottom:1rem;'>
        <div style='font-family:Outfit,sans-serif;font-size:1.75rem;font-weight:800;
                    background:linear-gradient(135deg,#10b981,#3b82f6);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;'>
            {goal_icon} {ap["goal"]} · Nutrition Plan
        </div>
        <div style='font-size:.83rem;color:rgba(255,255,255,.35);margin-top:.25rem;'>
            Personalised for <strong style='color:#e2e8f0;'>{ap["name"]}</strong>
            · {ap["gender"]} · {ap["age"]} yrs · {ap["weight"]} kg · {ap["height"]} cm · {ap["activity"]}
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Personalised macro cards ──────────────────────────────────────────────
    st.markdown("<div class='section-heading'>📊 Your Personalised Daily Targets</div>", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    macro_cards = [
        (c1, macros["calories"], "kcal", "🔥 Calories",  "#ef4444", "rgba(239,68,68,.1)",  "rgba(239,68,68,.25)"),
        (c2, macros["protein"],  "g",    "💪 Protein",   "#60a5fa", "rgba(59,130,246,.1)", "rgba(59,130,246,.25)"),
        (c3, macros["carbs"],    "g",    "⚡ Carbs",     "#fbbf24", "rgba(234,179,8,.1)",  "rgba(234,179,8,.25)"),
        (c4, macros["fat"],      "g",    "🥑 Fat",       "#c084fc", "rgba(168,85,247,.1)", "rgba(168,85,247,.25)"),
        (c5, macros["tdee"],     "kcal", "⚙️ TDEE",     "#34d399", "rgba(16,185,129,.1)", "rgba(16,185,129,.25)"),
    ]
    for col, val, unit, label, color, bg, border in macro_cards:
        with col:
            st.markdown(f"""
            <div style='background:{bg};border:1px solid {border};border-radius:12px;padding:.85rem .5rem;text-align:center;'>
                <div style='font-size:1.25rem;font-weight:800;color:{color};font-family:Outfit,sans-serif;'>{val}<span style='font-size:.7rem;font-weight:500;margin-left:2px;'>{unit}</span></div>
                <div style='font-size:.7rem;color:rgba(255,255,255,.4);margin-top:3px;'>{label}</div>
            </div>""", unsafe_allow_html=True)

    # BMR note
    st.markdown(f"""
    <div style='margin-top:.7rem;font-size:.78rem;color:rgba(255,255,255,.3);'>
        Based on <strong style='color:rgba(255,255,255,.5);'>BMR = {macros["bmr"]} kcal</strong>
        (Mifflin-St Jeor) · TDEE = {macros["tdee"]} kcal · Goal adjustment: {GOAL_CALORIE_DELTA.get(ap["goal"],0):+d} kcal
    </div>""", unsafe_allow_html=True)

    # Hydration
    water = "3–4 L" if ap["gender"] == "Male" else "2–3 L"
    st.markdown(f"""
    <div class='water-note' style='margin-top:.8rem;'>
        💧 <strong style='color:#67e8f9;'>Hydration target for {ap["name"]}:</strong> {water} water/day ·
        Start each morning with a glass before coffee or tea.
    </div>""", unsafe_allow_html=True)

    # Food image — 300px thumbnail, right-aligned beside macro cards
    food_img = FOOD_IMAGES.get(ap["goal"], f"{ASSETS}/food_balanced.png")
    if os.path.exists(food_img):
        food_uri = b64_img(food_img)
        if food_uri:
            st.markdown(f"""
            <div style='display:flex;justify-content:flex-start;margin-top:.8rem;margin-bottom:.2rem;'>
                <div style='text-align:center;'>
                    <img src='{food_uri}'
                        style='width:180px;height:145px;object-fit:cover;
                               border-radius:12px;
                               border:1px solid rgba(255,255,255,.08);
                               box-shadow:0 6px 20px rgba(0,0,0,.4);'
                        alt='Recommended foods for {ap["goal"]}'/>
                    <div style='font-size:.7rem;color:rgba(255,255,255,.28);
                                margin-top:.45rem;letter-spacing:.03em;'>
                        🍽 Recommended foods · {ap["goal"]}
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

    if not plan:
        st.warning("Meal plan not available for this profile combination. Please update your profile.")
    else:
        st.markdown("<div class='section-heading'>🍽️ Daily Meal Plan</div>", unsafe_allow_html=True)
        for meal_name, items in plan["meals"].items():
            items_html = "".join(f"<div class='meal-item'>• {item}</div>" for item in items)
            st.markdown(f"""
            <div class='meal-card'>
                <div class='meal-title'>{meal_name}</div>
                {items_html}
            </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-heading'>💡 Nutrition Tips for Your Goal</div>", unsafe_allow_html=True)
        for tip in plan["tips"]:
            st.markdown(f"""
            <div class='tip-item'>
                <span style='color:#63b3ed;font-size:.9rem;'>✓</span>
                <span>{tip}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);
                border-radius:12px;padding:1rem 1.2rem;font-size:.76rem;color:rgba(255,255,255,.28);line-height:1.7;'>
        ⚕️ <strong style='color:rgba(255,255,255,.45);'>Disclaimer:</strong>
        Calorie & macro figures are estimates based on the Mifflin-St Jeor equation and standard activity multipliers.
        Actual needs vary by genetics, health conditions, and lifestyle.
        Always consult a registered dietitian or physician before making major dietary changes.
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – PROFILE
# ══════════════════════════════════════════════════════════════════════════════
with tab_profile:
    ap_full = active_profile()

    # ── Back button ────────────────────────────────────────────────────────────
    st.markdown('<div class="back-wrap">', unsafe_allow_html=True)
    if st.button("←  Back to Chat", key="back_profile"):
        st.session_state.go_to_chat = True
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Page header ────────────────────────────────────────────────────────────
    bmi_val = round(ap_full["weight"] / ((ap_full["height"]/100)**2), 1)
    bmi_cat = ("Underweight" if bmi_val < 18.5
               else "Normal" if bmi_val < 25
               else "Overweight" if bmi_val < 30
               else "Obese")
    bmi_color = ("#34d399" if bmi_val < 25 else "#fbbf24" if bmi_val < 30 else "#f87171")

    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:1.5rem;margin-bottom:2rem;
                 background:linear-gradient(135deg,rgba(255,255,255,.05),rgba(255,255,255,.02));
                 border:1px solid rgba(255,255,255,.08);border-radius:20px;padding:1.5rem 2rem;'>
        <div style='width:72px;height:72px;border-radius:50%;
                    background:linear-gradient(135deg,#06b6d4,#6366f1);
                    display:flex;align-items:center;justify-content:center;
                    font-size:2rem;flex-shrink:0;'>
            👤
        </div>
        <div style='flex:1;'>
            <div style='font-family:Outfit,sans-serif;font-size:1.5rem;font-weight:700;color:#f5f5f7;'>{ap_full["name"]}</div>
            <div style='font-size:.85rem;color:rgba(255,255,255,.45);margin-top:.2rem;'>
                {ap_full["gender"]} · {ap_full["age"]} yrs · {ap_full["weight"]} kg · {ap_full["height"]} cm
            </div>
        </div>
        <div style='text-align:center;background:rgba(255,255,255,.05);
                    border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:.8rem 1.4rem;'>
            <div style='font-size:1.6rem;font-weight:800;color:{bmi_color};'>{bmi_val}</div>
            <div style='font-size:.65rem;color:rgba(255,255,255,.35);letter-spacing:.06em;'>BMI · {bmi_cat}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Edit form ──────────────────────────────────────────────────────────────
    BLOOD_TYPES = ["", "A+", "A−", "B+", "B−", "AB+", "AB−", "O+", "O−"]

    with st.form("full_profile_form", clear_on_submit=False):
        st.markdown("### 🧍 Personal Details")
        c1, c2 = st.columns(2)
        with c1:
            f_name   = st.text_input("Full Name", value=ap_full["name"])
            f_age    = st.number_input("Age", 10, 100, int(ap_full["age"]))
            f_weight = st.number_input("Weight (kg)", 30.0, 250.0, float(ap_full["weight"]), 0.5)
        with c2:
            f_gender = st.selectbox("Gender", ["Male", "Female"],
                                    index=0 if ap_full["gender"] == "Male" else 1)
            f_height = st.number_input("Height (cm)", 100.0, 250.0, float(ap_full["height"]), 0.5)
            f_blood  = st.selectbox("Blood Type", BLOOD_TYPES,
                                    index=BLOOD_TYPES.index(ap_full.get("blood_type",""))
                                    if ap_full.get("blood_type","") in BLOOD_TYPES else 0)

        st.markdown("---")
        st.markdown("### 🏋️ Fitness & Goals")
        c3, c4 = st.columns(2)
        with c3:
            f_activity = st.selectbox("Activity Level", ACTIVITY_OPTIONS,
                                      index=ACTIVITY_OPTIONS.index(ap_full["activity"]))
        with c4:
            goal_opts  = GOAL_OPTIONS[f_gender]
            f_goal     = st.selectbox("Fitness Goal", goal_opts,
                                      index=goal_opts.index(ap_full["goal"])
                                      if ap_full["goal"] in goal_opts else 0)

        st.markdown("---")
        st.markdown("### 🏥 Medical Information")
        f_conditions  = st.text_area("Medical Conditions / Diagnoses",
                                     value=ap_full.get("conditions",""),
                                     placeholder="e.g. Type 2 Diabetes, Hypertension, Asthma…",
                                     height=90)
        f_allergies   = st.text_area("Allergies",
                                     value=ap_full.get("allergies",""),
                                     placeholder="e.g. Penicillin, Peanuts, Latex…",
                                     height=70)
        f_medications = st.text_area("Current Medications",
                                     value=ap_full.get("medications",""),
                                     placeholder="e.g. Metformin 500 mg, Lisinopril 10 mg…",
                                     height=90)
        f_notes       = st.text_area("Additional Medical Notes",
                                     value=ap_full.get("notes",""),
                                     placeholder="Previous surgeries, family history, lifestyle notes…",
                                     height=90)

        st.markdown("---")
        st.markdown("### 📞 Emergency & Doctor Contact")
        ce1, ce2 = st.columns(2)
        with ce1:
            f_ename  = st.text_input("Emergency Contact Name", value=ap_full.get("emergency_name",""))
            f_dname  = st.text_input("Doctor's Name", value=ap_full.get("doctor_name",""))
        with ce2:
            f_ephone = st.text_input("Emergency Phone", value=ap_full.get("emergency_phone",""))
            f_dphone = st.text_input("Doctor's Phone / Clinic", value=ap_full.get("doctor_phone",""))

        st.markdown("")
        save_col, _ = st.columns([1, 3])
        with save_col:
            submitted = st.form_submit_button("💾  Save Profile", use_container_width=True, type="primary")

        if submitted:
            ap_full.update({
                "name":           f_name,
                "age":            f_age,
                "weight":         f_weight,
                "height":         f_height,
                "gender":         f_gender,
                "blood_type":     f_blood,
                "activity":       f_activity,
                "goal":           f_goal,
                "conditions":     f_conditions,
                "allergies":      f_allergies,
                "medications":    f_medications,
                "notes":          f_notes,
                "emergency_name": f_ename,
                "emergency_phone":f_ephone,
                "doctor_name":    f_dname,
                "doctor_phone":   f_dphone,
            })
            # Persist back into session state
            for i, p in enumerate(st.session_state.profiles):
                if p["id"] == ap_full["id"]:
                    st.session_state.profiles[i] = ap_full
                    break
            st.success("✅ Profile saved! Your medical AI responses are now personalised.")
            st.rerun()

    # ── Medical summary card ───────────────────────────────────────────────────
    has_medical = any(ap_full.get(k,"") for k in ["conditions","allergies","medications","blood_type"])
    if has_medical:
        st.markdown("---")
        st.markdown("### 📋 Medical Summary")
        rows = []
        if ap_full.get("blood_type"):
            rows.append(("🩸 Blood Type", ap_full["blood_type"]))
        if ap_full.get("conditions"):
            rows.append(("🏥 Conditions", ap_full["conditions"]))
        if ap_full.get("allergies"):
            rows.append(("⚠️ Allergies", ap_full["allergies"]))
        if ap_full.get("medications"):
            rows.append(("💊 Medications", ap_full["medications"]))
        if ap_full.get("emergency_name"):
            rows.append(("🆘 Emergency", f"{ap_full['emergency_name']} — {ap_full.get('emergency_phone','')}"))
        if ap_full.get("doctor_name"):
            rows.append(("👨‍⚕️ Doctor", f"{ap_full['doctor_name']} — {ap_full.get('doctor_phone','')}"))
        cards_html = ""
        for label, val in rows:
            cards_html += f"""
            <div style='display:flex;gap:1rem;align-items:flex-start;padding:.75rem 1rem;
                        background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
                        border-radius:12px;margin-bottom:.5rem;'>
                <span style='font-size:.9rem;min-width:130px;color:rgba(255,255,255,.45);'>{label}</span>
                <span style='color:#f5f5f7;font-size:.88rem;line-height:1.5;'>{val}</span>
            </div>"""
        st.markdown(cards_html, unsafe_allow_html=True)

    st.markdown("""
    <p style='font-size:.7rem;color:rgba(255,255,255,.2);margin-top:2rem;'>
        ⚕️ Your profile is stored locally in this browser session.
        Medical information is used only to personalise MediBot's responses — never shared externally.
    </p>""", unsafe_allow_html=True)
