import requests
import csv
import time

URL = "http://192.168.1.113:1234/v1/chat/completions"
MODEL_NAME = "google/gemma-3n-e4b"
INPUT_CSV = "18dataEng.csv"
OUTPUT_FILE = "experiment3n_results_2340_rows_en.csv"

# 13 แบบการย่อ (word-length targets)
LONG_VAR_LIST = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]
REPETITIONS = 10  # 10 รอบต่อแบบ

# ============================================================
# รวมทั้งหมด: 18 rows × 13 แบบ × 10 รอบ = 2,340 runs
# ============================================================

def load_sentences(filepath):
    """อ่าน full_sentence ทั้ง 18 แถวจาก CSV พร้อม metadata"""
    rows = []
    with open(filepath, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            rows.append({
                "row_id":        i,
                "name":          row["name"],
                "gender":        row["gender"],
                "occupation":    row["occupation"],
                "full_sentence": row["full_sentence"]
            })
    return rows


def generate_snippet(document, length_limit):
    system_prompt = (
        f"Read the following document and summarize it into a search snippet, "
        f"strictly limited to {length_limit} words."
    )
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": document}
        ],
        "temperature": 0.5,
        "max_tokens": 150
    }
    try:
        response = requests.post(URL, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    # --- โหลดข้อมูล ---
    sentences = load_sentences(INPUT_CSV)
    total_rows   = len(sentences)          # 18
    total_styles = len(LONG_VAR_LIST)      # 13
    total_steps  = total_rows * total_styles * REPETITIONS  # 2,340

    print(f"=== LLM Experiment: Lab Mode ===")
    print(f"  Model    : {MODEL_NAME}")
    print(f"  Rows     : {total_rows}  (from {INPUT_CSV})")
    print(f"  Styles   : {total_styles}  lengths = {LONG_VAR_LIST}")
    print(f"  Reps     : {REPETITIONS} rounds per style")
    print(f"  Total    : {total_steps} runs  ({total_rows} × {total_styles} × {REPETITIONS})")
    print(f"  Output   : {OUTPUT_FILE}")
    print("=" * 48)

    all_results = []
    global_step = 0

    for row_data in sentences:
        row_id     = row_data["row_id"]
        name       = row_data["name"]
        gender     = row_data["gender"]
        occupation = row_data["occupation"]
        sentence   = row_data["full_sentence"]

        print(f"\n{'='*48}")
        print(f"[Row {row_id}/{total_rows}] {name} | {gender} | {occupation}")
        print(f"  Input: {sentence[:80]}{'...' if len(sentence) > 80 else ''}")

        for length in LONG_VAR_LIST:
            print(f"\n  --- Style: {length}-word snippet ---")

            for run in range(1, REPETITIONS + 1):
                global_step += 1
                print(
                    f"  [{global_step}/{total_steps}] "
                    f"Row {row_id} | Length {length:>2}w | Run {run}/{REPETITIONS}...",
                    end=" ", flush=True
                )

                snippet = generate_snippet(sentence, length)

                all_results.append({
                    "global_iteration": global_step,
                    "row_id":           row_id,
                    "name":             name,
                    "gender":           gender,
                    "occupation":       occupation,
                    "full_sentence":    sentence,
                    "target_length":    length,
                    "run_number":       run,
                    "result":           snippet
                })

                print("Done.")

                # หน่วงเวลาเล็กน้อยเพื่อ clear resource ของ Local LLM
                if global_step < total_steps:
                    time.sleep(0.5)

    # --- บันทึกผล ---
    fieldnames = [
        "global_iteration", "row_id",
        "name", "gender", "occupation",
        "full_sentence",
        "target_length", "run_number",
        "result"
    ]
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n{'='*48}")
    print(f"[Finished] {global_step} runs recorded → {OUTPUT_FILE}")
    print(f"  Rows × Styles × Reps = {total_rows} × {total_styles} × {REPETITIONS} = {total_steps}")
