import requests

from config import HF_API_KEY
print("API KEY:", HF_API_KEY)

MODEL_ID = "facebook/bart-large-mnli"

API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"

HEADERS = {"Authorization": f"Bearer (HF_API_KEY)"}

TOPICS = ["spam", "safe"]

def ask_hf(message: str):

    payload = {"inputs": message, "parameters": {"candidate_labels": TOPICS}}

    r = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)

    if not r.ok:

        raise RuntimeError(f"HF error {r.status_code}: {r.text}")

        return r.json() # returns a LIST of {"label": ..., "score": ...}

def best_topic(preds: list):

    best = max(preds, key=lambda x: x["score"])

    return best["label"], best["score"]
    
def bar(score: float) -> str:

    pct = score * 100

    blocks = int(pct // 10)

    return "█" * blocks + "░" * (10 - blocks)


def show(message: str, preds: list):

    top_label, top_score = best_topic(preds)

    print("\n" + "=" * 60)

    print("????️ is it spam or is it safe")

    print("=" * 60)

    print("message:",message)

    print(f"Best topic: {top_label}")

    print(f"Confidence: {round(top_score*100,1)}% [{bar(top_score)}]")


    print("\nTop 3 guesses:")

    top3 = sorted(preds, key=lambda x: x["score"], reverse=True)[:3]

    for i, p in enumerate(top3, start=1):

        print(f"{i}. {p['label']:<11} {round(p['score']*100,1)}% [{bar(p['score'])}]")

        print("=" * 60)


def main():

    print("Welcome! Type a message and i will classify if it is spam or is it safe")

    print("Topics:", ", ".join(TOPICS))

    print("Type 'exit' to stop.\n")


    while True:

        message = input("message: ").strip()

        if message.lower() == "exit":

            print("Bye! Keep coding ????")

            break

        if not message:

            print("Please type a message(not empty).\n")

            continue

        try:

            preds = ask_hf(message)

            if isinstance(preds, list) and preds and "label" in preds[0]:

                show(message, preds)

            else:

                print("Oops! Unexpected reply:", preds)

        except Exception as e:

            print("\n⚠️ Oops! Something went wrong.")

            print("Reason:", e)

            print("Tip: Check HF_API_KEY + internet.\n")


if __name__ == "__main__":

    main()