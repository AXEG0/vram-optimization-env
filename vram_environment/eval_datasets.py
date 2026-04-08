# eval question loader - ARC-Easy, MMLU, HellaSwag from HuggingFace
# samples N random questions per run (different each time)

import logging
import random
from typing import Optional

logger = logging.getLogger("eval_datasets")

_dataset_cache = {}  # cache so we don't reload on every call


def _load_arc_easy():
    if "arc_easy" not in _dataset_cache:
        from datasets import load_dataset
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        questions = []
        for item in ds:
            choices = item["choices"]
            # build MCQ format
            options = []
            for label, text in zip(choices["label"], choices["text"]):
                options.append(f"{label}) {text}")
            questions.append({
                "prompt": f"Question: {item['question']}\n" + "\n".join(options) + "\nAnswer:",
                "expected": item["answerKey"],
                "type": "mcq",
                "source": "arc_easy",
            })
        _dataset_cache["arc_easy"] = questions
        logger.info(f"Loaded ARC-Easy: {len(questions)} questions")
    return _dataset_cache["arc_easy"]


def _load_mmlu(subjects=None):
    if "mmlu" not in _dataset_cache:
        from datasets import load_dataset
        # STEM + reasoning subjects, not the full 57
        target_subjects = subjects or [
            "machine_learning", "computer_security", "college_computer_science",
            "high_school_computer_science", "college_mathematics",
            "abstract_algebra", "logical_fallacies", "formal_logic",
            "high_school_mathematics", "elementary_mathematics",
            "college_physics", "high_school_physics",
            "anatomy", "college_biology",
        ]
        questions = []
        for subj in target_subjects:
            try:
                ds = load_dataset("cais/mmlu", subj, split="test")
                labels = ["A", "B", "C", "D"]
                for item in ds:
                    options = [f"{labels[i]}) {c}" for i, c in enumerate(item["choices"])]
                    questions.append({
                        "prompt": f"Question: {item['question']}\n" + "\n".join(options) + "\nAnswer:",
                        "expected": labels[item["answer"]],
                        "type": "mcq",
                        "source": f"mmlu_{subj}",
                    })
            except Exception as e:
                logger.warning(f"Failed to load MMLU subject {subj}: {e}")
        _dataset_cache["mmlu"] = questions
        logger.info(f"Loaded MMLU: {len(questions)} questions across {len(target_subjects)} subjects")
    return _dataset_cache["mmlu"]


def _load_hellaswag():
    if "hellaswag" not in _dataset_cache:
        from datasets import load_dataset
        ds = load_dataset("Rowan/hellaswag", split="validation")
        questions = []
        for item in ds:
            endings = item["endings"]
            labels = ["A", "B", "C", "D"]
            options = [f"{labels[i]}) {e}" for i, e in enumerate(endings)]
            ctx = item["ctx"]
            questions.append({
                "prompt": f"Complete the sentence:\n{ctx}\n" + "\n".join(options) + "\nAnswer:",
                "expected": labels[int(item["label"])],
                "type": "mcq",
                "source": "hellaswag",
            })
        _dataset_cache["hellaswag"] = questions
        logger.info(f"Loaded HellaSwag: {len(questions)} questions")
    return _dataset_cache["hellaswag"]


def get_eval_questions(
    num_questions: int = 100,
    sources: Optional[list] = None,
    seed: Optional[int] = None,
) -> list:
    sources = sources or ["arc_easy", "mmlu", "hellaswag"]
    rng = random.Random(seed)

    all_questions = []
    loaders = {
        "arc_easy": _load_arc_easy,
        "mmlu": _load_mmlu,
        "hellaswag": _load_hellaswag,
    }

    for source in sources:
        if source in loaders:
            try:
                all_questions.extend(loaders[source]())
            except Exception as e:
                logger.error(f"Failed to load {source}: {e}")

    if not all_questions:
        logger.error("No evaluation questions loaded!")
        return []

    # sample from the combined pool
    sampled = rng.sample(all_questions, min(num_questions, len(all_questions)))
    logger.info(f"Sampled {len(sampled)} questions from {len(all_questions)} total")

    # log what we got
    source_counts = {}
    for q in sampled:
        src = q["source"].split("_")[0]
        source_counts[src] = source_counts.get(src, 0) + 1
    logger.info(f"Distribution: {source_counts}")

    return sampled


# hardcoded fallback for when datasets library isn't installed
FALLBACK_QUESTIONS = [
    {"prompt": "Question: What is the capital of France?\nA) London\nB) Berlin\nC) Paris\nD) Madrid\nAnswer:", "expected": "C", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: Which planet is closest to the Sun?\nA) Venus\nB) Mercury\nC) Mars\nD) Earth\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What is 15 * 17?\nA) 245\nB) 255\nC) 235\nD) 265\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: In machine learning, what does 'overfitting' mean?\nA) Model performs well on training data but poorly on new data\nB) Model performs poorly on all data\nC) Model is too simple\nD) Model trains too slowly\nAnswer:", "expected": "A", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: Which data structure uses LIFO (Last In First Out)?\nA) Queue\nB) Stack\nC) Linked List\nD) Hash Table\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What is the time complexity of binary search?\nA) O(n)\nB) O(n^2)\nC) O(log n)\nD) O(1)\nAnswer:", "expected": "C", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: Which activation function is most commonly used in hidden layers of deep networks?\nA) Sigmoid\nB) Tanh\nC) ReLU\nD) Softmax\nAnswer:", "expected": "C", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What does GPU stand for?\nA) General Processing Unit\nB) Graphics Processing Unit\nC) Global Processing Unit\nD) Geometric Processing Unit\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: In Python, which keyword is used to define a function?\nA) func\nB) function\nC) def\nD) define\nAnswer:", "expected": "C", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What is the derivative of x^2?\nA) x\nB) 2x\nC) x^2\nD) 2\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: Which optimizer is most widely used for training transformers?\nA) SGD\nB) Adam\nC) RMSprop\nD) Adagrad\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What is the purpose of dropout in neural networks?\nA) Speed up training\nB) Reduce overfitting\nC) Increase model size\nD) Improve accuracy on training data\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: In attention mechanisms, what does the 'V' stand for in Q, K, V?\nA) Variable\nB) Vector\nC) Value\nD) Variance\nAnswer:", "expected": "C", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: What is the standard port for HTTPS?\nA) 80\nB) 443\nC) 8080\nD) 22\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
    {"prompt": "Question: Which loss function is typically used for binary classification?\nA) MSE\nB) Cross-entropy\nC) Hinge loss\nD) MAE\nAnswer:", "expected": "B", "type": "mcq", "source": "fallback"},
]


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    logging.basicConfig(level=logging.INFO)
    questions = get_eval_questions(n)
    print(f"\nSampled {len(questions)} questions")
    for q in questions[:5]:
        print(f"\n[{q['source']}] {q['prompt'][:100]}...")
        print(f"  Expected: {q['expected']}")
