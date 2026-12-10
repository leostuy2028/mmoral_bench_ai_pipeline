#the right letter can change. the answer it points to has to stay the same
#matches each option number to its lettter and back
import os
import random
import pandas as pd

CANONICAL = "data/closed_ended.parquet"
SHUFFLED = "data/closed_ended_shuffled.parquet"
OPTS = ["option1", "option2", "option3", "option4"]
L2I = {"A": 0, "B": 1, "C": 2, "D": 3}
I2L = {0: "A", 1: "B", 2: "C", 3: "D"}


#shuffles a through d then finds where the right choice went
def shuffle_row(row, seed):
    #shuffle the positions so we can track the right answer
    correct_pos = L2I[row["answer"]]
    order = list(range(4))
    rng = random.Random(seed)
    rng.shuffle(order)

    result = {}
    for new_column, old_position in zip(OPTS, order):
        old_column = OPTS[old_position]
        result[new_column] = row[old_column]

    new_position = order.index(correct_pos)
    result["answer"] = I2L[new_position]
    return result


#does a separate shuffle for each question
def shuffle_dataset(df):
    shuf = df.copy()
    updates = []
    for _, row in df.iterrows():
        seed = int(row["index"])
        updates.append(shuffle_row(row, seed=seed))

    for column in OPTS + ["answer"]:
        values = []
        for update in updates:
            values.append(update[column])
        shuf[column] = values
    return shuf


def answer_text_helper(row):
    letter = row["answer"]
    position = L2I[letter]
    column = OPTS[position]
    return row[column]


#checks that the new correct letter still gives the exact same answer text
def verify_answer_text_unchanged(df, shuf):
    for i in range(len(df)):
        orig_text = answer_text_helper(df.iloc[i])
        new_text = answer_text_helper(shuf.iloc[i])
        assert orig_text == new_text, f"answer text changed at row {i}: {orig_text!r} != {new_text!r}"


#check how often each letter is right
def format_key_distribution(series):
    shares = series.value_counts(normalize=True)
    shares = shares.reindex(list("ABCD")).fillna(0)
    parts = []
    for letter, share in shares.items():
        percent = share * 100
        parts.append(f"{letter}={percent:4.1f}")
    return "  ".join(parts)


#prints the letter percentages before and after to see how much the key evened out
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_parquet(os.path.join(repo, CANONICAL))
    assert int(df[OPTS].isna().sum().sum()) == 0, \
        "canonical source has NaN options — run dataio/convert_to_none.py first"

    shuf = shuffle_dataset(df)

    verify_answer_text_unchanged(df, shuf)
    assert int(shuf[OPTS].isna().sum().sum()) == 0, "shuffled set has NaN"
    shuf.to_parquet(os.path.join(repo, SHUFFLED), index=False)

    print(f"wrote {SHUFFLED}: {len(shuf)} rows, 0 NaN")
    print(f"  key (canonical) : {format_key_distribution(df['answer'])}")
    print(f"  key (shuffled)  : {format_key_distribution(shuf['answer'])}   <- flatter")


if __name__ == "__main__":
    main()
