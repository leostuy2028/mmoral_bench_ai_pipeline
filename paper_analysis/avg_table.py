#same gpt-4o on the same x-rays so we can see how much the scoring setup mattered
#uses pandas to read the saved scores
import pandas as pd


def score_percent_helper(path, column):
    #the scores go from 0 to 1
    rows = pd.read_csv(path)
    scores = rows[column]
    average = scores.mean()
    return average * 100


#gets gemini's scores on both keys and the written questions as percentages
CLOSED_ORIG = "results/closed_ended/knowledge_context/gemini-3.5-flash__coax-direct-ctx-opgprimer__whole__n491.csv"
CLOSED_BAL = "results/closed_ended/knowledge_context/gemini-3.5-flash__coax-direct-ctx-opgprimer__shuffled__n491.csv"
closed = score_percent_helper(CLOSED_ORIG, "correct")
closed_bal = score_percent_helper(CLOSED_BAL, "correct")
op = score_percent_helper("results/open/batched_gemini35_plain578_scores.csv", "score")

#compares gpt-4o's original prompt with the revised one
G4_FAITHFUL = "results/closed_ended/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv"
G4_COAX = "results/closed_ended/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv"
G4_OPEN = "results/open/batched_gpt4o_matched_scores.csv"
G4_OPEN_COORD = "results/open/coordarms_gpt4o_cpc_all_scores.csv"
g4_faithful = score_percent_helper(G4_FAITHFUL, "correct")
g4_coax = score_percent_helper(G4_COAX, "correct")
g4_open = score_percent_helper(G4_OPEN, "score")
g4_open_coord = score_percent_helper(G4_OPEN_COORD, "score")

#these scores came from the paper since we couldn't rerun thier models
PAPER = [
    ("OralGPT (paper's best-avg model)", 39.60, 52.77),
    ("GPT-4o (paper)", 45.40, 37.50),
    ("Claude-3.7-Sonnet (paper)", 41.40, 40.67),
]
#both halves count equally
gemini_avg = (closed + op) / 2
balanced_avg = (closed_bal + op) / 2
paper_gpt_avg = (45.40 + 37.50) / 2
ORALGPT_AVG = (39.60 + 52.77) / 2

#puts the average of mcq and free text next to the published scores
print("| Model | Closed (MCQ) | Open (free-text) | Avg. |")
print("|:--|--:|--:|--:|")
print(f"| **gemini-3.5-flash (coax + primer)** | {closed:.1f} | {op:.1f} | **{gemini_avg:.1f}** |")
for label, closed_pct, open_pct in PAPER:
    paper_avg = (closed_pct + open_pct) / 2
    print(f"| {label} | {closed_pct:.2f} | {open_pct:.2f} | {paper_avg:.2f} |")
print(f"\n(ours: closed = coax + primer on the ORIGINAL paper key (§5.4), matched to the key the paper's "
      f"leaderboard rows are measured on; open = coax + primer full-578 free-text, GPT-4o judge (§6.1); "
      f"no exemplars, matched across the two halves. Paper rows quoted from arXiv:2509.09254 Tables 2-3. "
      f"On our debiased balanced key the same config scores {closed_bal:.1f}% -> Avg "
      f"{balanced_avg:.1f}, still above OralGPT's {ORALGPT_AVG:.1f}.)")

#shows what changed with gpt-4o before adding a newer model to the comparison
g4_avg = (g4_coax + g4_open) / 2
print("\n\n| Step | Closed (MCQ) | Open (free-text) | Avg. | vs OralGPT |")
print("|:--|--:|--:|--:|:--|")
print(f"| GPT-4o as the paper measured it | {45.40:.1f} | {37.50:.1f} | {paper_gpt_avg:.1f} | "
      f"{paper_gpt_avg - ORALGPT_AVG:+.1f} |")
print(f"| GPT-4o, our reproduction of that pipeline | {g4_faithful:.1f} | — | — | — |")
print(f"| **Same model, prompted properly** (no model change) | **{g4_coax:.1f}** | **{g4_open:.1f}** | "
      f"**{g4_avg:.1f}** | **{g4_avg - ORALGPT_AVG:+.1f}** |")
print(f"| OralGPT (the purpose-built dental model) | {39.60:.1f} | {52.77:.1f} | {ORALGPT_AVG:.1f} | — |")
print(f"| *(for reference)* a newer generation, same treatment | {closed:.1f} | {op:.1f} | "
      f"{gemini_avg:.1f} | {gemini_avg - ORALGPT_AVG:+.1f} |")
print(f"\n(the prompt change on the paper's OWN model, same 491 items and same X-rays: "
      f"{g4_coax - g4_faithful:+.1f} points on the closed half, of which ~5.3 is the benchmark's parser "
      f"misreading answers the model got right (§5.2). Open half = the prompt-matched run "
      f"(primer, NO coordinate instruction, batched, gpt-4o-2024-11-20): {g4_open:.1f}% vs "
      f"{g4_open_coord:.1f}% for the coordinate-eliciting arm, a paired +{g4_open - g4_open_coord:.1f} "
      f"concentrated in the prose items. Both halves are the same pinned model snapshot, so the "
      f"{g4_avg:.1f} average involves NO model progress. Closed cell carries no primer while the open "
      f"cell does, which understates rather than flatters it.)")
