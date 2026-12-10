#no answer and it still guesses. 25% chance of getting it right for free
import random


def clean_reply_helper(response):
    #leave punctuation in the middle of the reply alone
    for char in [',', '.', '!', '?', ';', ':', "'"]:
        response = response.strip(char)
    return ' ' + response + ' '


def candidates_helper(response, all_choices, index2ans):
    #look for (B) before trying B on its own
    candidates = []
    for choice in all_choices:
        if f'({choice})' in response:
            candidates.append(choice)
    if candidates:
        return candidates

    for choice in all_choices:
        if f' {choice} ' in response or f' {choice}.' in response or f' {choice},' in response:
            candidates.append(choice)
    if candidates:
        return candidates

    #try the full answer text last
    for index, answer in index2ans.items():
        if str(answer) in response:
            candidates.append(index)
    return candidates


def positions_helper(response, candidates, index2ans):
    positions = {}
    for choice in candidates:
        position = response.find(f' {choice} ')
        if position == -1:
            position = response.find(f'({choice})')
        if position == -1:
            answer = str(index2ans[choice])
            position = response.find(answer)
        if position != -1:
            positions[choice] = position
    return positions


def first_choice_helper(positions):
    #keep the choice that appeared first in the reply
    best = None
    first = None
    for choice, position in positions.items():
        if first is None or position < first:
            best = choice
            first = position
    return best


def get_single_choice_prediction(response, all_choices, index2ans):
    text = clean_reply_helper(response)
    candidates = candidates_helper(text, all_choices, index2ans)
    positions = positions_helper(text, candidates, index2ans)
    if positions:
        return first_choice_helper(positions)
    return random.choice(all_choices)


#same thing but marks guesses. uses the question # as the seed
def faithful_predict(response, index2ans, seed=None, all_choices=("A", "B", "C", "D")):
    all_choices = list(all_choices)
    text = clean_reply_helper(response or "")
    candidates = candidates_helper(text, all_choices, index2ans)
    positions = positions_helper(text, candidates, index2ans)
    if positions:
        return first_choice_helper(positions), False

    return random.Random(seed).choice(all_choices), True
