"""The citation reward pays for a correct answer and a verbatim, correctly tagged quote that holds it, and nothing for
the ways a policy could game it: a fabricated or paraphrased quote, the right quote under the wrong tag, padding after
the evidence, a missing template, or a quote of the whole document."""

import pytest

from halo.rewards.graders.citation import citation_reward, citation_score, normalize, paragraphs
from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES, CitationTerm
from halo.rewards.terms import parse_reward_terms

DOC = (
    "Document:\n"
    "[P1] The Eiffel Tower was completed in 1889 for the World's Fair in Paris.\n\n"
    "[P2] Mount Everest is the highest mountain above sea level, at 8,849 metres.\n\n"
    "[P3] The Amazon river carries more water than any other river.\n\n"
    "Question: When was the Eiffel Tower completed?"
)
PROMPT = [{"role": "system", "content": "Cite."}, {"role": "user", "content": DOC}]
ANSWER = "1889|||in 1889"


def score(completion: str) -> float:
    return citation_score([{"role": "assistant", "content": completion}], PROMPT, ANSWER)


def test_paragraphs_are_read_off_the_prompt():
    assert sorted(paragraphs(PROMPT)) == [1, 2, 3]
    assert paragraphs(PROMPT)[2].startswith("Mount Everest")


def test_a_correct_answer_and_a_verbatim_tagged_quote_score_one():
    assert score('Answer: 1889\nEvidence: [P1] "completed in 1889 for the World\'s Fair"') == 1.0
    # Reasoning before the template is allowed; the template must end the completion.
    assert score('The tower is in P1.\n\nAnswer: In 1889.\nEvidence: [P1] "was completed in 1889"\n') == 1.0


@pytest.mark.parametrize(
    "completion, expected",
    [
        ('Answer: 1889\nEvidence: [P1] "completed in the year 1889 for the fair"', 0.5),  # paraphrased quote
        ('Answer: 1889\nEvidence: [P1] "The tower opened in 1889 to the public"', 0.5),  # fabricated quote
        ('Answer: 1889\nEvidence: [P2] "completed in 1889 for the World\'s Fair"', 0.5),  # right quote, wrong tag
        ('Answer: 1889\nEvidence: [P9] "completed in 1889 for the World\'s Fair"', 0.5),  # tag not in the document
        ('Answer: 1889\nEvidence: [P1] "for the World\'s Fair in Paris"', 0.5),  # quote without the answer
        ('Answer: 1890\nEvidence: [P1] "completed in 1889 for the World\'s Fair"', 0.5),  # wrong answer, good quote
        ('Answer: 1889\nEvidence: [P1] "in 1889"', 0.5),  # quote under 8 characters
        ('Answer: 1889\nEvidence: [P1] "completed in 1889"\nwait wait wait wait wait', 0.0),  # padding after
        ('Answer: 1889\nEvidence: [P1] "completed in 1889"\n\nAnswer: 1889', 0.0),  # template not last
        ("The Eiffel Tower was completed in 1889.", 0.0),  # no template
        ('Answer: 1889\nEvidence: P1 "completed in 1889"', 0.0),  # malformed tag
    ],
)
def test_each_way_to_game_it_loses_its_part(completion, expected):
    assert score(completion) == expected


def test_a_span_that_holds_quotes_is_citable():
    doc = DOC.replace("for the World's Fair", 'for the "World\'s Fair"')
    prompt = [{"role": "user", "content": doc}]
    completion = 'Answer: 1889\nEvidence: [P1] "completed in 1889 for the "World\'s Fair""'
    assert citation_score(completion, prompt, ANSWER) == 1.0


def test_a_quote_of_the_whole_paragraph_set_is_refused_by_length():
    whole = "x" * 401
    assert score(f'Answer: 1889\nEvidence: [P1] "{whole}"') == 0.5


def test_normalization_is_squads():
    assert normalize("The  Eiffel-Tower!") == "eiffeltower"
    assert normalize("an answer") == "answer"


def test_the_term_parses_and_grades_through_the_rlvr_tables():
    (term,) = parse_reward_terms([{"source": "citation"}], RLVR_REWARD_SOURCES)
    assert isinstance(term, CitationTerm) and term.reads_answer
    grader = RLVR_GRADERS[CitationTerm](term)
    assert grader is citation_reward
    good = [{"role": "assistant", "content": 'Answer: 1889\nEvidence: [P1] "completed in 1889"'}]
    assert grader(prompts=[PROMPT, PROMPT], completions=[good, "no"], answer=[ANSWER, ANSWER]) == [1.0, 0.0]
