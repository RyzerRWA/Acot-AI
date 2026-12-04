from types import SimpleNamespace as NS

from run import _repeats_previous_answer

LIST = "I found 10 projects in Dubai Sports City, with recent sale prices from AED 632,700 to AED 1,748,400."


def mem(question, answer):
    return NS(turns=[{"user_question": question, "answer": answer}])


def fast(answer):
    return {"use_fast": True, "fast_answer": answer}


def test_new_question_same_answer_is_a_repeat():
    m = mem("What is the size range of each project?", LIST)
    assert _repeats_previous_answer("handover timelines of Aspirz by Danube", fast(LIST), m)


def test_user_asking_again_is_not_a_repeat():
    m = mem("show me projects in JVC", LIST)
    assert not _repeats_previous_answer("Show me projects in JVC ", fast(LIST), m)
    assert not _repeats_previous_answer("can you repeat that", fast(LIST), m)
    assert not _repeats_previous_answer("jvc", fast(LIST), m)  # short reply confirming scope


def test_different_answer_or_llm_answer_is_not_a_repeat():
    m = mem("projects in Dubai Sports City", LIST)
    assert not _repeats_previous_answer("handover of Aspirz", fast("Aspirz by Danube hands over in Q4 2027."), m)
    assert not _repeats_previous_answer("handover of Aspirz", {"use_fast": False, "fast_answer": LIST}, m)
    assert not _repeats_previous_answer("anything", fast(LIST), NS(turns=[]))
